#!/usr/bin/env python3
"""Acquire external ground-truth strata for Validation 2 (local eval only).

Strata
------
1. COCO val2017 person (stratum ``coco_gt``): GT instance polygons rasterized
   to per-instance + union PNG masks. Images/masks live ONLY under the /tmp
   output dir; they are never copied into the repo. The repo gets this script,
   ``validation/manifests/external.json`` and the report.

   COCO selection rule (deterministic, no cherry-picking):
   - annotations: category_id == 1 (person), iscrowd == 0, segmentation is a
     non-empty list of polygons;
   - image width >= 480 (larger/sharper preference applied as a filter);
   - summed person bbox area (sum of bbox w*h) within [5%, 85%] of image area;
   - surviving image ids are bucketed by aspect ratio
     (portrait w/h < 0.85, square 0.85..1.30, landscape > 1.30), each bucket
     sorted by image id ascending, then picked round-robin
     (portrait, square, landscape, ...) until --coco-count images are chosen.

   Upstream note (observed 2026-12-15): the per-file URL
   https://images.cocodataset.org/annotations/instances_val2017.json returns
   S3 ``NoSuchKey`` and the host TLS certificate does not match the hostname
   (curl error 60). The script therefore tries the specified URL first, then
   falls back to the official annotations zip on the same host (downloaded
   with ``curl -k`` after the cert failure, extracted, zip deleted), and
   validates the JSON structure before use. Every downloaded file is
   sha256-recorded; integrity is also checked by parsing (JSON / PIL).
   COCO verdict: LOCAL_EVAL_ONLY (images Flickr-sourced, mixed licences;
   annotations CC BY 4.0) — manifest records licence id / flickr_url /
   coco_url per image.

2. LIP probe (stratum ``lip_gt``): checks official-site reachability and
   Drive availability. LIP val is distributed only as monolithic full-dataset
   archives via Google Drive (no small val-only file obtainable with curl,
   no ``gdown`` installed); downloading them would far exceed the size
   budget, so the probe records the blocker verbatim and acquires nothing.

3. Wikimedia Commons pending stratum (stratum ``commons_pending``): NO GT
   masks. Manifest-only entries with licence filtering (LicenseShortName
   must be CC0 / CC BY / CC BY-SA) and agent visual inspection recorded in
   a review JSON sidecar under the output dir (default
   ``<out>/commons_review.json``; ids listed in its ``reject`` array are
   excluded and replaced on rerun). Primary API path is
   ``generator=search`` as specified; if Commons search returns
   ``cirrussearch-too-busy-error`` the script falls back to
   ``generator=categorymembers`` with the same ``prop=imageinfo`` /
   ``iiprop=url|size|extmetadata`` / ``iiurlwidth=1024`` parameters and
   records the failure verbatim in the summary.

Rerunnable/idempotent: existing downloads are reused (skipped by presence +
sha256 recomputed from disk); rerunning reproduces the manifest.
Prints a JSON summary to stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "validation" / "manifests" / "external.json"
COCO_ANN_URL = "https://images.cocodataset.org/annotations/instances_val2017.json"
COCO_ANN_ZIP_URL = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_URL = "https://images.cocodataset.org/val2017/{file_name}"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
UA = "SementValidation/1.0 (local validation acquisition; acquire_external.py)"
LIP_OFFICIAL = "http://sysu-hcp.net/lip/index.php"
LIP_DRIVE_URL = "https://drive.google.com/drive/folders/0BzvH3bSnp3E9QjVYZlhWSjltSWM"
LIP_README_URL = "https://raw.githubusercontent.com/Engineering-Course/LIP_JPPNet/master/README.md"

COCO_ANNOTATOR = (
    "COCO val2017 instance annotations (dataset-provided human annotations, "
    "rasterized by acquire_external.py)"
)
COMMONS_ANNOTATOR = (
    "none — pending human review (agent visual inspection for "
    "difficulty/n_characters only)"
)

# Commons quotas per category bucket.
COMMONS_QUOTAS = {"anime": 3, "animal": 2, "traditional": 2, "illustration": 2}
COMMONS_SEARCH = {
    "anime": ["anime illustration", "manga illustration character", "anime girl illustration"],
    "animal": ["dog portrait", "cat portrait", "horse portrait", "bird portrait"],
    "traditional": ["pencil drawing portrait", "watercolor painting portrait", "traditional drawing person"],
    "illustration": ["digital illustration", "digital art character", "illustration person"],
}
COMMONS_CATEGORIES = {
    "anime": ["Category:Anime illustrations"],
    "animal": [
        "Category:Portraits of dogs",
        "Category:Portraits of horses",
        "Category:Dogs in art",
        "Category:Horses in art",
        "Category:Birds in art",
    ],
    "traditional": [
        "Category:Drawings of people",
        "Category:Pencil drawings",
        "Category:Watercolor paintings",
    ],
    "illustration": [
        "Category:Digital art",
        "Category:Illustrations of people",
        "Category:Digital illustrations",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed hosts)
        return resp.read()


def download(url: str, dest: Path) -> dict:
    """Download to dest (via .part + replace). Reuses existing non-empty file.

    Falls back to ``curl -k`` when urllib fails on TLS (COCO host cert does
    not match its hostname) or when urllib is unavailable for the URL.
    Returns {"sha256", "bytes", "via"}.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return {"sha256": sha256_file(dest), "bytes": dest.stat().st_size, "via": "cached"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    via = "urllib"
    try:
        data = http_get(url, timeout=300)
    except Exception as exc:  # TLS mismatch etc. -> curl -k fallback
        via = f"curl-k (urllib failed: {type(exc).__name__}: {exc})"
        proc = subprocess.run(
            ["curl", "-skL", "--retry", "5", "--retry-all-errors", "--retry-delay", "10",
             "-o", str(part), url],
            capture_output=True, text=True, timeout=900,
        )
        if proc.returncode != 0 or not part.exists() or part.stat().st_size == 0:
            raise RuntimeError(
                f"download failed for {url}: curl rc={proc.returncode} "
                f"stderr={proc.stderr.strip()[-500:]}"
            ) from exc
        part.replace(dest)
        return {"sha256": sha256_file(dest), "bytes": dest.stat().st_size, "via": via}
    part.write_bytes(data)
    part.replace(dest)
    return {"sha256": sha256_file(dest), "bytes": dest.stat().st_size, "via": via}


def aspect_bucket(width: int, height: int) -> str:
    r = width / height
    if r < 0.85:
        return "portrait"
    if r <= 1.30:
        return "square"
    return "landscape"


# ---------------------------------------------------------------- COCO

def load_coco_annotations(out: Path, log: list) -> dict:
    """Return parsed instances_val2017.json, acquiring it if needed."""
    dest = out / "instances_val2017.json"
    if dest.exists() and dest.stat().st_size > 0:
        try:
            data = json.loads(dest.read_text())
            if "images" in data and "annotations" in data:
                log.append({"coco_annotations": "cached", "bytes": dest.stat().st_size})
                return data
        except Exception:
            pass  # refetch below
    # Primary: the specified per-file URL.
    primary_error = None
    try:
        info = download(COCO_ANN_URL, dest)
        data = json.loads(dest.read_text())
        if "images" in data and "annotations" in data:
            log.append({"coco_annotations": info})
            return data
        primary_error = "downloaded content is not COCO instances JSON"
    except Exception as exc:
        primary_error = f"{type(exc).__name__}: {exc}"
    log.append({"coco_annotations_primary_url": COCO_ANN_URL, "error": primary_error})
    # Fallback: official annotations zip on the same host; extract + delete zip.
    zip_dest = out / "annotations_trainval2017.zip"
    info = download(COCO_ANN_ZIP_URL, zip_dest)
    log.append({"coco_annotations_zip_fallback": info})
    with zipfile.ZipFile(zip_dest) as zf:
        member = "annotations/instances_val2017.json"
        raw = zf.read(member)
    dest.write_bytes(raw)
    zip_dest.unlink(missing_ok=True)
    log.append({"coco_annotations_zip_deleted": True, "extracted_bytes": len(raw)})
    return json.loads(raw.decode())


def select_coco_images(data: dict, count: int) -> list[dict]:
    images = {im["id"]: im for im in data["images"]}
    by_image: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        if ann.get("category_id") == 1:
            by_image.setdefault(ann["image_id"], []).append(ann)
    buckets: dict[str, list[int]] = {"portrait": [], "square": [], "landscape": []}
    stats: dict[int, dict] = {}
    for iid in sorted(by_image):
        im = images[iid]
        if im["width"] < 480:
            continue
        anns = [
            a for a in by_image[iid]
            if not a.get("iscrowd")
            and isinstance(a.get("segmentation"), list)
            and a["segmentation"]
        ]
        if not anns:
            continue
        bbox_area = sum(a["bbox"][2] * a["bbox"][3] for a in anns)
        frac = bbox_area / (im["width"] * im["height"])
        if not (0.05 <= frac <= 0.85):
            continue
        seg_area = sum(float(a.get("area", 0)) for a in anns)
        stats[iid] = {
            "image": im, "anns": anns, "n_crowd_skipped": len(by_image[iid]) - len(anns),
            "bbox_area_frac": frac, "seg_area_frac": seg_area / (im["width"] * im["height"]),
            "bucket": aspect_bucket(im["width"], im["height"]),
        }
        buckets[stats[iid]["bucket"]].append(iid)
    selected: list[int] = []
    order = ["portrait", "square", "landscape"]
    idx = {b: 0 for b in order}
    while len(selected) < count:
        progressed = False
        for b in order:
            if idx[b] < len(buckets[b]) and len(selected) < count:
                selected.append(buckets[b][idx[b]])
                idx[b] += 1
                progressed = True
        if not progressed:
            break
    return [stats[iid] | {"image_id": iid} for iid in selected]


def rasterize_person(anns: list[dict], width: int, height: int,
                     inst_dir: Path) -> tuple[list[Path], Path]:
    from PIL import Image, ImageChops, ImageDraw  # local import: COCO lane only

    inst_dir.mkdir(parents=True, exist_ok=True)
    union = Image.new("L", (width, height), 0)
    paths: list[Path] = []
    for i, ann in enumerate(anns):
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for poly in ann["segmentation"]:
            if isinstance(poly, list) and len(poly) >= 6:
                draw.polygon(list(zip(poly[0::2], poly[1::2])), fill=255)
        p = inst_dir / f"instance_{i}.png"
        mask.save(p)
        paths.append(p)
        union = ImageChops.lighter(union, mask)
    union_path = inst_dir / "union.png"
    union.save(union_path)
    return paths, union_path


def acquire_coco(out: Path, count: int, log: list) -> list[dict]:
    from PIL import Image

    data = load_coco_annotations(out, log)
    selected = select_coco_images(data, count)
    coco_dir = out / "coco"
    coco_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for sel in selected:
        im = sel["image"]
        iid = sel["image_id"]
        fname = im["file_name"]
        local = coco_dir / fname
        info = download(COCO_IMG_URL.format(file_name=fname), local)
        with Image.open(local) as img:
            img.load()
            width, height = img.size
        inst_dir = coco_dir / str(iid)
        mask_paths, union_path = rasterize_person(sel["anns"], width, height, inst_dir)
        n = len(mask_paths)
        difficulty = "easy" if n == 1 else "medium" if n <= 3 else "hard"
        parts = [
            {"label": "person", "mask_tmp_path": str(p), "character_index": i}
            for i, p in enumerate(mask_paths)
        ]
        parts.append({"label": "person", "mask_tmp_path": str(union_path),
                      "character_index": None})
        entries.append({
            "id": f"coco_val2017_{iid:012d}",
            "category": "photo",
            "stratum": "coco_gt",
            "source_url": COCO_IMG_URL.format(file_name=fname),
            "licence": (
                "LOCAL_EVAL_ONLY: COCO val2017 images are Flickr-sourced with "
                "mixed per-image licences (licence id+flickr_url recorded); "
                "annotations CC BY 4.0. Local evaluation only — never "
                "redistribute or commit images."
            ),
            "attribution": f"COCO val2017 image {fname} (id={iid}) {im.get('flickr_url', '')}".strip(),
            "local_file": fname,
            "local_abs_path_tmp": str(local),
            "sha256": info["sha256"],
            "width": width,
            "height": height,
            "n_characters": n,
            "parts": parts,
            "occlusion_notes": (
                f"COCO instance annotations; {sel['n_crowd_skipped']} crowd/empty "
                f"person annotation(s) skipped; bbox_area_frac="
                f"{sel['bbox_area_frac']:.4f}; seg_area_frac={sel['seg_area_frac']:.4f}; "
                f"aspect_bucket={sel['bucket']}"
            ),
            "unusual_anatomy": [],
            "difficulty": difficulty,
            "annotation_status": "dataset_provided_gt_rasterized",
            "annotator": COCO_ANNOTATOR,
            "coco_image_id": iid,
            "coco_licence_id": im.get("license"),
            "flickr_url": im.get("flickr_url"),
            "coco_url": im.get("coco_url"),
            "download_via": info["via"],
        })
    log.append({"coco_selected": [
        {"image_id": e["coco_image_id"], "file_name": e["local_file"],
         "n_persons": e["n_characters"],
         "bbox_area_frac": round(sel["bbox_area_frac"], 4),
         "seg_area_frac": round(sel["seg_area_frac"], 4),
         "bucket": sel["bucket"]}
        for e, sel in zip(entries, selected)]})
    return entries


# ---------------------------------------------------------------- LIP probe

def probe_lip() -> dict:
    """Cheap reachability probe only; acquires nothing (see report)."""
    attempts = []
    for url in (LIP_OFFICIAL, "https://lip.sysuhcp.com/", LIP_README_URL, LIP_DRIVE_URL):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA}, method="GET")
            with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
                attempts.append({"url": url, "status": resp.status})
        except urllib.error.HTTPError as exc:
            attempts.append({"url": url, "status": exc.code, "error": str(exc)})
        except Exception as exc:
            attempts.append({"url": url, "error": f"{type(exc).__name__}: {exc}"})
    blocker = (
        "LIP val not acquired: official site unreachable (see attempts; "
        "sysu-hcp.net/lip returns 404, lip.sysuhcp.com connection refused) "
        "and the only located distribution is the monolithic full-dataset "
        "archive(s) in Google Drive folder 0BzvH3bSnp3E9QjVYZlhWSjltSWM "
        f"(linked from {LIP_README_URL}); LIP val alone is 10,000 images and "
        "the full dataset is 50,000+ images with parsing labels, so any "
        "Drive download obtainable with curl (gdown not installed) vastly "
        "exceeds the 600MB / <10min budget and the ~4.3GB /tmp limit. "
        "No <=6-image subset is exposed."
    )
    return {"outcome": "skipped_blocker", "attempts": attempts, "blocker": blocker}


# ---------------------------------------------------------------- Commons

def commons_api(params: dict) -> dict:
    p = {"action": "query", "format": "json", "formatversion": 2,
         "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiurlwidth": 1024}
    p.update(params)
    url = COMMONS_API + "?" + urllib.parse.urlencode(p)
    last_exc = None
    for attempt in range(4):  # Commons 429s under burst load; back off + retry
        try:
            return json.loads(http_get(url, timeout=60).decode("utf-8", "replace"))
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(15 * (attempt + 1))
    raise last_exc


def commons_search(query: str, limit: int = 30) -> list[dict]:
    d = commons_api({"generator": "search", "gsrsearch": query,
                     "gsrnamespace": 6, "gsrlimit": limit})
    if "error" in d:
        raise RuntimeError(f"commons search error: {d['error']}")
    pages = d.get("query", {}).get("pages", [])
    return sorted(pages, key=lambda pg: pg.get("index", 10 ** 9))


def commons_category(title: str, limit: int = 200) -> list[dict]:
    d = commons_api({"generator": "categorymembers", "gcmtitle": title,
                     "gcmtype": "file", "gcmlimit": limit})
    if "error" in d:
        raise RuntimeError(f"commons category error: {d['error']}")
    return d.get("query", {}).get("pages", [])


def licence_ok(short_name: str) -> bool:
    s = short_name.strip()
    return bool(re.match(r"^(CC0(\s.*)?|CC BY(-SA)?\s.*|CC BY(-SA)?$)", s))


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def commons_slug(title: str, pageid) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title.removeprefix("File:")).strip("_")[:70]
    return f"{slug}_{pageid}" if pageid else slug


def acquire_commons(out: Path, log: list) -> list[dict]:
    from PIL import Image

    review_path = out / "commons_review.json"
    review: dict = {}
    if review_path.exists():
        try:
            review = json.loads(review_path.read_text())
        except Exception as exc:
            log.append({"commons_review_parse_error": f"{type(exc).__name__}: {exc}"})
    rejects = set(review.get("reject", []))
    reviews = review.get("entries", {})
    commons_dir = out / "commons"
    commons_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    search_failures: list[str] = []

    for bucket, quota in COMMONS_QUOTAS.items():
        # Candidate pool: search first (specified method); category fallback.
        pool: list[dict] = []
        seen_titles: set[str] = set()
        search_failed = False
        for q in COMMONS_SEARCH[bucket]:
            try:
                pages = commons_search(q)
            except Exception as exc:
                search_failed = True
                search_failures.append(f"search {q!r}: {exc}")
                break
            for pg in pages:
                if pg.get("title") not in seen_titles:
                    seen_titles.add(pg.get("title"))
                    pool.append(pg)
            time.sleep(2.0)
        method = "generator=search"
        # Use category fallback when search failed or yielded too few pages.
        if search_failed or len(pool) < quota * 3:
            method = ("generator=categorymembers (fallback; search "
                      f"{'failed' if search_failed else 'yielded <3x quota'} "
                      "candidates)")
            for cat in COMMONS_CATEGORIES[bucket]:
                try:
                    for pg in commons_category(cat):
                        if pg.get("title") not in seen_titles:
                            seen_titles.add(pg.get("title"))
                            pool.append(pg)
                except Exception as exc:
                    search_failures.append(f"category {cat!r}: {exc}")
                time.sleep(2.0)
        log.append({"commons_bucket": bucket, "method": method})

        picked = 0
        for pg in pool:
            if picked >= quota:
                break
            ii = (pg.get("imageinfo") or [{}])[0]
            meta = ii.get("extmetadata") or {}
            licence = (meta.get("LicenseShortName") or {}).get("value", "")
            if not licence_ok(licence):
                continue
            # iiprop has no mime field; judge format from the original URL
            # suffix (jpg/png only) and validate with PIL after download.
            orig_path = urllib.parse.urlparse(ii.get("url", "")).path.lower()
            if not orig_path.endswith((".jpg", ".jpeg", ".png")):
                continue
            if not ii.get("thumburl") or (ii.get("width") or 0) < 480:
                continue
            eid = "commons_" + commons_slug(pg.get("title", "file"), pg.get("pageid"))
            if eid in rejects:
                continue
            ext = ".png" if orig_path.endswith(".png") else ".jpg"
            local = commons_dir / (eid + ext)
            info = download(ii["thumburl"], local)
            try:
                with Image.open(local) as img:
                    img.load()
                    tw, th = img.size
            except Exception as exc:
                log.append({"commons_skip_unreadable": eid,
                            "error": f"{type(exc).__name__}: {exc}"})
                continue
            picked += 1
            artist = strip_html((meta.get("Artist") or {}).get("value", ""))
            credit = strip_html((meta.get("Credit") or {}).get("value", ""))
            who = artist or credit or "unknown"
            page_url = ii.get("descriptionurl", "")
            rev = reviews.get(eid, {})
            parts = [
                {"label": p, "mask_tmp_path": None, "character_index": ci}
                for ci, plist in enumerate(rev.get("parts") or [[]])
                for p in plist
            ] or [{"label": bucket, "mask_tmp_path": None, "character_index": 0}]
            entries.append({
                "id": eid,
                "category": rev.get("category", bucket),
                "stratum": "commons_pending",
                "source_url": page_url,
                "licence": licence,
                "attribution": f"{who} | {licence} | {page_url}",
                "local_file": local.name,
                "local_abs_path_tmp": str(local),
                "sha256": info["sha256"],
                "width": tw,
                "height": th,
                "n_characters": int(rev.get("n_characters", 1)),
                "parts": parts,
                "occlusion_notes": rev.get(
                    "occlusion_notes",
                    "no GT mask; pending manual mask review"),
                "unusual_anatomy": rev.get("unusual_anatomy", []),
                "visible_parts_note": rev.get("visible_parts_note", ""),
                "difficulty": rev.get("difficulty", "medium"),
                "annotation_status": "pending_manual_mask_review",
                "annotator": COMMONS_ANNOTATOR,
                "reviewed": eid in reviews,
                "commons_title": pg.get("title", ""),
                "commons_original_width": ii.get("width"),
                "commons_original_height": ii.get("height"),
            })
    if search_failures:
        log.append({"commons_failures": search_failures})
    return entries


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="/tmp/opencode/val2-ext",
                    help="output dir for images/masks (default: /tmp/opencode/val2-ext)")
    ap.add_argument("--coco-count", type=int, default=12)
    ap.add_argument("--skip-commons", action="store_true")
    ap.add_argument("--skip-lip", action="store_true", help="skip the LIP reachability probe")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST),
                    help=f"manifest path (default: {DEFAULT_MANIFEST})")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log: list = []
    entries: list[dict] = []

    entries += acquire_coco(out, args.coco_count, log)

    lip = None if args.skip_lip else probe_lip()
    if lip:
        log.append({"lip": lip})

    if not args.skip_commons:
        entries += acquire_commons(out, log)

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n")

    def count(pred):
        return sum(1 for e in entries if pred(e))

    summary = {
        "manifest": str(manifest_path),
        "out_dir": str(out),
        "runtime_s": round(time.time() - t0, 1),
        "counts": {
            "coco_gt": count(lambda e: e["stratum"] == "coco_gt"),
            "lip_gt": count(lambda e: e["stratum"] == "lip_gt"),
            "commons_pending": count(lambda e: e["stratum"] == "commons_pending"),
            "total": len(entries),
        },
        "commons_by_category": {
            c: count(lambda e, c=c: e["stratum"] == "commons_pending" and e["category"] == c)
            for c in ("anime", "animal", "traditional", "illustration", "photo")
        },
        "commons_unreviewed": [e["id"] for e in entries
                                if e["stratum"] == "commons_pending" and not e.get("reviewed")],
        "lip": lip,
        "log": log,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

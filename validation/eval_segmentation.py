#!/usr/bin/env python3
"""Validation 2 Phase A: semantic correctness of grounding-sam vs GT.

Pipeline per image: one provider.segment(image, prompts, threshold=0.25) call
(prompts = distinct GT labels mapped label->phrase, underscores to spaces).
Primary GT per label = union of that label's masks across characters
(multi-character scenes: n_characters recorded; a single top-box pred per
label cannot cover both characters, so IoU deflates there by design).

Oracle control: after the pipeline loop, SAM2 is loaded once via the
provider's own _load_sam/_move_inputs and fed each GT label's bbox
(exclusive xyxy [x0,y0,x1,y1], as floats, clipped to image bounds),
separating GDINO box error from SAM mask error. Render3d GT decode specks
can inflate a raw bbox to whole-body; primary oracle uses the bbox after
dropping <0.5%-area components (raw-bbox oracle IoU also recorded).

Boundary-F1: boundary(mask) = mask XOR erode(mask, 3x3 ones kernel);
a pred boundary pixel counts TP for precision if it lies in
dilate(gt_boundary, 5x5 ones) (Chebyshev radius 2px), symmetrically for
recall; F1 = harmonic mean. cv2 defaults for border handling.

Models: SEMENT_GDINO_MODEL / SEMENT_SAM2_MODEL env dirs if set, else the
single snapshot under /tmp/opencode/hf/hub/models--*/snapshots/. Fails
clearly if absent. Weights are local-only (provider loads local_files_only).
COCO overlays go to /tmp/opencode/val2-eval/overlays/ (never committed).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / "src").is_dir():
    sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_THRESHOLD = 0.25
HUB = Path("/tmp/opencode/hf/hub")
GDINO_REPO_DIR = "models--IDEA-Research--grounding-dino-tiny"
SAM2_REPO_DIR = "models--facebook--sam2.1-hiera-small"

# BGR palette, distinct per label (overlay blend order = prompt order).
PALETTE_BGR = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
    (128, 128, 0), (0, 128, 128), (128, 0, 128), (255, 255, 255),
]


def prompt_for_label(label: str) -> str:
    """Only mapping rule: underscores to spaces (head->head, upper_clothing->upper clothing)."""
    return label.replace("_", " ").strip()


def discover_snapshot(repo_dir: str, env_var: str) -> Path:
    import os

    env = os.environ.get(env_var)
    if env:
        path = Path(env).expanduser()
        if (path / "config.json").is_file():
            return path
        raise SystemExit(f"{env_var}={path} has no config.json; refusing to download weights")
    snaps = sorted((HUB / repo_dir / "snapshots").glob("*")) if (HUB / repo_dir).is_dir() else []
    snaps = [s for s in snaps if (s / "config.json").is_file()]
    if not snaps:
        raise SystemExit(
            f"no local snapshot under {HUB / repo_dir}/snapshots/*/config.json; "
            f"set {env_var} to a local snapshot dir (runtime never downloads)"
        )
    return snaps[0]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


def gpu_name(torch_mod) -> str | None:
    try:
        if torch_mod is not None and torch_mod.cuda.is_available():
            return torch_mod.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        name = out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else None
        return name or None
    except Exception:
        return None


def load_mask_bool(path: Path, shape: tuple[int, int]) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        from PIL import Image

        with Image.open(path) as im:
            arr = np.array(im.convert("L"))
        return resize_bool(arr > 127, shape)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            alpha = arr[:, :, 3]
            arr = alpha if alpha.max() > 0 else cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return resize_bool(arr > 127, shape)


def resize_bool(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(mask).astype(bool)
    if mask.shape == shape:
        return mask
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]),
                        interpolation=cv2.INTER_NEAREST) > 0


def bbox_exclusive(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def oracle_bbox(mask: np.ndarray) -> tuple[list[int] | None, list[int] | None, bool]:
    """(used_bbox, raw_bbox, cleaned). Render3d GT masks carry decode-confuse
    speckles (see manifest notes): isolated 1-50px components far from the part
    inflate the raw bbox to near whole-body, which would make the oracle test
    SAM on a wrong box. Drop connected components <0.5% of mask area for the
    used bbox only; raw bbox and a raw-bbox oracle IoU are still recorded."""
    raw = bbox_exclusive(mask)
    if raw is None:
        return None, None, False
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 2:
        return raw, raw, False
    total = float(mask.sum())
    keep = [stats[i, cv2.CC_STAT_AREA] >= 0.005 * total for i in range(1, n)]
    if all(keep):
        return raw, raw, False
    cleaned_mask = np.zeros_like(mask)
    for i, k in enumerate(keep, start=1):
        if k:
            cleaned_mask[_lab == i] = True
    cleaned = bbox_exclusive(cleaned_mask)
    if cleaned is None or cleaned == raw:
        return raw, raw, False
    return cleaned, raw, True


def iou_bool(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


_KERNEL3 = np.ones((3, 3), np.uint8)
_KERNEL5 = np.ones((5, 5), np.uint8)


def boundary_f1(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """Boundary-F1 per module docstring (2px tolerance via 5x5 dilation)."""
    p = pred.astype(np.uint8)
    g = gt.astype(np.uint8)
    pred_b = cv2.bitwise_xor(p, cv2.erode(p, _KERNEL3))
    gt_b = cv2.bitwise_xor(g, cv2.erode(g, _KERNEL3))
    n_pred_b, n_gt_b = int((pred_b > 0).sum()), int((gt_b > 0).sum())
    if n_pred_b == 0 or n_gt_b == 0:
        return 0.0, 0.0, 0.0
    gt_tol = cv2.dilate(gt_b, _KERNEL5) > 0
    pred_tol = cv2.dilate(pred_b, _KERNEL5) > 0
    precision = float(((pred_b > 0) & gt_tol).sum() / n_pred_b)
    recall = float(((gt_b > 0) & pred_tol).sum() / n_gt_b)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return round(f1, 6), round(precision, 6), round(recall, 6)


def resolve_repo_path(p: str) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    cand = REPO_ROOT / path
    return cand if cand.exists() else path


def aggregate(rows: list[dict]) -> dict:
    valid = [r for r in rows if r.get("status") in ("correct", "wrong_box", "missing")]
    n = len(valid)

    def med(key, src):
        vals = [r[key] for r in src if isinstance(r.get(key), (int, float))]
        return round(float(statistics.median(vals)), 4) if vals else None

    counts = {s: sum(1 for r in valid if r["status"] == s) for s in ("correct", "wrong_box", "missing")}
    return {
        "n": n,
        "n_correct": counts["correct"],
        "n_wrong_box": counts["wrong_box"],
        "n_missing": counts["missing"],
        "correct_rate": round(counts["correct"] / n, 4) if n else None,
        "wrong_box_rate": round(counts["wrong_box"] / n, 4) if n else None,
        "missing_rate": round(counts["missing"] / n, 4) if n else None,
        "median_iou": med("iou", valid),
        "median_boundary_f1": med("boundary_f1", valid),
        "median_oracle_iou": med("oracle_iou", valid),
        "median_oracle_iou_raw_bbox": med("oracle_iou_raw_bbox", valid),
    }


def release(torch_mod) -> None:
    gc.collect()
    try:
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--out", default=str(REPO_ROOT / "validation/results/segmentation.json"))
    ap.add_argument("--coco-overlay-dir", default="/tmp/opencode/val2-eval/overlays")
    ap.add_argument("--entry-ids", default=None, help="comma list; default all GT entries")
    ap.add_argument("--skip-oracle", action="store_true", help="debug only")
    args = ap.parse_args()

    start_maxrss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    import torch
    import transformers
    from sement.providers.grounding_sam import GroundingSamProvider, _move_inputs

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    gdino_dir = discover_snapshot(GDINO_REPO_DIR, "SEMENT_GDINO_MODEL")
    sam2_dir = discover_snapshot(SAM2_REPO_DIR, "SEMENT_SAM2_MODEL")
    provider = GroundingSamProvider(gdino_dir=str(gdino_dir), sam2_dir=str(sam2_dir))

    prog_manifest = json.loads((REPO_ROOT / "validation/manifests/programmatic.json").read_text())
    ext_manifest = json.loads((REPO_ROOT / "validation/manifests/external.json").read_text())
    pending = [e for e in ext_manifest if e.get("stratum") == "commons_pending"
               or e.get("annotation_status") == "pending_manual_mask_review"]
    coco_entries = [e for e in ext_manifest if e.get("stratum") == "coco_gt"]
    wanted = {s.strip() for s in args.entry_ids.split(",")} if args.entry_ids else None

    # --- one-time load probe (GDINO and SAM2 separately, fp16/cuda as provider) ---
    load_times_s: dict = {"device": device, "dtype": str(dtype)}
    for key, loader in (("grounding_dino_s", provider._load_gdino), ("sam2_s", provider._load_sam)):
        t0 = time.perf_counter()
        try:
            objs = loader(dtype, device)
            load_times_s[key] = round(time.perf_counter() - t0, 3)
            del objs
        except Exception as exc:  # pipeline loop below will surface per-image errors
            load_times_s[key] = None
            load_times_s[key + "_error"] = f"{type(exc).__name__}: {exc}"
        release(torch)

    prompt_mapping: dict[str, str] = {}
    for e in prog_manifest + coco_entries:
        for p in e.get("parts", []):
            prompt_mapping.setdefault(p["label"], prompt_for_label(p["label"]))

    out_path = Path(args.out)
    prog_overlay_dir = REPO_ROOT / "validation/results/overlays"
    coco_overlay_dir = Path(args.coco_overlay_dir)
    prog_overlay_dir.mkdir(parents=True, exist_ok=True)
    coco_overlay_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    per_image: list[dict] = []
    flat_rows: list[dict] = []
    oracle_plans: list[dict] = []  # {entry_id, image_bgr, gt_by_label, rows_by_label}

    entries: list[tuple[dict, str]] = [(e, "programmatic") for e in prog_manifest]
    entries += [(e, "coco_gt") for e in coco_entries]
    if wanted is not None:
        entries = [(e, s) for e, s in entries if e["id"] in wanted]

    for entry, source in entries:
        eid = entry["id"]
        category = entry.get("category", "")
        stratum_key = "coco_gt" if source == "coco_gt" else category
        difficulty = entry.get("difficulty")
        n_characters = entry.get("n_characters")
        unusual = list(entry.get("unusual_anatomy") or [])

        # GT labels in first-appearance order + per-part meta.
        labels: list[str] = []
        for p in entry.get("parts", []):
            if p["label"] not in labels:
                labels.append(p["label"])
        prompts = [prompt_mapping[l] for l in labels]
        phrase_to_label = {prompt_mapping[l]: l for l in labels}

        rec: dict = {
            "entry_id": eid, "source": source, "category": category,
            "stratum_key": stratum_key, "difficulty": difficulty,
            "n_characters": n_characters, "unusual_anatomy": unusual,
            "image": entry.get("image") or entry.get("local_abs_path_tmp"),
            "width": entry.get("width"), "height": entry.get("height"),
            "prompts": prompts, "wall_time_s": None, "peak_vram_mb": None,
            "error": None, "overlay_path": None, "rows": [],
            "unmatched_draft_labels": [],
        }

        def error_rows(msg: str) -> list[dict]:
            return [{
                "entry_id": eid, "source": source, "stratum_key": stratum_key,
                "category": category, "difficulty": difficulty,
                "n_characters": n_characters, "unusual_anatomy_present": bool(unusual),
                "label": lab, "prompt": prompt_mapping[lab], "status": "error",
                "error": msg, "gt_area": None, "pred_area": None, "iou": None,
                "boundary_f1": None, "oracle_iou": None, "occluded": None,
            } for lab in labels]

        image_bgr = None
        gt_by_label: dict[str, np.ndarray] = {}
        per_char_gt: dict[tuple, np.ndarray] = {}
        per_part_masks: dict[str, dict[str, np.ndarray]] = {}  # label -> part_id -> mask
        occluded_by_label: dict[str, bool] = {}
        vf_min_by_label: dict[str, float | None] = {}
        try:
            if source == "programmatic":
                img_path = resolve_repo_path(entry["image"])
            else:
                img_path = Path(entry["local_abs_path_tmp"])
            image_bgr = cv2.imread(str(img_path))
            if image_bgr is None:
                raise FileNotFoundError(f"image not readable: {img_path}")
            h, w = image_bgr.shape[:2]
            shape = (h, w)
            if source == "coco_gt":
                union_part = next((p for p in entry["parts"] if p.get("character_index") is None), None)
                gt_by_label["person"] = load_mask_bool(Path(union_part["mask_tmp_path"]), shape) \
                    if union_part else np.zeros(shape, bool)
                for p in entry["parts"]:
                    if p.get("character_index") is None:
                        continue
                    m = load_mask_bool(Path(p["mask_tmp_path"]), shape)
                    per_char_gt[(p["character_index"], p["label"])] = m
                    per_part_masks.setdefault(p["label"], {})[f"instance_{p['character_index']}"] = m
                if union_part is None:  # fall back to OR of instances
                    u = np.zeros(shape, bool)
                    for m in per_char_gt.values():
                        u |= m
                    gt_by_label["person"] = u
                for lab in labels:
                    occluded_by_label[lab] = False
                    vf_min_by_label[lab] = None
            else:
                for lab in labels:
                    parts = [p for p in entry["parts"] if p["label"] == lab]
                    union = np.zeros(shape, bool)
                    vfs = [p["visible_fraction"] for p in parts if p.get("visible_fraction") is not None]
                    vf_min_by_label[lab] = min(vfs) if vfs else None
                    occluded_by_label[lab] = any(
                        (p.get("visible_fraction") is not None and p["visible_fraction"] < 0.9)
                        or bool(p.get("occluded_by")) for p in parts
                    )
                    per_part_masks[lab] = {}
                    for p in parts:
                        m = load_mask_bool(resolve_repo_path(p["mask"]), shape)
                        union |= m
                        per_part_masks[lab][p.get("part_id") or p["mask"]] = m
                        ci = p.get("character_index")
                        key = (ci, lab)
                        per_char_gt[key] = (per_char_gt[key] | m) if key in per_char_gt else m
                    gt_by_label[lab] = union
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["rows"] = error_rows(rec["error"])
            per_image.append(rec)
            flat_rows.extend(rec["rows"])
            print(f"[error] {eid} GT/image load: {rec['error']}", flush=True)
            continue

        # --- pipeline: one segment call per image ---
        drafts_by_label: dict[str, object] = {}
        t0 = time.perf_counter()
        try:
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            drafts = provider.segment(image_bgr, prompts, threshold=args.threshold)
            if device == "cuda":
                torch.cuda.synchronize()
                rec["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
        except Exception as exc:
            rec["wall_time_s"] = round(time.perf_counter() - t0, 3)
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["rows"] = error_rows(rec["error"])
            per_image.append(rec)
            flat_rows.extend(rec["rows"])
            print(f"[error] {eid} segment: {rec['error']}", flush=True)
            continue
        rec["wall_time_s"] = round(time.perf_counter() - t0, 3)
        for d in drafts or []:
            lab = phrase_to_label.get(str(d.label).replace("_", " ").strip())
            if lab is None or lab in drafts_by_label:
                rec["unmatched_draft_labels"].append(str(getattr(d, "label", None)))
            else:
                drafts_by_label[lab] = d

        # --- per-label metrics + overlay masks ---
        rows: list[dict] = []
        pred_masks: list[tuple[int, np.ndarray]] = []  # (palette idx, bool mask)
        for idx, lab in enumerate(labels):
            gt = gt_by_label[lab]
            gt_area = int(gt.sum())
            draft = drafts_by_label.get(lab)
            pred = None
            if draft is not None:
                pred = resize_bool(np.asarray(draft.mask) > 0, gt.shape)
                pred_masks.append((idx, pred))
            if gt_area == 0:
                row = {
                    "entry_id": eid, "source": source, "stratum_key": stratum_key,
                    "category": category, "difficulty": difficulty,
                    "n_characters": n_characters, "unusual_anatomy_present": bool(unusual),
                    "label": lab, "prompt": prompt_mapping[lab], "status": "empty_gt",
                    "gt_area": 0, "pred_area": int(pred.sum()) if pred is not None else 0,
                    "intersection": 0, "union": 0, "iou": None, "precision": None,
                    "recall": None, "boundary_f1": None, "boundary_precision": None,
                    "boundary_recall": None, "detection_score": None,
                    "sam_mask_iou_pred": None, "confusion_label": None, "confusion_iou": None,
                    "oracle_iou": None, "oracle_pred_area": None, "oracle_sam_iou_pred": None,
                    "oracle_iou_raw_bbox": None, "oracle_pred_area_raw_bbox": None,
                    "oracle_sam_iou_pred_raw_bbox": None, "oracle_bbox_used": None,
                    "oracle_gt_bbox_raw": None, "oracle_bbox_cleaned_from_specks": False,
                    "gt_bbox": None, "pred_bbox": None,
                    "overlay_color_bgr": list(PALETTE_BGR[idx % len(PALETTE_BGR)]),
                    "occluded": occluded_by_label.get(lab), "visible_fraction_min": vf_min_by_label.get(lab),
                }
                rows.append(row)
                continue
            if pred is None:
                inter, pred_area = 0, 0
                iou = 0.0
                bf1 = bp = br = 0.0
                status = "missing"
                det_score = sam_iou = None
                conf_label = conf_iou = None
            else:
                pred_area = int(pred.sum())
                inter = int(np.logical_and(pred, gt).sum())
                union = int(np.logical_or(pred, gt).sum())
                iou = round(inter / union, 6) if union else 0.0
                bf1, bp, br = boundary_f1(pred, gt)
                status = "correct" if iou >= 0.5 else "wrong_box"
                conf = getattr(draft, "confidence", None)
                det_score = getattr(conf, "detection", None)
                sam_iou = getattr(conf, "mask_iou_pred", None)
                conf_label = conf_iou = None
                if status == "wrong_box":
                    best_lab, best_iou = None, -1.0
                    for other, ogt in gt_by_label.items():
                        v = iou_bool(pred, ogt)
                        if v > best_iou:
                            best_lab, best_iou = other, v
                    conf_label = best_lab if best_iou >= 0.1 else "background_or_other"
                    conf_iou = round(best_iou, 6)
            union = gt_area + pred_area - inter
            # secondary per-character IoU (single-character scenes only)
            secondary = None
            if n_characters == 1:
                sec = {}
                for (ci, clab), cmask in per_char_gt.items():
                    if clab == lab:
                        sec[str(ci)] = round(iou_bool(pred, cmask), 6) if pred is not None else 0.0
                secondary = sec
            per_part = {
                pid: (round(iou_bool(pred, m), 6) if pred is not None else 0.0)
                for pid, m in per_part_masks.get(lab, {}).items()
            }
            rows.append({
                "entry_id": eid, "source": source, "stratum_key": stratum_key,
                "category": category, "difficulty": difficulty,
                "n_characters": n_characters, "unusual_anatomy_present": bool(unusual),
                "label": lab, "prompt": prompt_mapping[lab], "status": status,
                "gt_area": gt_area, "pred_area": pred_area if pred is not None else 0,
                "intersection": inter, "union": union, "iou": iou,
                "precision": round(inter / pred_area, 6) if pred is not None and pred_area else 0.0,
                "recall": round(inter / gt_area, 6) if gt_area else 0.0,
                "boundary_f1": bf1, "boundary_precision": bp, "boundary_recall": br,
                "detection_score": round(float(det_score), 6) if det_score is not None else None,
                "sam_mask_iou_pred": round(float(sam_iou), 6) if sam_iou is not None else None,
                "confusion_label": conf_label, "confusion_iou": conf_iou,
                "oracle_iou": None, "oracle_pred_area": None, "oracle_sam_iou_pred": None,
                    "oracle_iou_raw_bbox": None, "oracle_pred_area_raw_bbox": None,
                    "oracle_sam_iou_pred_raw_bbox": None, "oracle_bbox_used": None,
                    "oracle_gt_bbox_raw": None, "oracle_bbox_cleaned_from_specks": False,
                "gt_bbox": bbox_exclusive(gt),
                "pred_bbox": [int(v) for v in draft.bbox] if draft is not None and getattr(draft, "bbox", None) else None,
                "overlay_color_bgr": list(PALETTE_BGR[idx % len(PALETTE_BGR)]),
                "occluded": occluded_by_label.get(lab),
                "visible_fraction_min": vf_min_by_label.get(lab),
                "secondary_per_character_iou": secondary,
                "secondary_note": None if n_characters == 1 else "skipped_multi_character",
                "per_part_iou": per_part,
            })
        rec["rows"] = rows
        flat_rows.extend(rows)

        # --- overlay (pred masks, alpha 0.45 color over image) ---
        try:
            arr = image_bgr.astype(np.float32)
            for idx, pm in pred_masks:
                color = np.array(PALETTE_BGR[idx % len(PALETTE_BGR)], dtype=np.float32)
                arr[pm] = 0.55 * arr[pm] + 0.45 * color
            overlay = arr.astype(np.uint8)
            if source == "programmatic":
                opath = prog_overlay_dir / f"{eid}.png"
                rec["overlay_path"] = str(opath.relative_to(REPO_ROOT))
            else:
                opath = coco_overlay_dir / f"{eid}.png"
                rec["overlay_path"] = str(opath)
            if not cv2.imwrite(str(opath), overlay):
                raise OSError(f"overlay write failed: {opath}")
        except Exception as exc:
            rec["overlay_error"] = f"{type(exc).__name__}: {exc}"

        oracle_plans.append({"entry_id": eid, "image_bgr": image_bgr,
                             "gt_by_label": gt_by_label, "rows": rows})
        per_image.append(rec)
        n_corr = sum(1 for r in rows if r["status"] == "correct")
        print(f"[{eid}] wall={rec['wall_time_s']}s vram={rec['peak_vram_mb']}MB "
              f"correct={n_corr}/{len(rows)}", flush=True)

    # --- oracle-box control: one SAM load, GT bboxes ---
    if not args.skip_oracle and oracle_plans:
        sam_proc = sam_model = None
        try:
            sam_proc, sam_model = provider._load_sam(dtype, device)
            for plan in oracle_plans:
                img = plan["image_bgr"]
                from PIL import Image as PILImage

                pil = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                hh, ww = img.shape[:2]
                def predict(box_list, gt_mask):
                    box = [max(0.0, min(float(box_list[0]), ww)), max(0.0, min(float(box_list[1]), hh)),
                           max(0.0, min(float(box_list[2]), ww)), max(0.0, min(float(box_list[3]), hh))]
                    inputs = sam_proc(images=pil, input_boxes=[[box]], return_tensors="pt")
                    inputs = _move_inputs(inputs, torch, device, dtype)
                    with torch.no_grad():
                        out = sam_model(**inputs, multimask_output=False)
                    pm = getattr(out, "pred_masks", None)
                    if pm is None and isinstance(out, dict):
                        pm = out.get("pred_masks")
                    processed = sam_proc.post_process_masks(
                        pm.cpu() if hasattr(pm, "cpu") else pm, original_sizes=[(hh, ww)])[0]
                    arr = np.asarray(processed.detach().cpu() if hasattr(processed, "detach") else processed)
                    if arr.ndim == 4:
                        arr = arr[0, 0]
                    elif arr.ndim == 3:
                        arr = arr[0]
                    omask = resize_bool(arr.astype(bool) if arr.dtype == bool else arr > 0, gt_mask.shape)
                    raw = getattr(out, "iou_scores", None)
                    if raw is None and isinstance(out, dict):
                        raw = out.get("iou_scores", out.get("predicted_iou"))
                    vals = []
                    if raw is not None:
                        try:
                            vals = [float(v) for v in np.asarray(
                                raw.detach().cpu() if hasattr(raw, "detach") else raw).ravel()]
                        except Exception:
                            vals = []
                    return (round(iou_bool(omask, gt_mask), 6), int(omask.sum()),
                            round(vals[0], 6) if vals else None)

                for row in plan["rows"]:
                    if row.get("status") == "empty_gt":
                        continue
                    gt = plan["gt_by_label"].get(row["label"])
                    used_box, raw_box, cleaned = oracle_bbox(gt) if gt is not None else (None, None, False)
                    row["oracle_bbox_used"] = used_box
                    row["oracle_gt_bbox_raw"] = raw_box
                    row["oracle_bbox_cleaned_from_specks"] = cleaned
                    if used_box is None:
                        continue
                    try:
                        oiou, oarea, osam = predict(used_box, gt)
                        row["oracle_iou"], row["oracle_pred_area"] = oiou, oarea
                        row["oracle_sam_iou_pred"] = osam
                        if cleaned:
                            riou, rarea, rsam = predict(raw_box, gt)
                            row["oracle_iou_raw_bbox"], row["oracle_pred_area_raw_bbox"] = riou, rarea
                            row["oracle_sam_iou_pred_raw_bbox"] = rsam
                        else:
                            row["oracle_iou_raw_bbox"], row["oracle_pred_area_raw_bbox"] = oiou, oarea
                            row["oracle_sam_iou_pred_raw_bbox"] = osam
                    except Exception as exc:
                        row["oracle_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            del sam_model, sam_proc
            release(torch)

    failures = [{k: r.get(k) for k in (
        "entry_id", "source", "stratum_key", "label", "prompt", "status", "iou",
        "detection_score", "sam_mask_iou_pred", "confusion_label", "confusion_iou",
        "oracle_iou", "gt_area", "pred_area", "error")}
        for r in flat_rows if r.get("status") not in ("correct",)]
    failures = [f for f in failures if f.get("status") != "empty_gt"]

    def group_agg(key_fn):
        groups: dict[str, list[dict]] = {}
        for r in flat_rows:
            groups.setdefault(key_fn(r), []).append(r)
        return {k: aggregate(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}

    aggregates = {
        "overall": aggregate(flat_rows),
        "by_stratum": group_agg(lambda r: r["stratum_key"]),
        "by_difficulty": group_agg(lambda r: r.get("difficulty")),
        "by_occluded": {
            "occluded": aggregate([r for r in flat_rows if r.get("occluded") is True]),
            "not_occluded": aggregate([r for r in flat_rows if r.get("occluded") is not True]),
        },
        "by_unusual_anatomy": {
            "present": aggregate([r for r in flat_rows if r.get("unusual_anatomy_present")]),
            "absent": aggregate([r for r in flat_rows if not r.get("unusual_anatomy_present")]),
        },
    }

    end_maxrss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    header = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device,
        "dtype": str(dtype),
        "gpu_name": gpu_name(torch),
        "threshold": args.threshold,
        "prompt_mapping": prompt_mapping,
        "prompt_mapping_rule": "label.replace('_',' ') only; no other special cases",
        "primary_metric": "label-union GT across characters per label (COCO: union person mask); "
                          "single top-box pred per label, so multi-character scenes deflate by design",
        "boundary_f1_definition": "boundary=mask XOR erode(mask,3x3); pred boundary in dilate(gt_boundary,5x5) "
                                  "counts TP (2px Chebyshev); symmetric recall; harmonic-mean F1 (cv2 defaults)",
        "oracle_definition": "SAM2 (provider _load_sam) fed GT bbox exclusive xyxy as floats clipped to image; "
                             "one SAM load for all oracle rows; oracle masks not overlaid; primary oracle_iou uses "
                             "speck-cleaned bbox (components <0.5% of mask area dropped, see oracle_bbox) when it "
                             "differs from raw, with oracle_iou_raw_bbox always recorded for comparison",
        "load_times_s": load_times_s,
        "models": {
            "grounding_dino": {"snapshot_basename": gdino_dir.name, "config_sha256": sha256_file(gdino_dir / "config.json")},
            "sam2": {"snapshot_basename": sam2_dir.name, "config_sha256": sha256_file(sam2_dir / "config.json")},
        },
        "counts": {
            "programmatic_entries": len(prog_manifest),
            "coco_gt_entries": len(coco_entries),
            "commons_pending_excluded": len(pending),
            "images_attempted": len(per_image),
            "images_with_error": sum(1 for r in per_image if r.get("error")),
            "label_rows": len(flat_rows),
            "n_characters_note": "per-image n_characters recorded in per_image",
        },
        "pending_external_ids": [e["id"] for e in pending],
        "ram_peak_delta_coarse": {
            "start_maxrss_kb": start_maxrss_kb,
            "end_maxrss_kb": end_maxrss_kb,
            "delta_mb": round((end_maxrss_kb - start_maxrss_kb) / 1024, 1),
            "note": "ru_maxrss monotonic peak RSS; delta = coarse peak-RSS growth, not current RAM",
        },
        "note": "IoU>=0.5 correct; wrong_box = pred exists IoU<0.5; missing = no draft; empty_gt excluded from aggregates",
    }

    result = {"header": header, "aggregates": aggregates,
              "per_image": per_image, "failures": failures}
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(aggregates, indent=2), flush=True)
    print(f"wrote {out_path} rows={len(flat_rows)} failures={len(failures)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

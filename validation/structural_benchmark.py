"""Phase B structural-editing benchmark (Validation 2): existing axial warp
(src/sement/ops/warp.py) + fill stages on real rendered/drawn character
artwork with exact GT masks and clean plates. No new engine ops.

Run: .venv/bin/python validation/structural_benchmark.py
Writes validation/results/structural.json and validation/results/structural/*.png.
Temp projects under /tmp/opencode/val2-structural/<case>/.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")) if (ROOT / "src").is_dir() else None
os.environ.setdefault("SEMENT_LAMA_MODEL", "/tmp/opencode/lama/inpainting_lama_2025jan.onnx")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sement.composite import to_bool_mask  # noqa: E402
from sement.engine import Engine, decode_image, decode_mask  # noqa: E402
from sement.ops.warp import destination_footprint  # noqa: E402

MANIFEST_PATH = ROOT / "validation" / "manifests" / "programmatic.json"
RESULTS_DIR = ROOT / "validation" / "results"
VIS_DIR = RESULTS_DIR / "structural"
OUT_JSON = RESULTS_DIR / "structural.json"
TMP_ROOT = Path("/tmp/opencode/val2-structural")
LAMA_PATH = Path(os.environ["SEMENT_LAMA_MODEL"])
PHOTO_PATH = Path("/tmp/opencode/e1samples/photo_man.jpg")

OP_LABEL = "extend"  # per-case op_type set below


# ---------------------------------------------------------------- helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def load_mask_bool(rel: str) -> np.ndarray:
    p = ROOT / rel
    arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if arr is None:
        from PIL import Image
        with Image.open(p) as im:
            arr = np.array(im.convert("L"))
    if arr.ndim == 3:
        arr = arr[:, :, 3] if arr.shape[2] == 4 and arr[:, :, 3].max() > 0 else cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    return arr > 127


def load_bgr(rel_or_abs) -> np.ndarray:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = ROOT / p
    arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(str(p))
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr


def scene_index(manifest):
    return {s["id"]: s for s in manifest}


def part_of(scene, label):
    for part in scene["parts"]:
        if part["label"] == label:
            return part
    raise KeyError(f"{scene['id']} has no part {label!r}")


def clean_mask(mask: np.ndarray, frac: float = 0.20):
    """Drop decode specks: keep components with area >= frac * largest component.

    Programmatic GT masks carry material-override decode confusion specks
    (manifest notes decode_confusion_px); a stray speck otherwise hijacks
    PCA extremes (observed: B8 anchor at a hip speck). Returns (cleaned, stats).
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask.copy(), {"components_total": 0, "components_kept": 0,
                              "largest_component_px": 0, "raw_px": int(mask.sum()), "cleaned_px": int(mask.sum())}
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.max())
    thresh = frac * largest
    keep = np.zeros(n, dtype=bool)
    keep[1:] = areas >= thresh
    cleaned = keep[labels]
    return cleaned, {
        "components_total": int(n - 1),
        "components_kept": int(keep[1:].sum()),
        "largest_component_px": largest,
        "keep_threshold_px": float(thresh),
        "raw_px": int(mask.sum()),
        "cleaned_px": int(cleaned.sum()),
    }


def derive_anchor_tip(arm_mask: np.ndarray, torso_mask: np.ndarray):
    """PCA axis of arm-mask pixels, oriented away from torso centroid.

    tip     = mask pixel with max projection on +axis (away from torso)
    anchor  = proximal-extreme pixel inset along +axis by 10% of the
              projection range (shoulder-ish point).
    Returns dict with anchor/tip (float [x,y]), axis, torso/arm centroids,
    projection range, tip/proximal extreme pixels.
    """
    ys, xs = np.nonzero(arm_mask)
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    centroid = pts.mean(axis=0)
    tys, txs = np.nonzero(torso_mask)
    torso_centroid = np.array([txs.mean(), tys.mean()], dtype=np.float64)
    centered = pts - centroid
    cov = (centered.T @ centered) / max(len(pts) - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, int(np.argmax(evals))]
    if float(np.dot(centroid - torso_centroid, axis)) < 0:
        axis = -axis
    proj = centered @ axis
    imax = int(np.argmax(proj))  # first max: deterministic (row-major order)
    imin = int(np.argmin(proj))
    tip = pts[imax]
    proximal = pts[imin]
    prange = float(proj.max() - proj.min())
    anchor = proximal + axis * (0.10 * prange)
    # deterministic tie-break documentation: np.argmax picks first occurrence
    ncomp = int(cv2.connectedComponents(arm_mask.astype(np.uint8))[0] - 1)
    return {
        "anchor": [float(anchor[0]), float(anchor[1])],
        "tip": [float(tip[0]), float(tip[1])],
        "proximal_extreme": [float(proximal[0]), float(proximal[1])],
        "axis": [float(axis[0]), float(axis[1])],
        "torso_centroid": [float(torso_centroid[0]), float(torso_centroid[1])],
        "arm_centroid": [float(centroid[0]), float(centroid[1])],
        "proj_range_px": prange,
        "mask_components": ncomp,
        "mask_px": int(arm_mask.sum()),
    }


def save_mask_png(path: Path, mask: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", (mask.astype(np.uint8) * 255))
    if not ok:
        raise RuntimeError(f"encode failed {path}")
    path.write_bytes(enc.tobytes())
    return path


def save_png(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
    if not ok:
        raise RuntimeError(f"encode failed {path}")
    path.write_bytes(enc.tobytes())
    return path


def mae_psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray):
    n = int(mask.sum())
    if n == 0:
        return None, None, "empty_mask"
    d = a.astype(np.float64) - b.astype(np.float64)
    vals = d[mask]
    mae = float(np.abs(vals).mean())
    mse = float((vals ** 2).mean())
    if mse == 0:
        return round(mae, 4), None, "psnr_infinite_exact_match"
    psnr = float(10.0 * np.log10(255.0 ** 2 / mse))
    return round(mae, 4), round(psnr, 3), None


def endpoint(out: np.ndarray, orig: np.ndarray, anchor, target_tip, u_dst,
             roi_mask, restrict_mask=None):
    """Achieved tip = diff-region pixel farthest along u_dst from anchor in ROI."""
    anchor = np.asarray(anchor, dtype=np.float64)
    target_tip = np.asarray(target_tip, dtype=np.float64)
    u_dst = np.asarray(u_dst, dtype=np.float64)
    diff = np.any(out != orig, axis=2) if out.ndim == 3 else (out != orig)
    cand = diff & roi_mask
    if restrict_mask is not None:
        cand = cand & restrict_mask
    ys, xs = np.nonzero(cand)
    if len(xs) == 0:
        return {"achieved_tip": None, "error_px": None, "n_candidates": 0}
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    proj = (pts - anchor) @ u_dst
    best = float(proj.max())
    sel = np.nonzero(proj == best)[0]
    # deterministic tie-break: smallest (y, x)
    order = sorted(sel.tolist(), key=lambda i: (int(ys[i]), int(xs[i])))
    i = order[0]
    p = pts[i]
    return {
        "achieved_tip": [float(p[0]), float(p[1])],
        "error_px": round(float(np.linalg.norm(p - target_tip)), 3),
        "n_candidates": int(len(xs)),
    }


def dilated_bbox(mask: np.ndarray, pad: int) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    roi = np.zeros(mask.shape, dtype=bool)
    roi[y0:y1, x0:x1] = True
    return roi


def classify(op_type: str, variant: str, err, outside_px, degraded: bool, failed: bool):
    """Mechanical verdict per case (thresholds stated in JSON header)."""
    if failed:
        return "unsupported"
    if err is None:
        return "unsupported"
    if outside_px not in (0, None):
        return "unsupported"
    limited = False
    if degraded:
        limited = True
    if err > 40:
        return "unsupported"
    if err > 15:
        limited = True
    if op_type == "shorten" and variant == "warp_only":
        limited = True  # vacated region left as warped texture by design
    if op_type == "move" and variant == "warp_only":
        limited = True  # vacated original arm location not filled
    return "limited" if limited else "supported"


# ---------------------------------------------------------------- engine stage helpers

def fresh_engine(case_id: str, scene) -> Engine:
    cdir = TMP_ROOT / case_id
    if cdir.exists():
        shutil.rmtree(cdir)
    proj = cdir / "project"
    return Engine.create(proj, ROOT / scene["image"], kind=scene["category"])


def import_region(engine: Engine, case_dir: Path, name: str, mask: np.ndarray,
                  label: str, character_id: str = "charA") -> str:
    mp = save_mask_png(case_dir / "masks" / f"{name}.png", mask)
    regions = engine.import_masks([{"label": label, "mask": str(mp), "character_id": character_id}])
    return regions[0].id


def run_stage(engine: Engine, request: dict):
    t0 = time.perf_counter()
    plan = engine.build_plan(request)
    result = engine.execute_plan(plan)
    engine.commit(result, confirm_degraded=True)
    dt = time.perf_counter() - t0
    return result, dt


# ---------------------------------------------------------------- case runner

def run_case(case: dict, scenes) -> dict:
    case_id = case["id"]
    t_case0 = time.perf_counter()
    scene = scenes[case["scene"]]
    arm_label = case["arm_label"]
    arm_part = part_of(scene, arm_label)
    torso_part = part_of(scene, "upper_clothing")
    arm_mask_raw = load_mask_bool(arm_part["mask"])
    arm_mask, arm_clean_stats = clean_mask(arm_mask_raw)
    torso_mask_raw = load_mask_bool(torso_part["mask"])
    torso_mask, torso_clean_stats = clean_mask(torso_mask_raw)
    plate = load_bgr(scene["clean_plate"]) if scene.get("clean_plate") else None
    plate_rel = scene.get("clean_plate")

    deriv = derive_anchor_tip(arm_mask, torso_mask)
    anchor = np.asarray(deriv["anchor"], dtype=np.float64)
    tip = np.asarray(deriv["tip"], dtype=np.float64)
    u_src = (tip - anchor) / np.linalg.norm(tip - anchor)
    perp_src = np.array([-u_src[1], u_src[0]])

    op_type = case["op_type"]
    if op_type == "move":
        target_tip = tip + perp_src * case["perp_px"] + u_src * (case["axial_frac"] * float(np.linalg.norm(tip - anchor)))
    else:
        target_tip = anchor + (tip - anchor) * case["scale"]
    scale_actual = float(np.linalg.norm(target_tip - anchor) / np.linalg.norm(tip - anchor))
    u_dst = (target_tip - anchor) / np.linalg.norm(target_tip - anchor)

    warp_params = {
        "anchor": [float(anchor[0]), float(anchor[1])],
        "tip": [float(tip[0]), float(tip[1])],
        "target_tip": [float(target_tip[0]), float(target_tip[1])],
        "kind": scene["category"],
    }
    footprint = destination_footprint(arm_mask, warp_params)
    # holes as the engine will compute them (preview stage exposes them too)
    roi = dilated_bbox(arm_mask | footprint, 80)

    # vacated mask definitions
    vacated = None
    vacated_def = None
    if op_type == "shorten":
        ys, xs = np.nonzero(arm_mask)
        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        s = (pts - anchor) @ u_src
        s_new = float((target_tip - anchor) @ u_src)
        vacated = np.zeros(arm_mask.shape, dtype=bool)
        vacated[ys[s > s_new], xs[s > s_new]] = True
        vacated_def = "arm_mask pixels with axial projection (along anchor->tip unit axis) > (target_tip-anchor) projection"
    elif op_type == "move":
        vacated = arm_mask & ~footprint
        vacated_def = "original arm mask minus destination footprint of the moved (rotated+scaled) mask"

    engine = fresh_engine(case_id, scene)
    cdir = TMP_ROOT / case_id
    orig = engine.source_array()
    arm_region_id = import_region(engine, cdir, "arm_gt", arm_mask, arm_label)

    stages = []
    providers = []
    degraded_flags = []
    union_expanded = np.zeros(orig.shape[:2], dtype=bool)
    hole_mask = np.zeros(orig.shape[:2], dtype=bool)
    fill_mask = np.zeros(orig.shape[:2], dtype=bool)
    final_out = None
    endpoint_warp_stage = None
    warp_out = None
    error = None
    failed = False

    try:
        # --- stage 1: warp ---
        res1, dt1 = run_stage(engine, {
            "op": "warp", "region_id": arm_region_id,
            "provider_id": "core-warp", "params": dict(warp_params),
        })
        stages.append({"stage": "warp", "provider": res1.actual_provider, "wall_s": round(dt1, 3), "degraded": bool(res1.degraded)})
        providers.append(res1.actual_provider)
        degraded_flags.append(bool(res1.degraded))
        warp_out = decode_image(engine.store.get_bytes(res1.preview_blob))
        if res1.affected_blob:
            union_expanded |= decode_mask(engine.store.get_bytes(res1.affected_blob), orig.shape[:2])
        if res1.uncertainty_blob:
            hole_mask = decode_mask(engine.store.get_bytes(res1.uncertainty_blob), orig.shape[:2])
            union_expanded |= hole_mask
        restrict = footprint if op_type == "shorten" else None
        endpoint_warp_stage = endpoint(warp_out, orig, anchor, target_tip, u_dst, roi, restrict)

        # --- stage 2 (optional fill) ---
        fill_kind = case.get("fill")  # None | "lama_hole" | "lama_vacated"
        if fill_kind == "lama_hole":
            if hole_mask.any():
                fill_mask = hole_mask.copy()
                rid = import_region(engine, cdir, "hole", hole_mask, f"{arm_label}_hole")
                res2, dt2 = run_stage(engine, {
                    "op": "fill", "region_id": rid, "provider_id": "lama-onnx", "params": {},
                })
                stages.append({"stage": "fill_lama_hole", "provider": res2.actual_provider, "wall_s": round(dt2, 3), "degraded": bool(res2.degraded)})
                providers.append(res2.actual_provider)
                degraded_flags.append(bool(res2.degraded))
                if res2.affected_blob:
                    union_expanded |= decode_mask(engine.store.get_bytes(res2.affected_blob), orig.shape[:2])
                union_expanded |= fill_mask
            else:
                stages.append({"stage": "fill_lama_hole", "provider": None, "wall_s": 0.0, "degraded": False, "skipped_reason": "hole mask empty"})
        elif fill_kind == "lama_vacated":
            if vacated is not None and vacated.any():
                fill_mask = vacated.copy()
                rid = import_region(engine, cdir, "vacated", vacated, f"{arm_label}_vacated")
                res2, dt2 = run_stage(engine, {
                    "op": "fill", "region_id": rid, "provider_id": "lama-onnx", "params": {},
                })
                stages.append({"stage": "fill_lama_vacated", "provider": res2.actual_provider, "wall_s": round(dt2, 3), "degraded": bool(res2.degraded)})
                providers.append(res2.actual_provider)
                degraded_flags.append(bool(res2.degraded))
                if res2.affected_blob:
                    union_expanded |= decode_mask(engine.store.get_bytes(res2.affected_blob), orig.shape[:2])
                union_expanded |= fill_mask
            else:
                stages.append({"stage": "fill_lama_vacated", "provider": None, "wall_s": 0.0, "degraded": False, "skipped_reason": "vacated mask empty"})

        final_out = engine.current_array()
    except Exception as exc:  # noqa: BLE001 - record honestly, keep other cases
        failed = True
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    row = {
        "id": case_id,
        "description": case["description"],
        "op_type": op_type,
        "variant": case["variant"],
        "scene": case["scene"],
        "category": scene["category"],
        "arm_label": arm_label,
        "arm_part_id": arm_part.get("part_id"),
        "occluded_by": arm_part.get("occluded_by"),
        "visible_fraction": arm_part.get("visible_fraction"),
        "derivation": deriv,
        "arm_mask_cleaning": arm_clean_stats,
        "torso_mask_cleaning": torso_clean_stats,
        "target_out_of_bounds": bool(
            not (0 <= target_tip[0] < arm_mask.shape[1] and 0 <= target_tip[1] < arm_mask.shape[0])
        ),
        "image_shape_hw": list(arm_mask.shape),
        "target_tip": [float(target_tip[0]), float(target_tip[1])],
        "scale_requested": case.get("scale"),
        "scale_actual_anchor_tip": round(scale_actual, 4),
        "status": "failed" if failed else "completed",
        "error": error,
        "providers_used": providers,
        "stages": stages,
        "degraded": degraded_flags,
        "hole_px": int(hole_mask.sum()),
        "vacated_px": int(vacated.sum()) if vacated is not None else None,
        "vacated_definition": vacated_def,
        "endpoint_error_px": None,
        "endpoint_error_warp_stage_px": None,
        "achieved_tip": None,
        "outside_expanded_diff_px": None,
        "outside_expanded_diff_max": None,
        "hole_MAE_vs_plate": None,
        "hole_PSNR_vs_plate": None,
        "hole_metric_note": None,
        "vacated_MAE_vs_plate": None,
        "clean_plate": plate_rel,
        "wall_s_total": round(time.perf_counter() - t_case0, 3),
        "verdict": None,
    }

    if endpoint_warp_stage is not None:
        row["endpoint_error_warp_stage_px"] = endpoint_warp_stage["error_px"]

    if not failed and final_out is not None:
        restrict = footprint if op_type == "shorten" else None
        ep = endpoint(final_out, orig, anchor, target_tip, u_dst, roi, restrict)
        row["endpoint_error_px"] = ep["error_px"]
        row["achieved_tip"] = ep["achieved_tip"]
        row["endpoint_method"] = (
            "farthest diff pixel along target axis from anchor within ROI "
            "(bbox of arm|footprint dilated 80px); shortened cases restricted to destination footprint"
        )
        diff_any = np.any(final_out != orig, axis=2)
        outside = diff_any & ~union_expanded
        row["outside_expanded_diff_px"] = int(outside.sum())
        if outside.any():
            row["outside_expanded_diff_max"] = int(np.abs(final_out.astype(np.int32) - orig.astype(np.int32))[outside].max())
        else:
            row["outside_expanded_diff_max"] = 0
        if plate is not None and plate.shape == final_out.shape:
            mae, psnr, note = mae_psnr(final_out, plate, hole_mask)
            row["hole_MAE_vs_plate"] = mae
            row["hole_PSNR_vs_plate"] = psnr
            row["hole_metric_note"] = note
            if vacated is not None:
                vmae, _, vnote = mae_psnr(final_out, plate, vacated)
                row["vacated_MAE_vs_plate"] = vmae
                row["vacated_metric_note"] = vnote
        else:
            row["hole_metric_note"] = "no clean plate in manifest"
        row["verdict"] = classify(op_type, case["variant"], row["endpoint_error_px"],
                                  row["outside_expanded_diff_px"], any(degraded_flags), False)
        # visuals (own-assets cases only)
        after_path = save_png(VIS_DIR / f"{case_id}_after.png", final_out)
        ref = plate if (plate is not None and plate.shape == final_out.shape) else orig
        diff_arr = np.clip(np.abs(final_out.astype(np.int32) - ref.astype(np.int32)) * 4, 0, 255).astype(np.uint8)
        diff_path = save_png(VIS_DIR / f"{case_id}_diff.png", diff_arr)
        row["visuals"] = {
            "after": str(after_path.relative_to(ROOT)),
            "diff": str(diff_path.relative_to(ROOT)),
            "diff_reference": "clean_plate" if ref is plate else "original",
            "diff_amplification": 4,
            "after_bytes": after_path.stat().st_size,
            "diff_bytes": diff_path.stat().st_size,
        }
        row["output_sha256"] = sha256_bytes(engine.current_image_bytes())
        row["output_array_shape"] = list(final_out.shape)
    else:
        row["verdict"] = classify(op_type, case["variant"], None, None, any(degraded_flags), True)

    print(f"{case_id}: status={row['status']} verdict={row['verdict']} "
          f"endpoint_err={row['endpoint_error_px']} outside={row['outside_expanded_diff_px']} "
          f"hole_px={row['hole_px']} vacated_px={row['vacated_px']}", flush=True)
    return row


def run_determinism(scenes, s1_row) -> dict:
    """S10: rerun S1 spec in a fresh project; compare output sha256."""
    case = {
        "id": "S10", "description": "Determinism rerun of S1 (B7 arm_right x1.30 warp only) in fresh project",
        "scene": "B7", "arm_label": "arm_right", "op_type": "extend",
        "variant": "warp_only", "scale": 1.30, "fill": None,
    }
    row = run_case(case, scenes)
    row["id"] = "S10"
    row["rerun_of"] = "S1"
    row["sha256_match_s1"] = bool(s1_row.get("output_sha256") and row.get("output_sha256") == s1_row.get("output_sha256"))
    row["verdict"] = "determinism_check"
    return row


def photo_case() -> dict:
    exists = PHOTO_PATH.is_file()
    shape = None
    if exists:
        arr = cv2.imread(str(PHOTO_PATH))
        shape = list(arr.shape) if arr is not None else None
    return {
        "id": "PHOTO",
        "description": "Extend visible arm on /tmp/opencode/e1samples/photo_man.jpg",
        "op_type": "extend",
        "variant": "warp_only",
        "scene": "photo_man (external sample)",
        "status": "skipped_no_gt_mask",
        "reason": (
            "No trustworthy GT arm mask available in the light (.venv) environment: "
            "grounding-sam segmentation needs the generative extra owned by a parallel lane, "
            "and segmentation predictions must not be used as GT. Additionally the photo shows "
            "both arms crossed over the torso (viewed directly), so no free extended arm is "
            "visible to extend axially."
        ),
        "photo_exists": exists,
        "photo_path": str(PHOTO_PATH),
        "photo_shape_bgr": shape,
        "verdict": "skipped",
    }


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text())
    scenes = scene_index(manifest)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    cases_spec = [
        {"id": "S1", "description": "Extend B7 right arm x1.30, warp only", "scene": "B7", "arm_label": "arm_right", "op_type": "extend", "variant": "warp_only", "scale": 1.30, "fill": None},
        {"id": "S2", "description": "Extend B7 right arm x1.30, warp + LaMa fill over warp hole (uncertainty) mask", "scene": "B7", "arm_label": "arm_right", "op_type": "extend", "variant": "warp+fill_lama_hole", "scale": 1.30, "fill": "lama_hole"},
        {"id": "S3", "description": "Shorten B8 left arm x0.75, warp only (measure vacated region vs clean plate)", "scene": "B8", "arm_label": "arm_left", "op_type": "shorten", "variant": "warp_only", "scale": 0.75, "fill": None},
        {"id": "S4", "description": "Shorten B8 left arm x0.75 + LaMa fill of vacated region", "scene": "B8", "arm_label": "arm_left", "op_type": "shorten", "variant": "warp+fill_lama_vacated", "scale": 0.75, "fill": "lama_vacated"},
        {"id": "S5", "description": "Extend B2 raised/bent right arm x1.25, warp only", "scene": "B2", "arm_label": "arm_right", "op_type": "extend", "variant": "warp_only", "scale": 1.25, "fill": None},
        {"id": "S6", "description": "Extend B3 occluded left arm (behind box prop) x1.25, warp only", "scene": "B3", "arm_label": "arm_left", "op_type": "extend", "variant": "warp_only", "scale": 1.25, "fill": None},
        {"id": "S7", "description": "Extend P4 pixel-art right arm x1.30, warp only (nearest path)", "scene": "P4", "arm_label": "arm_right", "op_type": "extend", "variant": "warp_only", "scale": 1.30, "fill": None},
        {"id": "S8", "description": "Extend F1 flat right arm x1.30, warp only", "scene": "F1", "arm_label": "arm_right", "op_type": "extend", "variant": "warp_only", "scale": 1.30, "fill": None},
        {"id": "S9", "description": "Move test B1 hangs-down right arm: target_tip displaced perpendicular 40px and axially +15% of anchor->tip length, warp, then LaMa-fill vacated original-arm region", "scene": "B1", "arm_label": "arm_right", "op_type": "move", "variant": "warp+fill_lama_vacated", "perp_px": 40.0, "axial_frac": 0.15, "fill": "lama_vacated"},
    ]

    rows = []
    s1_row = None
    for spec in cases_spec:
        row = run_case(spec, scenes)
        rows.append(row)
        if spec["id"] == "S1":
            s1_row = row

    s10 = run_determinism(scenes, s1_row or {})
    rows.append(s10)
    rows.append(photo_case())

    # summary counts per op type (S10 determinism rerun excluded; PHOTO counted skipped under extend)
    summary = {}
    for op in ("extend", "shorten", "move"):
        counts = {"supported": 0, "limited": 0, "unsupported": 0, "skipped": 0, "failed": 0}
        for r in rows:
            if r.get("op_type") != op or r["id"] == "S10":
                continue
            v = r.get("verdict")
            if v in counts:
                counts[v] += 1
            elif r.get("status") == "skipped_no_gt_mask":
                counts["skipped"] += 1
        summary[op] = counts

    import onnxruntime
    lama_used = any("lama-onnx" in (r.get("providers_used") or []) or
                    any(s.get("provider") == "lama-onnx" for s in r.get("stages", [])) for r in rows)
    header = {
        "benchmark": "structural axial warp (+fill stages) on rendered/drawn artwork with GT masks",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head(),
        "script": "validation/structural_benchmark.py",
        "manifest": "validation/manifests/programmatic.json",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cv2": cv2.__version__,
        "onnxruntime": onnxruntime.__version__,
        "lama_model": {
            "path": str(LAMA_PATH),
            "exists": LAMA_PATH.is_file(),
            "sha256": sha256_file(LAMA_PATH) if LAMA_PATH.is_file() else None,
            "used": bool(lama_used),
        },
        "methodology": {
            "anchor_tip_rule": "PCA principal axis of GT arm-mask pixels, oriented away from upper_clothing (torso) centroid. tip = distal extreme pixel along +axis. anchor = proximal extreme pixel inset along +axis by 10% of projection range.",
            "gt_mask_cleaning": "Before derivation/import, GT masks are speck-filtered: keep connected components with area >= 20% of the largest component (per-case raw/kept counts in arm_mask_cleaning/torso_mask_cleaning). Raw masks carry material-override decode specks (e.g. B8 arm_left: 263 components, largest 4538px, remainder specks incl. one at (375,632) that hijacked PCA extremes with the raw mask; B3 arm_left: 223 components of which 3 fragments >=20% of largest are the real visible arm pieces). The cleaned mask is the imported warp region; hole/vacated/ROI/footprint all derive from it.",
            "torso_part_label": "upper_clothing",
            "extend_target": "target_tip = anchor + (tip-anchor)*scale_factor",
            "shorten_target": "target_tip = anchor + (tip-anchor)*scale_factor (0.75)",
            "move_target": "target_tip = tip + perp_src*40px + axis_src*(0.15*|tip-anchor|), perp_src/axis_src from warp anchor->tip vector. Warp math (ops/warp.py) supports this as rotation+axial scale about anchor (perp coordinate preserved, scale=|target-anchor|/|tip-anchor| must be in [0.7,1.6]); it does not bend limbs.",
            "hole_definition": "Engine warp uncertainty blob: destination-footprint pixels whose rounded sampled source lies outside the source limb mask (warp.py holes); Telea-filled inside warp, also stage-2 fill mask source for S2.",
            "vacated_shorten_definition": "GT arm-mask pixels with axial projection along anchor->tip axis greater than (target_tip-anchor) projection.",
            "vacated_move_definition": "original arm mask minus destination footprint of moved mask.",
            "endpoint_error": "Distance from intended target_tip to achieved tip: diff-region (output vs original) pixel farthest along target axis from anchor within ROI = bbox(arm|footprint) dilated 80px; shortened cases restricted to destination footprint (else vacated original tip dominates). endpoint_error_warp_stage_px measured on the warp-stage output before any fill.",
            "outside_expanded_diff": "Pixels where final engine output != original source outside union[warp affected_blob, hole mask, fill affected_blob/vacated-fill mask]. Must be 0.",
            "hole_mae_vs_plate_interpretation": "Clean plate contains no character; inside the warp hole the plate shows background. hole_MAE_vs_plate therefore measures deviation of the (should-be-arm-extended) hole pixels from background plate, not arm texture correctness. Reported exactly as specified.",
            "vacated_mae_vs_plate": "Output vs clean plate inside vacated mask (should match background).",
            "verdict_thresholds": "unsupported: exception, outside!=0, missing endpoint, or endpoint error >40px. limited: degraded flag (holes), endpoint error 15-40px, or warp-only shorten/move leaving vacated region unfilled. supported: completed, outside=0, endpoint error <=15px, not degraded.",
            "summary_scope": "Summary counts S1-S9 plus PHOTO (skipped under extend); S10 determinism rerun excluded from op counts.",
            "photo_case": "Viewed directly: man with both arms crossed over torso. No GT mask in light env (grounding-sam needs generative extra); predictions not used as GT -> skipped_no_gt_mask.",
        },
    }
    doc = {"header": header, "cases": rows, "summary": summary}
    OUT_JSON.write_text(json.dumps(doc, indent=2) + "\n")
    # validate parse
    json.loads(OUT_JSON.read_text())
    print(f"Wrote {OUT_JSON} ({len(rows)} cases) summary={summary}")
    print(f"S10 sha match: {s10.get('sha256_match_s1')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

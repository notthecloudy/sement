#!/usr/bin/env python3
"""Repeatable benchmark harness for sement.

Runs manifest cases (or a generated synthetic demo) through the real
Engine API in isolated temp projects and records measured pixel metrics.
No quality scores are invented: outside/inside diffs come from actual
pixel comparison, per-op extras come from engine metrics.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sement.composite import outside_diff as _composite_outside_diff
from sement.engine import Engine, decode_image, decode_mask
from sement.ops.warp import destination_footprint

try:
    from PIL import __version__ as _PIL_VERSION
except Exception:  # pragma: no cover
    _PIL_VERSION = "unknown"

OP_MAP = {
    "recolour": "recolour", "recolor": "recolour", "colour": "recolour",
    "color": "recolour", "warp": "warp", "stretch": "warp",
    "fill": "fill", "inpaint": "fill",
}

SYNTHETIC_NOTE = (
    "Synthetic fixture: tests mechanics/pixel preservation, "
    "not semantic model quality."
)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _resolve_path(base_dir, value) -> Path:
    p = Path(str(value))
    if p.is_absolute():
        return p
    if base_dir is not None:
        return Path(base_dir) / p
    return p


def _git_commit() -> str:
    here = Path(__file__).resolve()
    for cwd in (here.parent.parent, Path.cwd()):
        try:
            r = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(cwd),
                capture_output=True, text=True, timeout=5, check=False,
            )
        except Exception:
            continue
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return "unknown"


def _gpu_name():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except Exception:
        return None
    if r.returncode != 0:
        return None
    name = (r.stdout or "").strip().splitlines()
    return name[0].strip() if name and name[0].strip() else None


def _package_versions() -> dict:
    versions = {}
    for key, mod in (("numpy", np), ("opencv", cv2)):
        versions[key] = str(getattr(mod, "__version__", "unknown"))
    return {
        "numpy": versions["numpy"],
        "Pillow": str(_PIL_VERSION),
        "opencv": versions["opencv"],
    }


def build_run_header() -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace(
            "+00:00", "Z"
        ),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpu": _gpu_name(),
        "package_versions": _package_versions(),
    }


def _load_manifest_with_dir(path):
    p = Path(path)
    data = json.loads(p.read_text())
    if isinstance(data, dict):
        cases = data.get("cases") or data.get("manifest") or []
    else:
        cases = data
    if not isinstance(cases, list):
        raise ValueError("manifest must be a JSON list of cases")
    return cases, p.parent


def load_manifest(path) -> list:
    cases, _ = _load_manifest_with_dir(path)
    return cases


def _normalise_operation(raw) -> str:
    if raw is None or str(raw).strip() == "":
        raise ValueError("case missing operation (recolour|warp|fill)")
    op = OP_MAP.get(str(raw).strip().lower())
    if op is None:
        raise ValueError(f"unknown operation {raw!r} (want recolour|warp|fill)")
    return op


def _engine_kind(case: dict, params: dict) -> str:
    if params.get("pixel_art"):
        return "pixel_art"
    cat = str(case.get("category") or "").lower()
    if "pixel_art" in cat or "pixel-art" in cat:
        return "pixel_art"
    if "anime" in cat:
        return "anime"
    if "render" in cat:
        return "render"
    return "photo"


def _error_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if code:
        return str(code)
    if isinstance(exc, FileNotFoundError):
        return "E_FILE_NOT_FOUND"
    if isinstance(exc, KeyError):
        return "E_MISSING_FIELD"
    return f"E_{type(exc).__name__.upper()}"


def _case_provenance(case) -> dict:
    if not isinstance(case, dict):
        case = {}
    return {
        "id": case.get("id") or "unknown",
        "category": case.get("category"),
        "label": case.get("label"),
        "operation": case.get("operation") or case.get("op") or case.get("type"),
        "licence": case.get("licence") or case.get("license"),
        "source_url": case.get("source_url"),
        "author": case.get("author"),
        "notes": case.get("notes"),
        "image": case.get("image") or case.get("image_path"),
        "mask": case.get("mask") or case.get("mask_path"),
    }


# --------------------------------------------------------------------------
# pixel metrics (actual comparison)
# --------------------------------------------------------------------------

def _region_stats(diff, per_pixel_changed, region_mask) -> dict:
    region_mask = np.asarray(region_mask, dtype=bool)
    total = int(region_mask.sum())
    changed = int((per_pixel_changed & region_mask).sum()) if total else 0
    if total:
        vals = diff[region_mask]
        mean_abs = float(vals.mean()) if vals.size else 0.0
        max_abs = int(vals.max()) if vals.size else 0
    else:
        mean_abs, max_abs = 0.0, 0
    return {
        "total_pixels": total,
        "changed_pixels": changed,
        "changed_coverage": (changed / total) if total else 0.0,
        "mean_absdiff": mean_abs,
        "max_absdiff": max_abs,
    }


def _compute_pixel_metrics(input_arr, output_arr, manual_mask, affected_mask):
    if input_arr.shape != output_arr.shape:
        raise ValueError(
            f"input/output shape mismatch {input_arr.shape} vs {output_arr.shape}"
        )
    diff = np.abs(input_arr.astype(np.int32) - output_arr.astype(np.int32))
    if diff.ndim == 3:
        per_pixel_changed = np.any(diff > 0, axis=2)
    else:
        per_pixel_changed = diff > 0
    manual_mask = np.asarray(manual_mask, dtype=bool)
    affected_mask = np.asarray(affected_mask, dtype=bool)
    inside = _region_stats(diff, per_pixel_changed, manual_mask)
    affected_stats = _region_stats(diff, per_pixel_changed, affected_mask)
    outside_stats = _region_stats(diff, per_pixel_changed, ~affected_mask)
    return {
        "inside": inside,
        "affected": affected_stats,
        "outside": outside_stats,
    }


def _hole_fraction(manual_mask, params, kind, metrics):
    holes = metrics.get("holes") if isinstance(metrics, dict) else None
    if holes is None:
        return None, None
    try:
        wp = dict(params)
        wp.setdefault("kind", kind)
        footprint = destination_footprint(manual_mask, wp)
        denom = int(np.asarray(footprint).sum())
    except Exception:
        return None, None
    fraction = (float(holes) / denom) if denom else 0.0
    return fraction, denom


# --------------------------------------------------------------------------
# one engine execution in an isolated temp project
# --------------------------------------------------------------------------

def _execute_once(case, base_dir):
    t0 = time.perf_counter()
    if not isinstance(case, dict):
        raise ValueError("case must be a JSON object")
    operation = _normalise_operation(
        case.get("operation") or case.get("op") or case.get("type")
    )
    image_raw = case.get("image") or case.get("image_path") or case.get("source")
    mask_raw = case.get("mask") or case.get("mask_path")
    if not image_raw:
        raise ValueError("case missing image")
    if not mask_raw:
        raise ValueError("case missing mask")
    image_path = _resolve_path(base_dir, image_raw)
    mask_path = _resolve_path(base_dir, mask_raw)
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"mask not found: {mask_path}")

    params_raw = case.get("params") or {}
    if not isinstance(params_raw, dict):
        raise ValueError("case params must be a JSON object")
    params = copy.deepcopy(params_raw)
    label = str(case.get("label") or "target")
    kind = _engine_kind(case, params)
    rights_note = " ".join(
        str(case.get(k) or "")
        for k in ("licence", "license", "source_url", "author", "notes")
    ).strip()

    input_sha = sha256_file(image_path)
    mask_sha = sha256_file(mask_path)

    with tempfile.TemporaryDirectory(prefix="sement-bench-") as td:
        tmp = Path(td)
        engine = Engine.create(tmp / "project", image_path, kind=kind,
                               rights_note=rights_note)
        input_arr = engine.source_array().copy()
        masks_json = tmp / "masks.json"
        masks_json.write_text(json.dumps(
            [{"label": label, "mask": str(mask_path)}]
        ))
        regions = engine.import_masks(masks_json)
        if not regions:
            raise ValueError("no region imported from mask")
        region = regions[0]
        manual_mask = engine.region_mask(
            region, input_arr.shape[:2]).copy()
        request = {
            "op": operation,
            "region_id": region.id,
            "params": dict(params),
        }
        plan = engine.build_plan(request)
        result = engine.execute_plan(plan)
        # Harness commits measured cases as-is; degraded flags stay in metrics.
        engine.commit(result, confirm_degraded=True)
        output_bytes = engine.current_image_bytes()
        output_arr = engine.current_array()
        if result.affected_blob:
            affected_mask = decode_mask(
                engine.store.get_bytes(result.affected_blob),
                input_arr.shape[:2],
            ).copy()
        else:
            affected_mask = manual_mask.copy()
        metrics = _jsonable(result.metrics or {})
        result_params = _jsonable(result.params or {})
        degraded = bool(getattr(result, "degraded", False)
                        or metrics.get("degraded", False))
        provider = getattr(result, "actual_provider", None) or metrics.get("provider")

    return {
        "operation": operation,
        "kind": kind,
        "params": params,
        "input_array": input_arr,
        "output_array": output_arr,
        "manual_mask": manual_mask,
        "affected_mask": affected_mask,
        "metrics": metrics,
        "result_params": result_params,
        "degraded": degraded,
        "provider": provider,
        "providers_used": _jsonable(
            getattr(result, "providers_used", []) or ([provider] if provider else [])
        ),
        "input_sha256": input_sha,
        "mask_sha256": mask_sha,
        "output_sha256": sha256_bytes(output_bytes),
        "output_bytes": output_bytes,
        "wall_time_s": time.perf_counter() - t0,
    }


def _op_extras(operation, params, first):
    metrics = first["metrics"]
    extras: dict[str, Any] = {}
    if operation == "recolour":
        extras["target_lab_distance_before"] = metrics.get(
            "target_lab_distance_before")
        extras["target_lab_distance_after"] = metrics.get(
            "target_lab_distance_after")
        extras["target_hex"] = metrics.get("target_hex") or params.get(
            "target_hex") or params.get("target")
        extras["strength"] = metrics.get("strength", params.get("strength"))
        if "mean_lab_before" in metrics:
            extras["mean_lab_before"] = metrics["mean_lab_before"]
        if "mean_lab_after" in metrics:
            extras["mean_lab_after"] = metrics["mean_lab_after"]
        if "mean_abs_L_change_inside" in metrics:
            extras["mean_abs_L_change_inside"] = metrics[
                "mean_abs_L_change_inside"]
    elif operation == "warp":
        holes = metrics.get("holes")
        fraction, footprint_pixels = _hole_fraction(
            first["manual_mask"], params, first["kind"], metrics)
        extras["holes"] = holes
        extras["hole_pixels"] = holes
        extras["hole_fraction"] = fraction
        extras["hole_footprint_pixels"] = footprint_pixels
        extras["scale"] = metrics.get("scale")
        extras["degraded"] = first["degraded"]
        extras["hole_fill"] = metrics.get("hole_fill")
    elif operation == "fill":
        extras["degraded"] = first["degraded"]
        extras["provider"] = metrics.get("provider") or first["provider"]
        extras["actual_provider"] = first["provider"]
        extras["radius"] = metrics.get("radius", params.get("radius"))
    return extras


# --------------------------------------------------------------------------
# per-case runner
# --------------------------------------------------------------------------

def run_case(case, base_dir=None, repeat_check: bool = False) -> dict:
    t0 = time.perf_counter()
    prov = _case_provenance(case)
    try:
        first = _execute_once(case, base_dir)
        pixel = _compute_pixel_metrics(
            first["input_array"], first["output_array"],
            first["manual_mask"], first["affected_mask"],
        )
        inside, affected_stats, outside_stats = (
            pixel["inside"], pixel["affected"], pixel["outside"])

        repeat_info: dict[str, Any] = {
            "requested": bool(repeat_check),
            "deterministic_match": None,
            "match": None,
            "first_sha256": first["output_sha256"],
            "second_sha256": None,
            "output_sha256_match": None,
        }
        repeat_wall = None
        if repeat_check:
            rt0 = time.perf_counter()
            second = _execute_once(case, base_dir)
            repeat_wall = time.perf_counter() - rt0
            match = bool(second["output_sha256"] == first["output_sha256"])
            repeat_info.update({
                "deterministic_match": match,
                "match": match,
                "second_sha256": second["output_sha256"],
                "output_sha256_match": match,
                "wall_time_s": repeat_wall,
            })

        operation = first["operation"]
        params = first["params"]
        extras = _op_extras(operation, params, first)
        engine_outside = first["metrics"].get("outside_diff")
        # Cross-check our outside computation against the engine's own
        # composite check over the same affected mask.
        try:
            check = _composite_outside_diff(
                first["input_array"], first["output_array"],
                first["affected_mask"])
            check = _jsonable(check)
        except Exception:
            check = None

        height = int(first["input_array"].shape[0])
        width = int(first["input_array"].shape[1])
        record: dict[str, Any] = {
            **prov,
            "status": "ok",
            "passed": True,
            "outcome": "passed",
            "operation_normalised": operation,
            "normalised_operation": operation,
            "params": _jsonable(params),
            "engine_params": first["result_params"],
            "image_size": {"width": width, "height": height},
            "width": width,
            "height": height,
            "input_sha256": first["input_sha256"],
            "output_sha256": first["output_sha256"],
            "input_hash": first["input_sha256"],
            "output_hash": first["output_sha256"],
            "mask_sha256": first["mask_sha256"],
            "wall_time_s": float(first["wall_time_s"]),
            "duration_s": float(first["wall_time_s"]),
            "time_s": float(first["wall_time_s"]),
            "elapsed_s": time.perf_counter() - t0,
            "outside_diff_pixels": outside_stats["changed_pixels"],
            "outside_diff_max": outside_stats["max_absdiff"],
            "outside_diff_mean": outside_stats["mean_absdiff"],
            "outside_diff_max_absdiff": outside_stats["max_absdiff"],
            "outside_diff_mean_absdiff": outside_stats["mean_absdiff"],
            "outside_pixels_total": outside_stats["total_pixels"],
            "outside_diff": {
                "pixels": outside_stats["changed_pixels"],
                "differing_pixels": outside_stats["changed_pixels"],
                "max_absdiff": outside_stats["max_absdiff"],
                "mean_absdiff": outside_stats["mean_absdiff"],
                "max": outside_stats["max_absdiff"],
                "mean": outside_stats["mean_absdiff"],
                "outside_pixels": outside_stats["total_pixels"],
            },
            "engine_outside_diff": engine_outside,
            "composite_outside_check": check,
            "inside_changed_pixels": inside["changed_pixels"],
            "inside_total_pixels": inside["total_pixels"],
            "inside_pixels": inside["total_pixels"],
            "inside_changed_coverage": inside["changed_coverage"],
            "inside_coverage": inside["changed_coverage"],
            "changed_coverage": inside["changed_coverage"],
            "inside_mean_absdiff": inside["mean_absdiff"],
            "inside_mean_abs_diff": inside["mean_absdiff"],
            "inside_max_absdiff": inside["max_absdiff"],
            "affected_changed_pixels": affected_stats["changed_pixels"],
            "affected_total_pixels": affected_stats["total_pixels"],
            "affected_changed_coverage": affected_stats["changed_coverage"],
            "affected_mean_absdiff": affected_stats["mean_absdiff"],
            "mask_pixels": inside["total_pixels"],
            "affected_pixels": affected_stats["total_pixels"],
            "degraded": first["degraded"],
            "provider": first["provider"],
            "actual_provider": first["provider"],
            "providers_used": first["providers_used"],
            "engine_metrics": first["metrics"],
            "metrics": first["metrics"],
            "op_metrics": extras,
            "extras": extras,
            "repeat_check": repeat_info,
            "repeat_deterministic_match": repeat_info["deterministic_match"],
            "repeat_output_sha256": repeat_info["second_sha256"],
            "repeat_wall_time_s": repeat_wall,
            "provenance": {
                "licence": prov["licence"],
                "source_url": prov["source_url"],
                "author": prov["author"],
                "notes": prov["notes"],
                "image": prov["image"],
                "mask": prov["mask"],
                "category": prov["category"],
                "label": prov["label"],
            },
        }
        record.update(extras)
        return record
    except Exception as exc:
        return {
            **prov,
            "status": "error",
            "passed": False,
            "outcome": "failed",
            "operation_normalised": (
                OP_MAP.get(str(prov.get("operation") or "").strip().lower())
            ),
            "params": _jsonable(case.get("params") or {}) if isinstance(case, dict) else {},
            "error_code": _error_code(exc),
            "error_message": str(exc),
            "error": str(exc),
            "error_type": type(exc).__name__,
            "wall_time_s": time.perf_counter() - t0,
            "provenance": {
                "licence": prov["licence"],
                "source_url": prov["source_url"],
                "author": prov["author"],
                "notes": prov["notes"],
                "image": prov["image"],
                "mask": prov["mask"],
                "category": prov["category"],
                "label": prov["label"],
            },
        }


def run_cases(cases, base_dir=None, repeat_check: bool = False) -> list:
    return [run_case(c, base_dir=base_dir, repeat_check=repeat_check)
            for c in cases]


def summarize(records) -> dict:
    passed = sum(1 for r in records if r.get("status") == "ok")
    failed = len(records) - passed
    ok_records = [r for r in records if r.get("status") == "ok"]
    return {
        "total": len(records),
        "passed": passed,
        "failed": failed,
        "outside_diff_all_zero": all(
            int(r.get("outside_diff_pixels") or 0) == 0 for r in ok_records
        ),
    }


def make_report(records) -> dict:
    return {
        "run_header": build_run_header(),
        "cases": records,
        "summary": summarize(records),
    }


def run_benchmark(manifest_path=None, *, cases=None, manifest_dir=None,
                  repeat_check: bool = False, **kw) -> dict:
    if manifest_path is None:
        manifest_path = kw.pop("manifest", None) or kw.pop("path", None)
    if kw:
        raise TypeError(f"unexpected arguments: {sorted(kw)}")
    if cases is None:
        if manifest_path is None:
            raise ValueError("run_benchmark needs manifest_path or cases")
        cases, manifest_dir = _load_manifest_with_dir(manifest_path)
    records = run_cases(cases, base_dir=manifest_dir,
                        repeat_check=repeat_check)
    return make_report(records)


# --------------------------------------------------------------------------
# synthetic demo fixtures
# --------------------------------------------------------------------------

def _write_png(path: Path, arr) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), np.asarray(arr))
    if not ok:
        raise RuntimeError(f"failed to write {path}")


def _poly_mask(shape, points) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(m, [np.asarray(points, dtype=np.int32)], 255)
    return m


def _rect_mask(shape, x0, y0, x1, y1) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    cv2.rectangle(m, (x0, y0), (x1, y1), 255, -1)
    return m


def _add_mask_noise(img, mask_bool, rng, sigma=3.0):
    if not mask_bool.any():
        return img
    noise = rng.normal(0, sigma, size=img.shape)
    out = img.astype(np.float32)
    out[mask_bool] += noise[mask_bool]
    return np.clip(out, 0, 255).astype(np.uint8)


def _synthetic_photo_like():
    h, w = 96, 128
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (ys / max(h - 1, 1))[..., None]
    top = np.array([205.0, 195.0, 175.0])
    bottom = np.array([135.0, 155.0, 170.0])
    img = top * (1.0 - grad) + bottom * grad
    img[..., 0] += 5.0 * np.sin(xs / 9.0)
    img[..., 1] += 4.0 * np.cos(ys / 11.0)
    rng = np.random.default_rng(0)
    img = np.clip(img + rng.normal(0, 2.5, size=img.shape), 0, 255).astype(np.uint8)
    # distant blocks
    cv2.rectangle(img, (4, 18), (24, 62), (185, 180, 165), -1)
    cv2.rectangle(img, (104, 24), (124, 62), (175, 175, 160), -1)
    skin = (105, 155, 205)
    cv2.ellipse(img, (64, 34), (17, 21), 0, 0, 360, skin, -1)  # head
    cv2.ellipse(img, (64, 21), (19, 11), 0, 180, 360, (50, 45, 95), -1)  # hair
    cv2.rectangle(img, (46, 52), (82, 58), (95, 145, 195), -1)  # neck
    shirt_pts = [(40, 58), (88, 58), (96, 95), (32, 95)]
    cv2.fillPoly(img, [np.array(shirt_pts, dtype=np.int32)], (205, 95, 45))
    shirt_mask = _poly_mask((h, w), shirt_pts)
    img = _add_mask_noise(img, shirt_mask > 0, rng, 4.0)
    cv2.circle(img, (58, 35), 2, (40, 40, 40), -1)
    cv2.circle(img, (70, 35), 2, (40, 40, 40), -1)
    cv2.line(img, (60, 44), (68, 44), (40, 40, 40), 1)
    cv2.rectangle(img, (84, 66), (97, 75), (205, 95, 45), -1)  # sleeve
    cv2.circle(img, (86, 70), 4, (205, 95, 45), -1)
    cv2.rectangle(img, (97, 67), (114, 74), skin, -1)  # forearm
    cv2.circle(img, (114, 70), 4, skin, -1)
    arm_mask = _rect_mask((h, w), 84, 66, 114, 75)
    return {
        "name": "photo_like", "category": "synthetic_photo_like",
        "image": img, "masks": {"shirt": shirt_mask, "arm": arm_mask},
        "primary_mask": "shirt", "primary_label": "shirt",
        "notes": "Gradient background, portrait-like ellipses/rectangles, seeded texture.",
        "recolour_params": {"target_hex": "#8B0000", "strength": 1.0, "feather_px": 2.0},
        "warp_params": {"anchor": {"x": 84, "y": 70}, "tip": {"x": 114, "y": 70},
                        "target_tip": {"x": 123, "y": 70}, "feather_px": 2.0,
                        "hole_fill": "classical"},
        "fill_params": {"radius": 5, "feather_px": 2.0},
    }


def _synthetic_anime_like():
    h, w = 96, 128
    img = np.full((h, w, 3), (210, 225, 235), dtype=np.uint8)  # flat BGR bg
    cv2.circle(img, (112, 16), 10, (150, 200, 240), -1)
    cv2.rectangle(img, (4, 70), (124, 95), (170, 200, 180), -1)
    skin = (170, 190, 235)
    hair = (180, 60, 120)
    cv2.rectangle(img, (42, 10), (50, 50), hair, -1)
    cv2.rectangle(img, (78, 10), (86, 50), hair, -1)
    cv2.ellipse(img, (64, 34), (16, 19), 0, 0, 360, skin, -1)  # face
    cv2.ellipse(img, (64, 20), (23, 12), 0, 180, 360, hair, -1)  # hair top
    cv2.ellipse(img, (58, 36), (3, 5), 0, 0, 360, (240, 240, 240), -1)
    cv2.ellipse(img, (70, 36), (3, 5), 0, 0, 360, (240, 240, 240), -1)
    cv2.ellipse(img, (58, 37), (2, 3), 0, 0, 360, (30, 30, 90), -1)
    cv2.ellipse(img, (70, 37), (2, 3), 0, 0, 360, (30, 30, 90), -1)
    cv2.line(img, (61, 45), (67, 45), (60, 60, 140), 1)
    shirt_pts = [(42, 56), (86, 56), (94, 95), (34, 95)]
    cv2.fillPoly(img, [np.array(shirt_pts, dtype=np.int32)], (60, 70, 220))
    shirt_mask = _poly_mask((h, w), shirt_pts)
    cv2.rectangle(img, (82, 66), (94, 74), (60, 70, 220), -1)
    cv2.circle(img, (84, 70), 4, (60, 70, 220), -1)
    cv2.rectangle(img, (94, 67), (112, 73), skin, -1)
    cv2.circle(img, (112, 70), 3, skin, -1)
    arm_mask = _rect_mask((h, w), 82, 66, 112, 74)
    return {
        "name": "anime_like", "category": "synthetic_anime_like",
        "image": img, "masks": {"shirt": shirt_mask, "arm": arm_mask},
        "primary_mask": "shirt", "primary_label": "shirt",
        "notes": "Flat colours, large hair/face shapes, no photographic texture.",
        "recolour_params": {"target_hex": "#1E90FF", "strength": 1.0, "feather_px": 2.0},
        "warp_params": {"anchor": {"x": 82, "y": 70}, "tip": {"x": 112, "y": 70},
                        "target_tip": {"x": 121, "y": 70}, "feather_px": 2.0,
                        "hole_fill": "classical"},
        "fill_params": {"radius": 5, "feather_px": 2.0},
    }


def _synthetic_render_like():
    h, w = 96, 128
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (ys / max(h - 1, 1))[..., None]
    top = np.array([70.0, 70.0, 85.0])
    bottom = np.array([175.0, 170.0, 155.0])
    img = (top * (1.0 - grad) + bottom * grad).astype(np.uint8)
    cv2.rectangle(img, (0, 68), (127, 95), (150, 150, 140), -1)  # ground
    # shaded sphere at (38,38) r16
    cx, cy, r = 38, 38, 16
    base = np.array([50.0, 120.0, 200.0])
    for y in range(cy - r, cy + r + 1):
        for x in range(cx - r, cx + r + 1):
            dx, dy = (x - cx) / r, (y - cy) / r
            d2 = dx * dx + dy * dy
            if d2 > 1.0:
                continue
            light = max(0.0, -dx * 0.5 - dy * 0.7)
            shade = 0.45 + 0.65 * light + 0.15 * (1.0 - d2)
            img[y, x] = np.clip(base * shade, 0, 255).astype(np.uint8)
    # shaded cube: three flat faces
    cv2.fillPoly(img, [np.array([(80, 20), (100, 20), (100, 40), (80, 40)])],
                (90, 140, 90))
    cv2.fillPoly(img, [np.array([(80, 20), (88, 12), (108, 12), (100, 20)])],
                (140, 180, 140))
    cv2.fillPoly(img, [np.array([(100, 20), (108, 12), (108, 32), (100, 40)])],
                (60, 95, 60))
    # shaded horizontal cylinder (limb) x84-114, y64-74
    cv2.rectangle(img, (84, 64), (114, 74), (120, 120, 120), -1)
    cv2.circle(img, (84, 69), 5, (120, 120, 120), -1)
    cv2.circle(img, (114, 69), 5, (120, 120, 120), -1)
    for y in range(64, 75):
        factor = 1.15 - 0.06 * (y - 64)
        for x in range(84, 115):
            longitudinal = 0.65 + 0.6 * (x - 84) / 30.0
            img[y, x] = np.clip(120.0 * longitudinal * factor, 0, 255).astype(np.uint8)
    sphere_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(sphere_mask, (cx, cy), r, 255, -1)
    arm_mask = _rect_mask((h, w), 84, 64, 114, 74)
    return {
        "name": "render_like", "category": "synthetic_render_like",
        "image": img, "masks": {"sphere": sphere_mask, "arm": arm_mask},
        "primary_mask": "sphere", "primary_label": "ball",
        "notes": "Mathematically shaded sphere/cube/cylinder on a gradient ground.",
        "recolour_params": {"target_hex": "#228B22", "strength": 1.0, "feather_px": 2.0},
        "warp_params": {"anchor": {"x": 84, "y": 69}, "tip": {"x": 114, "y": 69},
                        "target_tip": {"x": 123, "y": 69}, "feather_px": 2.0,
                        "hole_fill": "classical"},
        "fill_params": {"radius": 5, "feather_px": 2.0},
    }


def _synthetic_pixel_art():
    h, w = 36, 48
    img = np.full((h, w, 3), (190, 200, 210), dtype=np.uint8)  # BGR bg
    img[0:5, :] = (220, 220, 225)
    img[30:36, :] = (140, 160, 150)
    skin = (110, 160, 210)
    hair = (40, 40, 80)
    shirt = (200, 90, 40)
    pants = (80, 80, 80)
    img[5:9, 19:29] = hair
    img[9:15, 20:28] = skin
    img[11, 22] = (20, 20, 20)
    img[11, 25] = (20, 20, 20)
    img[13, 24] = (20, 20, 20)
    img[15:16, 23:25] = skin
    img[16:26, 18:30] = shirt
    img[17:20, 15:18] = shirt
    img[17:20, 30:33] = shirt
    img[17:20, 33:38] = skin
    img[26:33, 20:24] = pants
    img[26:33, 25:29] = pants
    img[33:35, 19:24] = hair
    img[33:35, 25:30] = hair
    torso_mask = np.zeros((h, w), dtype=np.uint8)
    torso_mask[16:26, 18:30] = 255
    arm_mask = np.zeros((h, w), dtype=np.uint8)
    arm_mask[17:20, 30:38] = 255
    return {
        "name": "pixel_art", "category": "pixel_art_synthetic",
        "image": img, "masks": {"shirt": torso_mask, "arm": arm_mask},
        "primary_mask": "shirt", "primary_label": "shirt",
        "notes": "True pixel art: 48x36 blocky pixel grid, saved at native resolution.",
        "recolour_params": {"target_hex": "#FFD700", "strength": 1.0, "feather_px": 0},
        "warp_params": {"anchor": {"x": 30, "y": 18}, "tip": {"x": 37, "y": 18},
                        "target_tip": {"x": 40, "y": 18}, "feather_px": 0,
                        "hole_fill": "classical", "pixel_art": True},
        "fill_params": {"radius": 3, "feather_px": 0},
    }


def generate_synthetic_demo(out_dir) -> Path:
    out = Path(out_dir)
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    fixtures = [
        _synthetic_photo_like(),
        _synthetic_anime_like(),
        _synthetic_render_like(),
        _synthetic_pixel_art(),
    ]
    entries = []
    for fx in fixtures:
        base = fx["name"]
        _write_png(assets / f"{base}.png", fx["image"])
        mask_paths = {}
        for mask_name, mask in fx["masks"].items():
            rel = f"assets/{base}_{mask_name}_mask.png"
            _write_png(out / rel, mask)
            mask_paths[mask_name] = rel
        common = {
            "category": fx["category"],
            "image": f"assets/{base}.png",
            "licence": "CC0-1.0",
            "source_url": "",
            "author": "sement benchmark synthetic generator",
            "notes": f"{SYNTHETIC_NOTE} {fx['notes']}",
        }
        entries.append({
            **common,
            "id": f"{fx['category']}_{base}_recolour",
            "label": fx["primary_label"],
            "mask": mask_paths[fx["primary_mask"]],
            "operation": "recolour",
            "params": copy.deepcopy(fx["recolour_params"]),
        })
        entries.append({
            **common,
            "id": f"{fx['category']}_{base}_warp",
            "label": "arm",
            "mask": mask_paths["arm"],
            "operation": "warp",
            "params": copy.deepcopy(fx["warp_params"]),
        })
        entries.append({
            **common,
            "id": f"{fx['category']}_{base}_fill",
            "label": fx["primary_label"],
            "mask": mask_paths[fx["primary_mask"]],
            "operation": "fill",
            "params": copy.deepcopy(fx["fill_params"]),
        })
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(entries, indent=2) + "\n")
    return manifest_path


generate_synthetic_fixtures = generate_synthetic_demo
write_synthetic_demo = generate_synthetic_demo


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _write_report(report, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(_jsonable(report), indent=2) + "\n")
    return dest


def _dest_for(out_arg, synthetic_out_dir=None) -> Path | None:
    if synthetic_out_dir is not None:
        if out_arg and Path(str(out_arg)).suffix == ".json":
            return Path(str(out_arg))
        return Path(synthetic_out_dir) / "results.json"
    if not out_arg:
        return None
    p = Path(str(out_arg))
    if p.suffix == ".json":
        return p
    return p / "results.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="sement repeatable benchmark harness")
    ap.add_argument("--manifest", default=None, help="JSON list of benchmark cases")
    ap.add_argument("--synthetic-demo", action="store_true",
                    help="generate synthetic fixtures under <out>/assets and run them")
    ap.add_argument("--out", "--output", "--output-json", dest="out", default=None,
                    help="synthetic demo dir, or manifest-mode output .json file/dir")
    ap.add_argument("--repeat-check", action="store_true",
                    help="run each case twice; record output SHA-256 match")
    args = ap.parse_args(argv)

    reports = []
    synthetic_out_dir = None
    dest = None

    if args.synthetic_demo:
        if not args.out:
            ap.error("--out is required with --synthetic-demo")
        out_path = Path(str(args.out))
        if out_path.suffix == ".json":
            synthetic_out_dir = out_path.parent
            dest = out_path
        else:
            synthetic_out_dir = out_path
            dest = out_path / "results.json"
        manifest_path = generate_synthetic_demo(synthetic_out_dir)
        reports.append(run_benchmark(manifest_path,
                                     repeat_check=args.repeat_check))

    if args.manifest:
        reports.append(run_benchmark(args.manifest,
                                     repeat_check=args.repeat_check))
        if dest is None:
            dest = _dest_for(args.out)

    if not reports:
        ap.error("need --manifest PATH and/or --synthetic-demo --out DIR")

    if len(reports) == 1:
        report = reports[0]
    else:
        cases = [c for r in reports for c in r["cases"]]
        report = {
            "run_header": build_run_header(),
            "cases": cases,
            "summary": summarize(cases),
        }

    if dest is not None:
        _write_report(report, dest)
        print(f"wrote {dest} total={report['summary']['total']} "
              f"passed={report['summary']['passed']} "
              f"failed={report['summary']['failed']} "
              f"outside_diff_all_zero={report['summary']['outside_diff_all_zero']}")
    else:
        print(json.dumps(_jsonable(report), indent=2))
    return 1 if report["summary"]["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

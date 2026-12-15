from __future__ import annotations

import cv2
import numpy as np


def to_bool_mask(mask, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Normalise any mask representation to a bool array (optionally resized)."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == bool:
        out = arr
    elif np.issubdtype(arr.dtype, np.floating):
        out = arr > 0.5 if arr.size and float(arr.max()) <= 1.5 else arr > 127
    else:
        out = arr > 0 if set(np.unique(arr).tolist()) <= {0, 1} else arr > 127
        # 0/1 masks: >0 is right; 0/255 masks: >127 is right (handled above)
        if out.dtype != bool:
            out = out.astype(bool)
    if shape is not None and out.shape != shape:
        out = cv2.resize(
            out.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
        ) > 0
    return out.astype(bool, copy=False)


def feather_mask(mask, feather_px: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (affected, alpha). Alpha is 1 deep inside, ramps across the edge."""
    m = to_bool_mask(mask)
    if feather_px is None or float(feather_px) <= 0:
        alpha = m.astype(np.float32)
        return m.copy(), alpha
    sigma = max(0.5, float(feather_px) / 2.0)
    alpha = cv2.GaussianBlur(
        m.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma
    )
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    affected = alpha > 1e-3
    return affected, alpha


def composite(base, candidate, affected, alpha) -> np.ndarray:
    """Blend candidate into base; byte-identical to base outside `affected`."""
    base = np.asarray(base)
    candidate = np.asarray(candidate)
    if base.shape != candidate.shape:
        raise ValueError(f"shape mismatch base={base.shape} candidate={candidate.shape}")
    affected = to_bool_mask(affected, base.shape[:2])
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.shape != base.shape[:2]:
        alpha = cv2.resize(alpha, (base.shape[1], base.shape[0]))
    out = base.copy()
    if not affected.any():
        return out
    a = alpha[..., None] if base.ndim == 3 else alpha
    blended = candidate.astype(np.float32) * a + base.astype(np.float32) * (1.0 - a)
    if np.issubdtype(base.dtype, np.integer):
        info = np.iinfo(base.dtype)
        blended = np.clip(np.rint(blended), info.min, info.max).astype(base.dtype)
    else:
        blended = blended.astype(base.dtype)
    out[affected] = blended[affected]
    return out


def outside_diff(a, b, affected) -> dict:
    a = np.asarray(a)
    b = np.asarray(b)
    affected = to_bool_mask(affected, a.shape[:2])
    outside = ~affected
    pixels = int(outside.sum())
    if pixels == 0:
        return {"pixels": 0, "max_absdiff": 0, "mean_absdiff": 0.0}
    diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
    if a.ndim == 3:
        vals = diff[outside]
    else:
        vals = diff[outside]
    if vals.size == 0:
        return {"pixels": pixels, "max_absdiff": 0, "mean_absdiff": 0.0}
    return {
        "pixels": pixels,
        "max_absdiff": int(vals.max()),
        "mean_absdiff": float(vals.mean()),
    }

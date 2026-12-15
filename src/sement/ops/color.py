from __future__ import annotations

import cv2
import numpy as np

from ..composite import to_bool_mask
from ..schema import InvalidRegionError


def _param(params, *names, default=None):
    if params is None:
        return default
    if isinstance(params, dict):
        for n in names:
            if n in params and params[n] is not None:
                return params[n]
        return default
    for n in names:
        if hasattr(params, n):
            v = getattr(params, n)
            if v is not None:
                return v
    return default


def hex_to_lab(target_hex: str) -> np.ndarray:
    s = str(target_hex).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise InvalidRegionError(f"invalid hex colour: {target_hex!r}")
    try:
        r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError as e:
        raise InvalidRegionError(f"invalid hex colour: {target_hex!r}") from e
    px = np.uint8([[[b, g, r]]])  # BGR
    lab = cv2.cvtColor(px, cv2.COLOR_BGR2Lab)[0, 0].astype(np.float64)
    return lab


def _hex_to_lab_float(target_hex: str) -> np.ndarray:
    s = str(target_hex).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    r, g, b = (int(s[i:i + 2], 16) for i in (0, 2, 4))
    px = np.array([[[b, g, r]]], dtype=np.float32) / 255.0
    return cv2.cvtColor(px, cv2.COLOR_BGR2Lab)[0, 0].astype(np.float64)


def recolour(image, mask, params=None, **kwargs):
    """Delta-shift in Lab: keep L, shift a/b toward target by strength.

    Returns (out, None, metrics).
    """
    merged: dict = {}
    if isinstance(params, dict):
        merged.update(params)
    elif params is not None:
        for k in ("target_hex", "target", "color", "colour", "hex", "strength"):
            if hasattr(params, k):
                merged[k] = getattr(params, k)
    merged.update(kwargs)
    target_hex = _param(merged, "target_hex", "target", "color", "colour", "hex")
    if target_hex is None:
        raise InvalidRegionError("recolour requires target_hex param")
    strength = float(_param(merged, "strength", default=1.0))

    image = np.asarray(image)
    m = to_bool_mask(mask, image.shape[:2])
    if not m.any():
        raise InvalidRegionError("empty mask for recolour")

    # Float Lab (L:0-100) roundtrips far more accurately than 8-bit Lab.
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).astype(np.float64)
    region = lab[m]
    mean_before_f = region.mean(axis=0)
    target_lab_f = _hex_to_lab_float(str(target_hex))

    shifted = lab.copy()
    # L unchanged; a,b moved toward target relative to region mean.
    shifted[m, 1] += strength * (target_lab_f[1] - mean_before_f[1])
    shifted[m, 2] += strength * (target_lab_f[2] - mean_before_f[2])
    out = np.clip(
        np.rint(cv2.cvtColor(shifted.astype(np.float32), cv2.COLOR_Lab2BGR) * 255.0),
        0, 255,
    ).astype(np.uint8)
    # Guarantee outside-mask pixels are exactly the input (Lab roundtrip can drift).
    out[~m] = image[~m]

    def _to_u8_scale(lab_f):
        return np.array([lab_f[0] * 255.0 / 100.0, lab_f[1] + 128.0, lab_f[2] + 128.0])

    mean_before = _to_u8_scale(mean_before_f)
    target_lab = _to_u8_scale(target_lab_f)
    mean_after_f = (
        cv2.cvtColor(out.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[m]
        .astype(np.float64)
        .mean(axis=0)
    )
    mean_after = _to_u8_scale(mean_after_f)
    d_before = float(np.linalg.norm(mean_before[1:] - target_lab[1:]))
    d_after = float(np.linalg.norm(mean_after[1:] - target_lab[1:]))
    mean_l_change = float(np.abs(mean_after[0] - mean_before[0]))
    metrics = {
        "degraded": False,
        "target_hex": str(target_hex),
        "strength": strength,
        "mean_lab_before": [float(v) for v in mean_before],
        "mean_lab_after": [float(v) for v in mean_after],
        "target_lab": [float(v) for v in target_lab],
        "target_lab_distance_before": d_before,
        "target_lab_distance_after": d_after,
        "mean_abs_L_change_inside": mean_l_change,
        "masked_pixels": int(m.sum()),
    }
    return out, None, metrics


# aliases
apply_color = recolour
color_shift = recolour
apply_colour = recolour
colour = recolour

from __future__ import annotations

import cv2
import numpy as np

from ..composite import to_bool_mask
from ..schema import InvalidScaleError


def _point(value, name: str) -> np.ndarray:
    if value is None:
        raise InvalidScaleError(f"warp requires param {name!r}")
    if isinstance(value, dict):
        return np.array([float(value["x"]), float(value["y"])], dtype=np.float64)
    seq = list(value)
    return np.array([float(seq[0]), float(seq[1])], dtype=np.float64)


def _params(params, kwargs) -> dict:
    merged: dict = {}
    if isinstance(params, dict):
        merged.update(params)
    elif params is not None:
        for k in ("anchor", "tip", "target_tip", "feather_px", "hole_fill", "kind", "pixel_art"):
            if hasattr(params, k):
                merged[k] = getattr(params, k)
    merged.update(kwargs)
    return merged


def warp_maps(shape, params, **kwargs):
    """Build dest->source maps for axial stretch. Returns (map_x, map_y, info)."""
    p = _params(params, kwargs)
    anchor = _point(p.get("anchor"), "anchor")
    tip = _point(p.get("tip"), "tip")
    target_tip = _point(p.get("target_tip"), "target_tip")

    src_vec = tip - anchor
    dst_vec = target_tip - anchor
    l0 = float(np.linalg.norm(src_vec))
    l1 = float(np.linalg.norm(dst_vec))
    if l0 == 0 or l1 == 0:
        raise InvalidScaleError("anchor/tip/target_tip must be distinct points")
    scale = l1 / l0
    if scale < 0.7 or scale > 1.6:
        raise InvalidScaleError(
            f"warp scale {scale:.3f} out of range [0.7, 1.6]"
        )
    u_src = src_vec / l0
    u_dst = dst_vec / l1
    perp_src = np.array([-u_src[1], u_src[0]])
    perp_dst = np.array([-u_dst[1], u_dst[0]])

    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    rel_x = xs - anchor[0]
    rel_y = ys - anchor[1]
    s_dst = rel_x * u_dst[0] + rel_y * u_dst[1]
    p_dst = rel_x * perp_dst[0] + rel_y * perp_dst[1]
    s_src = np.where(s_dst >= 0, s_dst / scale, s_dst)
    map_x = anchor[0] + s_src * u_src[0] + p_dst * perp_src[0]
    map_y = anchor[1] + s_src * u_src[1] + p_dst * perp_src[1]
    info = {
        "anchor": [float(v) for v in anchor],
        "tip": [float(v) for v in tip],
        "target_tip": [float(v) for v in target_tip],
        "scale": float(scale),
        "axis": [float(v) for v in u_src],
        "target_axis": [float(v) for v in u_dst],
    }
    return map_x.astype(np.float32), map_y.astype(np.float32), info


def destination_footprint(mask, params=None, **kwargs) -> np.ndarray:
    p = _params(params, kwargs)
    m = to_bool_mask(mask)
    pixel_art = bool(p.get("pixel_art", False)) or p.get("kind") == "pixel_art"
    map_x, map_y, _ = warp_maps(m.shape, p)
    interp = cv2.INTER_NEAREST if pixel_art else cv2.INTER_LINEAR
    warped = cv2.remap(
        m.astype(np.float32), map_x, map_y, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return warped > (0.5 if pixel_art else 0.01)


def warp_stretch(image, mask, params=None, **kwargs):
    """Axial stretch. Returns (out, uncertainty_mask_u8, metrics).

    Holes are destination-footprint pixels whose sampled source coordinate
    lies outside the source limb mask; they are Telea-filled from the
    pre-warp image and also returned as the uncertainty mask.
    """
    p = _params(params, kwargs)
    hole_fill = str(p.get("hole_fill", "classical"))
    if hole_fill not in ("classical", "telea"):
        raise InvalidScaleError(f"unsupported hole_fill={hole_fill!r} (want classical)")
    image = np.asarray(image)
    m = to_bool_mask(mask, image.shape[:2])
    pixel_art = bool(p.get("pixel_art", False)) or p.get("kind") == "pixel_art"
    interp = cv2.INTER_NEAREST if pixel_art else cv2.INTER_LINEAR

    map_x, map_y, info = warp_maps(image.shape[:2], p)
    warped = cv2.remap(
        image, map_x, map_y, interp,
        borderMode=cv2.BORDER_REPLICATE,
    )

    footprint = destination_footprint(m, p)
    h, w = m.shape
    sx = np.rint(map_x).astype(int)
    sy = np.rint(map_y).astype(int)
    in_bounds = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    sampled_inside = np.zeros(m.shape, dtype=bool)
    sampled_inside[in_bounds] = m[sy[in_bounds], sx[in_bounds]]
    holes = footprint & ~sampled_inside

    out = warped.copy()
    if holes.any():
        filled = cv2.inpaint(
            image, holes.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA
        )
        out[holes] = filled[holes]

    uncertainty = (holes.astype(np.uint8)) * 255
    metrics = {
        "degraded": bool(holes.any()),
        "scale": info["scale"],
        "axis": info["axis"],
        "anchor": info["anchor"],
        "tip": info["tip"],
        "target_tip": info["target_tip"],
        "tip_displacement": [
            float(info["target_tip"][0] - info["tip"][0]),
            float(info["target_tip"][1] - info["tip"][1]),
        ],
        "holes": int(holes.sum()),
        "hole_fill": hole_fill,
        "pixel_art": pixel_art,
    }
    return out, uncertainty, metrics


# aliases
warp = warp_stretch
apply_warp = warp_stretch
stretch = warp_stretch

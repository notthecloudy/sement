from __future__ import annotations

import math

import cv2
import numpy as np

from .composite import feather_mask as _composite_feather_mask


class MaskOpError(ValueError):
    """Coded mask-op refusal (mirrors schema.SementError.code pattern)."""

    code = "E_INVALID_REGION"

    def __init__(self, message: str = "", code: str | None = None):
        self.code = code or self.code
        super().__init__(message or self.code)


def _clean(mask) -> np.ndarray:
    """Return a new 2-D uint8 copy of *mask* (never aliases the input)."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise MaskOpError(f"mask must be 2-D (H x W), got shape {arr.shape}")
    if arr.dtype == bool:
        return arr.astype(np.uint8) * 255
    if arr.dtype == np.uint8:
        return arr.copy()
    a = arr.astype(np.float32)
    if a.size and float(a.min()) >= 0.0 and float(a.max()) <= 1.5:
        return np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)
    return np.clip(a, 0, 255).astype(np.uint8)


def _point(value) -> tuple[float, float]:
    if isinstance(value, dict) and "x" in value and "y" in value:
        try:
            return float(value["x"]), float(value["y"])
        except (TypeError, ValueError) as exc:
            raise MaskOpError(f"invalid point {value!r}") from exc
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError) as exc:
            raise MaskOpError(f"invalid point {value!r}") from exc
    raise MaskOpError(f"invalid point {value!r}; expected [x, y]")


def _points(points) -> list[tuple[float, float]]:
    if points is None:
        raise MaskOpError("points are required")
    pts = [_point(p) for p in list(points)]
    if not pts:
        raise MaskOpError("at least one point is required")
    return pts


def _int_value(value, name: str) -> int:
    if isinstance(value, bool):
        raise MaskOpError(f"{name} must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise MaskOpError(f"{name} must be an integer, got {value!r}") from exc


def _px_value(px, name: str = "px") -> int:
    value = _int_value(px, name)
    if isinstance(px, float) and not float(px).is_integer():
        raise MaskOpError(f"{name} must be a whole number of pixels, got {px!r}")
    if value <= 0:
        raise MaskOpError(f"{name} must be > 0, got {value}")
    return value


def brush(mask, points, radius, erase=False) -> np.ndarray:
    """Paint (255) or erase (0) filled disks along the polyline *points*.

    Points are ``[x, y]`` pairs (matching the engine's ``(y, x)`` mask
    indexing). Disks are stamped at <=1px intervals so segments have no gaps.
    """
    out = _clean(mask)
    pts = _points(points)
    r = _int_value(radius, "radius")
    if r < 0:
        raise MaskOpError(f"radius must be >= 0, got {r}")
    value = 0 if erase else 255
    stamps: list[tuple[float, float]] = []
    if len(pts) == 1:
        stamps = list(pts)
    else:
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            steps = max(1, math.ceil(max(abs(x1 - x0), abs(y1 - y0))))
            for i in range(steps + 1):
                t = i / steps
                stamps.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    for x, y in stamps:
        cv2.circle(out, (int(round(x)), int(round(y))), r, int(value), -1)
    return out


def _fill_points(mask, points, name: str) -> np.ndarray:
    pts = _points(points)
    if len(pts) < 3:
        raise MaskOpError(f"{name} requires at least 3 points, got {len(pts)}")
    out = _clean(mask)
    overlay = np.zeros_like(out)
    contour = np.array(
        [[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32
    ).reshape(-1, 1, 2)
    cv2.fillPoly(overlay, [contour], 255)
    out[overlay > 0] = 255
    return out


def polygon(mask, points) -> np.ndarray:
    """Fill *points* as a polygon onto a copy of *mask*."""
    return _fill_points(mask, points, "polygon")


def lasso(mask, points) -> np.ndarray:
    """Fill a freehand lasso outline (path is closed) onto a copy of *mask*."""
    return _fill_points(mask, points, "lasso")


def rectangle(mask, p1, p2) -> np.ndarray:
    """Fill the inclusive rectangle between corners *p1* and *p2*."""
    out = _clean(mask)
    x1, y1 = _point(p1)
    x2, y2 = _point(p2)
    xa, xb = int(round(min(x1, x2))), int(round(max(x1, x2)))
    ya, yb = int(round(min(y1, y2))), int(round(max(y1, y2)))
    h, w = out.shape
    xa_c, xb_c = max(0, xa), min(w - 1, xb)
    ya_c, yb_c = max(0, ya), min(h - 1, yb)
    if xb_c >= xa_c and yb_c >= ya_c:
        out[ya_c:yb_c + 1, xa_c:xb_c + 1] = 255
    return out


def ellipse(mask, center, axes) -> np.ndarray:
    """Fill an ellipse (``center=[x, y]``, ``axes=[rx, ry]``) onto a copy."""
    out = _clean(mask)
    cx, cy = _point(center)
    try:
        ax_raw, ay_raw = list(axes)
    except (TypeError, ValueError) as exc:
        raise MaskOpError(f"invalid axes {axes!r}; expected [rx, ry]") from exc
    axes_xy = (_int_value(ax_raw, "axes[0]"), _int_value(ay_raw, "axes[1]"))
    if axes_xy[0] < 0 or axes_xy[1] < 0:
        raise MaskOpError(f"axes must be >= 0, got {list(axes_xy)}")
    overlay = np.zeros_like(out)
    cv2.ellipse(
        overlay,
        (int(round(cx)), int(round(cy))),
        axes_xy,
        0,
        0,
        360,
        255,
        -1,
    )
    out[overlay > 0] = 255
    return out


def grow(mask, px) -> np.ndarray:
    """Dilate *mask* by *px* pixels (elliptical kernel ``2*px+1``)."""
    p = _px_value(px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p + 1, 2 * p + 1))
    return cv2.dilate(_clean(mask), kernel, iterations=1)


def contract(mask, px) -> np.ndarray:
    """Erode *mask* by *px* pixels (elliptical kernel ``2*px+1``)."""
    p = _px_value(px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p + 1, 2 * p + 1))
    return cv2.erode(_clean(mask), kernel, iterations=1)


def feather(mask, px) -> np.ndarray:
    """Soften mask edges over ~*px* pixels, returning a uint8 0..255 mask."""
    if isinstance(px, bool):
        raise MaskOpError("feather px must be a number >= 0")
    try:
        value = float(px)
    except (TypeError, ValueError) as exc:
        raise MaskOpError(f"feather px must be a number >= 0, got {px!r}") from exc
    if value < 0:
        raise MaskOpError(f"feather px must be >= 0, got {value}")
    clean = _clean(mask)
    if value == 0:
        return clean
    _, alpha = _composite_feather_mask(clean, value)
    return np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)


def invert(mask) -> np.ndarray:
    """Return ``255 - mask``."""
    return (255 - _clean(mask)).astype(np.uint8)


def clear(mask) -> np.ndarray:
    """Return an all-zero mask with the same shape as *mask*."""
    return np.zeros_like(_clean(mask))


def combine(a, b, op) -> np.ndarray:
    """Binary set algebra on two same-shape masks.

    *op* is ``"union"``, ``"intersect"`` or ``"subtract"`` (``a & ~b``).
    """
    left = _clean(a)
    right = _clean(b)
    if left.shape != right.shape:
        raise MaskOpError(
            f"shape mismatch for combine: {left.shape} vs {right.shape}")
    name = str(op).strip().lower()
    la = left > 0
    lb = right > 0
    if name in ("union", "or"):
        out = la | lb
    elif name in ("intersect", "intersection", "and"):
        out = la & lb
    elif name in ("subtract", "difference", "diff"):
        out = la & ~lb
    else:
        raise MaskOpError(
            f"unknown combine op {op!r}; expected union/intersect/subtract")
    return out.astype(np.uint8) * 255

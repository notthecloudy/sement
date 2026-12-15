from __future__ import annotations

import cv2
import numpy as np

from ..composite import to_bool_mask


def inpaint_classical(image, mask, params=None, **kwargs):
    """cv2 Telea inpainting. Returns (out, None, metrics) with degraded=True."""
    merged: dict = {}
    if isinstance(params, dict):
        merged.update(params)
    merged.update(kwargs)
    radius = int(merged.get("radius", merged.get("telea_radius", 5)))

    image = np.asarray(image)
    m = to_bool_mask(mask, image.shape[:2])
    metrics = {
        "degraded": True,
        "radius": radius,
        "masked_pixels": int(m.sum()),
        "provider": "classical-telea",
    }
    if not m.any():
        return image.copy(), None, metrics
    mask_u8 = (m.astype(np.uint8)) * 255
    if image.ndim == 2:
        src = image
    else:
        src = image
    out = cv2.inpaint(src, mask_u8, radius, cv2.INPAINT_TELEA)
    return out, None, metrics


apply_inpaint = inpaint_classical
inpaint = inpaint_classical

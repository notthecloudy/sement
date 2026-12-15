from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .composite import to_bool_mask
from .schema import Appearance


def compute_appearance(image, mask) -> dict:
    """Lab stats for masked region of a BGR image. Returns plain dict."""
    image = np.asarray(image)
    m = to_bool_mask(mask, image.shape[:2])
    if not m.any():
        raise ValueError("empty mask: no pixels for appearance stats")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
    px = lab[m].astype(np.float64)  # N x 3, OpenCV-scaled Lab (L:0-255)
    mean_lab = px.mean(axis=0).tolist()
    lum = px[:, 0]
    # Quantise into 32-wide bins per channel; report top-5 by weight.
    bins = (px // 32).astype(int)
    keys = [tuple(row) for row in bins]
    counts = Counter(keys)
    total = len(px)
    dominant = []
    for key, count in counts.most_common(5):
        sel = np.array([k == key for k in keys])
        dominant.append(
            {"lab": px[sel].mean(axis=0).tolist(), "weight": float(count / total)}
        )
    # deterministic order: weight desc, then lab lex
    dominant.sort(key=lambda d: (-d["weight"], d["lab"]))
    return {
        "mean_lab": [float(v) for v in mean_lab],
        "dominant_lab": dominant[:5],
        "lum_mean": float(lum.mean()),
        "lum_std": float(lum.std()),
    }


def appearance_for_region(image, mask) -> Appearance:
    return Appearance(**compute_appearance(image, mask))


# aliases
lab_stats = compute_appearance
region_appearance = compute_appearance

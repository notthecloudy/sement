import cv2
import numpy as np

from sement.ops.color import recolour
from conftest import rect_mask, shirt_image


def _mean_lab(img, mask_bool):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float64)
    return lab[mask_bool].mean(axis=0)


def test_recolour_blue_to_darkred():
    img = shirt_image()
    mask = rect_mask() > 0
    out, uncertainty, metrics = recolour(
        img, mask, {"target_hex": "#8B0000", "strength": 1.0}
    )
    assert uncertainty is None
    # outside exact
    assert np.array_equal(out[~mask], img[~mask])
    # inside: L preserved, colour moved toward target
    before = _mean_lab(img, mask)
    after = _mean_lab(out, mask)
    assert abs(after[0] - before[0]) <= 1.0
    target = np.array(metrics["target_lab"])
    dist_before = np.linalg.norm(before[1:] - target[1:])
    dist_after = np.linalg.norm(after[1:] - target[1:])
    assert dist_after < dist_before
    assert metrics["mean_abs_L_change_inside"] <= 1.0


def test_recolour_zero_strength_is_identity_inside():
    img = shirt_image()
    mask = rect_mask() > 0
    out, _, _ = recolour(img, mask, {"target_hex": "#8B0000", "strength": 0.0})
    # Lab roundtrip may drift by rounding, but must stay within 1 per channel
    assert np.abs(out[mask].astype(int) - img[mask].astype(int)).max() <= 1

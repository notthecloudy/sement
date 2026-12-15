import cv2
import numpy as np
import pytest

from sement.engine import decode_image, decode_mask
from sement.ops.warp import warp_stretch
from sement.schema import InvalidScaleError

PARAMS = {
    "anchor": {"x": 10, "y": 32},
    "tip": {"x": 40, "y": 32},
    "target_tip": {"x": 49, "y": 32},  # (49-10)/(40-10) = 1.3x
    "feather_px": 0,
    "hole_fill": "classical",
}


def _limb_image():
    img = np.full((64, 128, 3), (200, 200, 200), dtype=np.uint8)
    img[28:36, 10:41] = (40, 180, 40)
    mask = np.zeros((64, 128), dtype=np.uint8)
    mask[28:36, 10:41] = 255
    return img, mask


def test_warp_stretch_1p3():
    img, mask = _limb_image()
    out, uncertainty, metrics = warp_stretch(img, mask, PARAMS)
    assert metrics["scale"] == pytest.approx(1.3, abs=1e-6)
    assert uncertainty is not None and uncertainty.shape == mask.shape
    assert metrics["holes"] == int((uncertainty > 0).sum())
    assert metrics["holes"] > 0  # boundary holes flagged as uncertainty
    # tip displaced to target: pixel at target_tip is limb-coloured now
    px = out[32, 49].astype(int)
    limb = np.array([40, 180, 40], dtype=int)
    assert np.abs(px - limb).max() <= 2
    # original tip area still limb
    assert np.abs(out[32, 40].astype(int) - limb).max() <= 2


def test_warp_rejects_extreme_scale():
    img, mask = _limb_image()
    bad = dict(PARAMS, target_tip={"x": 90, "y": 32})  # 80/30 = 2.67x
    with pytest.raises(ValueError) as ei:
        warp_stretch(img, mask, bad)
    assert ei.value.code == "E_INVALID_SCALE"
    bad2 = dict(PARAMS, target_tip={"x": 20, "y": 32})  # 10/30 = 0.33x
    with pytest.raises(ValueError):
        warp_stretch(img, mask, bad2)


def test_engine_warp_outside_affected_exact(limb_project):
    engine = limb_project["engine"]
    region = engine.manifest.regions[0]
    result = engine.preview({
        "op": "warp", "region_id": region.id, "params": dict(PARAMS),
    })
    source = engine.source_array()
    preview = decode_image(engine.store.get_bytes(result.preview_blob))
    affected = decode_mask(engine.store.get_bytes(result.affected_blob), source.shape[:2])
    assert np.array_equal(preview[~affected], source[~affected])
    # tip moved: target tip pixel changed from background to limb
    assert np.abs(preview[32, 49].astype(int) - source[32, 49].astype(int)).max() > 20
    assert result.uncertainty_blob is not None

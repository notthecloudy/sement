import json

import cv2
import numpy as np
import pytest

from sement.engine import Engine


def shirt_image() -> np.ndarray:
    """64x64 BGR grey bg with a blue rect 'shirt' (RGB 30,80,220)."""
    img = np.full((64, 64, 3), (180, 180, 180), dtype=np.uint8)
    img[16:48, 16:48] = (220, 80, 30)  # BGR blue-ish
    return img


def rect_mask(h=64, w=64, y0=16, y1=48, x0=16, x1=48) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def write_png(path, arr) -> str:
    ok = cv2.imwrite(str(path), arr)
    assert ok, f"failed to write {path}"
    return str(path)


@pytest.fixture()
def shirt_project(tmp_path):
    img_path = tmp_path / "source.png"
    write_png(img_path, shirt_image())
    project = tmp_path / "proj"
    engine = Engine.create(project, img_path, kind="photo")
    mask_path = tmp_path / "shirt_mask.png"
    write_png(mask_path, rect_mask())
    masks_json = tmp_path / "masks.json"
    masks_json.write_text(json.dumps([{"label": "shirt", "mask": str(mask_path)}]))
    regions = engine.import_masks(masks_json)
    return {"project": project, "engine": engine, "image_path": img_path,
            "regions": regions, "tmp": tmp_path}


@pytest.fixture()
def limb_project(tmp_path):
    img = np.full((64, 128, 3), (200, 200, 200), dtype=np.uint8)
    img[28:36, 10:41] = (40, 180, 40)  # BGR green limb
    img_path = tmp_path / "limb.png"
    write_png(img_path, img)
    project = tmp_path / "limbproj"
    engine = Engine.create(project, img_path, kind="photo")
    mask = np.zeros((64, 128), dtype=np.uint8)
    mask[28:36, 10:41] = 255
    mask_path = tmp_path / "limb_mask.png"
    write_png(mask_path, mask)
    masks_json = tmp_path / "masks.json"
    masks_json.write_text(json.dumps([{"label": "arm", "mask": str(mask_path)}]))
    regions = engine.import_masks(masks_json)
    return {"project": project, "engine": engine, "image_path": img_path,
            "regions": regions, "tmp": tmp_path, "image": img}

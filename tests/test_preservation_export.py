import cv2
import numpy as np

from sement.engine import Engine, decode_image, decode_mask


def test_exported_png_outside_affected_equals_source(shirt_project, tmp_path):
    engine = shirt_project["engine"]
    region = engine.manifest.regions[0]
    result = engine.preview({
        "op": "color", "region_id": region.id,
        "params": {"target_hex": "#8B0000", "strength": 1.0, "feather_px": 3},
    })
    engine.commit(result)

    from sement.cli import main

    out_path = tmp_path / "export.png"
    assert main(["export", str(shirt_project["project"]), str(out_path)]) == 0
    exported = cv2.imread(str(out_path))
    source = cv2.imread(str(shirt_project["image_path"]))
    op = engine.manifest.ops[0]
    affected = decode_mask(engine.store.get_bytes(op.affected_blob), source.shape[:2])
    assert np.array_equal(exported[~affected], source[~affected])
    # and decoded current image agrees
    current = decode_image(engine.current_image())
    assert np.array_equal(current[~affected], source[~affected])

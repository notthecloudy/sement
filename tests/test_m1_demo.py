"""M1 manual-demo acceptance, per source category.

Flow for every category: import synthetic image -> draw a region manually
(``create_region``, no probes/AI) -> refine with ``apply_mask_op("grow")``
-> recolour preview+commit -> classical fill preview+commit -> undo/redo
-> export PNG with pixels outside the last affected mask byte-identical
to the original source. The ``pixel_art`` case is manual-only by
construction: only manual mask ops plus the classical providers
(``core-color`` / ``classical-telea``) run; no segment/generative provider
is invoked (sd-inpaint additionally refuses pixel_art in the engine).

Feather is pinned to 0 here so the committed affected mask equals the
region mask exactly, making the preservation check exact via
``engine.region_mask`` as well as via the op's ``affected_blob``.
"""

import numpy as np
import pytest
from PIL import Image

from sement.engine import Engine, decode_image, decode_mask

SIZE = 96


def _photo() -> np.ndarray:
    rng = np.random.default_rng(42)
    img = np.empty((SIZE, SIZE, 3), dtype=np.float64)
    img[:, :, 0] = np.linspace(40, 200, SIZE)[None, :]
    img[:, :, 1] = np.linspace(60, 180, SIZE)[:, None]
    img[:, :, 2] = 120.0
    img = img + rng.integers(-12, 13, size=(SIZE, SIZE, 1))
    img = np.clip(img, 0, 255).astype(np.uint8)
    img[24:72, 24:72] = (200, 40, 40)  # solid object block
    return img


def _anime() -> np.ndarray:
    img = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    img[:56] = (80, 160, 255)      # sky
    img[56:] = (90, 200, 90)       # ground
    img[16:28, 42:54] = (30, 30, 40)   # head
    img[28:76, 38:58] = (30, 30, 40)   # body silhouette
    return img


def _render() -> np.ndarray:
    img = np.tile(np.array([35, 38, 48], dtype=np.float64), (SIZE, SIZE, 1))
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    for cx, cy, r, base in ((32, 36, 18, (220, 90, 60)),
                            (66, 62, 14, (70, 140, 230))):
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        light = np.sqrt((xx - (cx - r * 0.35)) ** 2
                        + (yy - (cy - r * 0.35)) ** 2)
        shade = np.clip(1.15 - light / (r * 1.6), 0.25, 1.0)
        inside = dist <= r
        img[inside] = np.asarray(base, dtype=np.float64) * shade[inside, None]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _pixel_art() -> np.ndarray:
    small = np.empty((24, 24, 3), dtype=np.uint8)
    small[:] = (70, 130, 220)
    small[18:] = (60, 180, 80)
    small[8:12, 10:14] = (230, 60, 50)
    small[12:20, 10:14] = (230, 60, 50)
    return np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)  # NEAREST x4


GENERATORS = {
    "photo": (_photo, "photo"),
    "anime": (_anime, "anime"),
    "render": (_render, "render"),
    "pixel_art": (_pixel_art, "pixel_art"),
}


@pytest.mark.parametrize("category", ["photo", "anime", "render", "pixel_art"])
def test_manual_demo_per_category(category, tmp_path):
    generate, kind = GENERATORS[category]
    source_rgb = generate()
    assert source_rgb.shape == (SIZE, SIZE, 3)
    img_path = tmp_path / "source.png"
    Image.fromarray(source_rgb).save(img_path)

    project = tmp_path / "proj"
    engine = Engine.create(project, img_path, kind=kind)
    source = engine.source_array()
    assert source.shape[:2] == (SIZE, SIZE)

    # draw manually, then refine (grow) -> derived sibling region
    drawn = engine.create_region("object", {
        "op": "rectangle", "params": {"p1": [26, 26], "p2": [69, 69]}})
    region = engine.apply_mask_op(drawn.id, "grow", {"px": 2})
    assert region.derived_from == [drawn.id]
    mask = engine.region_mask(region, (SIZE, SIZE))
    assert mask.any() and not mask.all()

    # recolour: preview carries plan mask_pixels verbatim (R4), diff 0 outside
    plan = engine.plan_recolour("#8B0000", region_id=region.id, feather_px=0)
    result = engine.execute_plan(plan)
    assert result.metrics["mask_pixels"] == plan.mask_pixels
    assert result.metrics["mask_pixels"] == int(mask.sum())
    assert result.metrics["outside_diff"]["max_absdiff"] == 0
    assert result.affected_blob
    engine.commit(result)
    recoloured = engine.current_image()
    current = decode_image(recoloured)
    assert np.array_equal(current[~mask], source[~mask])
    assert not np.array_equal(current[mask], source[mask])

    # fill (classical telea; honestly degraded -> explicit confirm)
    fill_result = engine.preview({
        "op": "fill", "region_id": region.id, "params": {"feather_px": 0}})
    assert fill_result.metrics["outside_diff"]["max_absdiff"] == 0
    assert fill_result.metrics["mask_pixels"] == int(mask.sum())
    assert fill_result.affected_blob
    engine.commit(fill_result, confirm_degraded=True)
    filled = engine.current_image()
    assert filled != recoloured

    # undo returns to the pre-fill (recoloured) state; redo restores fill
    engine.undo()
    assert engine.current_image() == recoloured
    engine.redo()
    assert engine.current_image() == filled

    # export: PNG dims match source; outside last affected mask == original
    exported = decode_image(filled)
    assert exported.shape == source.shape
    last_op = engine.manifest.ops[engine.manifest.head_op]
    assert last_op.type == "fill"
    affected = decode_mask(
        engine.store.get_bytes(last_op.affected_blob), (SIZE, SIZE))
    assert np.array_equal(affected, mask)  # feather 0: affected == region mask
    assert np.array_equal(exported[~affected], source[~affected])
    assert np.array_equal(exported[~mask], source[~mask])

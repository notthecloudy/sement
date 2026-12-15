import numpy as np
import pytest

from sement import mask_ops
from sement.engine import Engine, decode_image, decode_mask
from sement.mask_ops import MaskOpError
from sement.schema import InvalidRegionError, NoTargetError

H, W = 48, 64


def zeros():
    return np.zeros((H, W), dtype=np.uint8)


def full():
    return np.full((H, W), 255, dtype=np.uint8)


# --- pure mask_ops ---

def test_brush_paints_disk_and_line_without_gaps():
    out = mask_ops.brush(zeros(), [[5, 10], [50, 10]], radius=3)
    assert out[10, 5] == 255 and out[10, 30] == 255 and out[10, 50] == 255
    assert out[7, 5] == 255  # disk stamped at start point
    assert out[6, 5] == 0
    assert out[10, 1] == 0  # 4px left of the start point: outside radius 3
    # no gaps along the whole segment
    assert (out[10, 5:51] == 255).all()


def test_brush_erase_removes():
    out = mask_ops.brush(full(), [[10, 20], [40, 20]], radius=2, erase=True)
    assert out[20, 10] == 0 and out[20, 25] == 0 and out[20, 40] == 0
    assert out[0, 0] == 255 and out[47, 63] == 255


def test_brush_validation():
    with pytest.raises(ValueError):
        mask_ops.brush(zeros(), [], radius=3)
    with pytest.raises(ValueError):
        mask_ops.brush(zeros(), [[1, 1]], radius=-1)


def test_polygon_fills_inside_only():
    tri = [[10, 10], [50, 10], [10, 35]]
    out = mask_ops.polygon(zeros(), tri)
    assert out[15, 15] == 255  # inside
    assert out[40, 55] == 0  # opposite corner outside
    assert out[10, 10] == 255  # vertex


def test_lasso_fills_and_requires_three_points():
    square = [[16, 12], [48, 12], [48, 36], [16, 36]]
    out = mask_ops.lasso(zeros(), square)
    assert out[24, 32] == 255
    assert out[0, 0] == 0 and out[47, 63] == 0
    with pytest.raises(MaskOpError) as exc:
        mask_ops.lasso(zeros(), [[1, 1], [2, 2]])
    assert exc.value.code == "E_INVALID_REGION"
    with pytest.raises(ValueError):
        mask_ops.polygon(zeros(), [[1, 1]])


def test_rectangle_inclusive_corners_and_normalised():
    out = mask_ops.rectangle(zeros(), [10, 10], [20, 15])
    assert out[10, 10] == 255 and out[15, 20] == 255
    assert out[15, 21] == 0 and out[16, 10] == 0 and out[10, 9] == 0
    flipped = mask_ops.rectangle(zeros(), [20, 15], [10, 10])
    assert np.array_equal(out, flipped)


def test_ellipse_bounds():
    out = mask_ops.ellipse(zeros(), [32, 24], [10, 5])
    assert out[24, 32] == 255
    assert out[24, 42] == 255  # +rx edge
    assert out[24, 43] == 0
    assert out[29, 32] == 255  # +ry edge
    assert out[30, 32] == 0
    assert out[0, 0] == 0


def test_grow_expands_and_contract_shrinks():
    m = zeros()
    m[20:28, 20:28] = 255
    grown = mask_ops.grow(m, 2)
    assert grown[24, 18] == 255  # 2px outside left edge
    assert grown[24, 17] == 0
    shrunk = mask_ops.contract(m, 2)
    assert shrunk[24, 20] == 0 and shrunk[24, 21] == 0
    assert shrunk[24, 22] == 255


def test_grow_contract_reject_non_positive():
    m = zeros()
    m[10:20, 10:20] = 255
    for fn in (mask_ops.grow, mask_ops.contract):
        with pytest.raises(ValueError):
            fn(m, 0)
        with pytest.raises(ValueError):
            fn(m, -1)


def test_opening_shrinks_or_preserves_convex_disk():
    yy, xx = np.mgrid[0:H, 0:W]
    disk = (((xx - 32) ** 2 + (yy - 24) ** 2) <= 10 ** 2).astype(np.uint8) * 255
    opened = mask_ops.contract(mask_ops.grow(disk, 3), 3)
    assert (opened > 0).sum() <= (disk > 0).sum()
    assert int(((opened > 0) & ~(disk > 0)).sum()) == 0  # opening stays inside
    assert opened[24, 32] == 255


def test_invert_is_complement():
    m = zeros()
    m[5:20, 5:30] = 255
    inv = mask_ops.invert(m)
    assert np.array_equal(mask_ops.invert(inv), m)
    assert int((inv > 0).sum()) + int((m > 0).sum()) == H * W
    assert inv[0, 0] == 255 and inv[10, 10] == 0


def test_combine_algebra_partition():
    a = zeros(); a[:, :32] = 255
    b = zeros(); b[10:38, 16:48] = 255
    union = mask_ops.combine(a, b, "union")
    inter = mask_ops.combine(a, b, "intersect")
    sub = mask_ops.combine(a, b, "subtract")
    ab, bb = a > 0, b > 0
    assert np.array_equal(union > 0, ab | bb)
    assert np.array_equal(inter > 0, ab & bb)
    assert np.array_equal(sub > 0, ab & ~bb)
    # partition: union = intersect + disjoint parts, all disjoint
    only_a, only_b = ab & ~bb, bb & ~ab
    assert np.array_equal(union > 0, (inter > 0) | only_a | only_b)
    assert not (only_a & only_b).any()
    assert not ((inter > 0) & only_a).any()
    with pytest.raises(ValueError):
        mask_ops.combine(a, np.zeros((10, 10), dtype=np.uint8), "union")
    with pytest.raises(ValueError):
        mask_ops.combine(a, b, "bogus")


def test_feather_soft_edges():
    m = zeros()
    m[12:36, 16:48] = 255
    f = mask_ops.feather(m, 3)
    assert f.dtype == np.uint8
    assert f[24, 32] == 255  # interior
    assert f[0, 0] == 0 and f[47, 63] == 0  # far exterior
    band = f[(f > 0) & (f < 255)]
    assert band.size > 0  # intermediate edge values exist
    with pytest.raises(ValueError):
        mask_ops.feather(m, -1)


def test_inputs_never_mutated():
    m = zeros()
    m[10:30, 10:40] = 255
    snapshot = m.copy()
    mask_ops.brush(m, [[0, 0], [63, 47]], 4)
    mask_ops.polygon(m, [[5, 5], [40, 5], [40, 40]])
    mask_ops.rectangle(m, [1, 1], [9, 9])
    mask_ops.ellipse(m, [32, 24], [8, 4])
    mask_ops.grow(m, 2)
    mask_ops.contract(m, 2)
    mask_ops.feather(m, 2)
    mask_ops.invert(m)
    mask_ops.combine(m, m, "union")
    assert np.array_equal(m, snapshot)


# --- engine integration (shirt_project is 64x64) ---

def _u8(engine, region, shape=(64, 64)):
    return engine.region_mask(region, shape).astype(np.uint8) * 255


def test_create_region_via_brush(shirt_project):
    engine = shirt_project["engine"]
    r = engine.create_region(
        "hat", {"op": "brush",
                "params": {"points": [[10, 10], [40, 10]], "radius": 3}})
    assert r.status == "accepted"
    assert r.derived_from == []
    assert r.provenance.source == "manual"
    assert r.id in [x.id for x in engine.list_regions()]
    expected = mask_ops.brush(
        np.zeros((64, 64), dtype=np.uint8), [[10, 10], [40, 10]], 3)
    assert np.array_equal(_u8(engine, r), expected)
    assert r.bbox == [7, 7, 44, 14]


def test_create_region_via_rectangle(shirt_project):
    engine = shirt_project["engine"]
    r = engine.create_region(
        "scarf", {"op": "rectangle", "params": {"p1": [5, 50], "p2": [20, 55]}})
    expected = mask_ops.rectangle(
        np.zeros((64, 64), dtype=np.uint8), [5, 50], [20, 55])
    assert np.array_equal(_u8(engine, r), expected)


def test_apply_grow_mints_derived_sibling(shirt_project):
    engine = shirt_project["engine"]
    src = engine.manifest.regions[0]
    before = _u8(engine, src)
    grown = engine.apply_mask_op(src.id, "grow", {"px": 2})
    assert grown.id != src.id
    assert grown.derived_from == [src.id]
    assert grown.label == src.label
    assert grown.provenance.source == "derived"
    assert grown.status == "accepted"
    assert np.array_equal(_u8(engine, src), before)  # source mask unchanged
    assert np.array_equal(_u8(engine, grown), mask_ops.grow(before, 2))
    assert engine.get_region(src.id).status == "accepted"  # source stays active
    assert engine.verify()["ok"]


def test_empty_result_refused_project_unchanged(shirt_project):
    engine = shirt_project["engine"]
    r = engine.create_region(
        "hat", {"op": "brush",
                "params": {"points": [[10, 10], [40, 10]], "radius": 3}})
    before_mask = _u8(engine, r)
    n_regions, n_ops, head = (len(engine.manifest.regions),
                              len(engine.manifest.ops), engine.manifest.head_op)
    with pytest.raises(InvalidRegionError) as exc:
        engine.apply_mask_op(
            r.id, "brush",
            {"points": [[10, 10], [40, 10]], "radius": 10, "erase": True})
    assert exc.value.code == "E_INVALID_REGION"
    assert len(engine.manifest.regions) == n_regions
    assert len(engine.manifest.ops) == n_ops
    assert engine.manifest.head_op == head
    assert np.array_equal(_u8(engine, engine.get_region(r.id)), before_mask)
    # clear always lands on the same empty refusal
    with pytest.raises(InvalidRegionError):
        engine.apply_mask_op(r.id, "clear", {})


def test_full_result_refused(shirt_project):
    engine = shirt_project["engine"]
    src = engine.manifest.regions[0]
    n_regions, n_ops = len(engine.manifest.regions), len(engine.manifest.ops)
    with pytest.raises(InvalidRegionError) as exc:
        engine.apply_mask_op(
            src.id, "rectangle", {"p1": [0, 0], "p2": [63, 63]})
    assert exc.value.code == "E_INVALID_REGION"
    assert len(engine.manifest.regions) == n_regions
    assert len(engine.manifest.ops) == n_ops


def test_apply_unknown_region_and_op(shirt_project):
    engine = shirt_project["engine"]
    with pytest.raises(NoTargetError):
        engine.apply_mask_op("nope", "grow", {"px": 1})
    src = engine.manifest.regions[0]
    with pytest.raises(InvalidRegionError):
        engine.apply_mask_op(src.id, "bogus", {})


def test_apply_combine_with_other_region(shirt_project):
    engine = shirt_project["engine"]
    other = engine.create_region(
        "hat", {"op": "rectangle", "params": {"p1": [40, 40], "p2": [55, 55]}})
    src = engine.manifest.regions[0]
    combined = engine.apply_mask_op(
        src.id, "union", {"other_region_id": other.id})
    expected = mask_ops.combine(_u8(engine, src), _u8(engine, other), "union")
    assert np.array_equal(_u8(engine, combined), expected)


def test_rename_supersedes_with_relation(shirt_project):
    engine = shirt_project["engine"]
    old = engine.manifest.regions[0]
    new = engine.rename_region(old.id, "blouse")
    assert new.id != old.id
    assert new.label == "blouse"
    assert new.custom is False  # 'blouse' is a seed label (is_custom_label)
    assert new.derived_from == [old.id]
    assert new.mask_blob == old.mask_blob
    assert engine.get_region(old.id).status == "superseded"
    assert engine.get_region(new.id).status == "accepted"
    rels = [(r.type, r.from_id, r.to) for r in engine.manifest.relations]
    assert ("SUPERSEDES", new.id, old.id) in rels
    assert old.id in [r.id for r in engine.list_regions()]


def test_duplicate_region_same_mask_new_id(shirt_project):
    engine = shirt_project["engine"]
    src = engine.manifest.regions[0]
    dup = engine.duplicate_region(src.id)
    assert dup.id != src.id
    assert dup.derived_from == [src.id]
    assert np.array_equal(_u8(engine, dup), _u8(engine, src))


def test_delete_region_terminal(shirt_project):
    engine = shirt_project["engine"]
    src = engine.manifest.regions[0]
    deleted = engine.delete_region(src.id)
    assert deleted.status == "deleted"
    assert engine.get_region(src.id).status == "deleted"
    with pytest.raises(InvalidRegionError):
        engine.plan_recolour("#8B0000", region_id=src.id)


def test_set_visible_in_place(shirt_project):
    engine = shirt_project["engine"]
    src = engine.manifest.regions[0]
    out = engine.set_region_visible(src.id, False)
    assert out.id == src.id
    assert out.visible is False
    reloaded = Engine(shirt_project["project"])
    assert reloaded.get_region(src.id).visible is False


def test_revalidate_clears_stale_and_unblocks_plan(shirt_project):
    engine = shirt_project["engine"]
    src = engine.manifest.regions[0]
    src.stale = True
    engine.save()
    with pytest.raises(Exception) as exc:
        engine.plan_recolour("#8B0000", region_id=src.id)
    assert getattr(exc.value, "code", None) == "E_STALE_PLAN"
    out = engine.revalidate_region(src.id)
    assert out.stale is False
    plan = engine.plan_recolour("#8B0000", region_id=src.id)
    assert plan.region_id == src.id
    reloaded = Engine(shirt_project["project"])
    assert reloaded.get_region(src.id).stale is False


def test_persistence_preserves_new_regions(shirt_project):
    engine = shirt_project["engine"]
    src = engine.manifest.regions[0]
    grown = engine.apply_mask_op(src.id, "grow", {"px": 1})
    renamed = engine.rename_region(grown.id, "top")
    reloaded = Engine(shirt_project["project"])
    ids = [r.id for r in reloaded.list_regions()]
    assert grown.id in ids and renamed.id in ids
    assert reloaded.get_region(renamed.id).label == "top"
    assert reloaded.get_region(renamed.id).derived_from == [grown.id]
    assert reloaded.get_region(grown.id).status == "superseded"
    assert np.array_equal(_u8(reloaded, renamed), _u8(engine, grown))
    assert reloaded.verify()["ok"]


def test_preservation_on_derived_region(shirt_project):
    engine = shirt_project["engine"]
    src = engine.manifest.regions[0]
    derived = engine.apply_mask_op(src.id, "grow", {"px": 1})
    result = engine.preview({
        "op": "color", "region_id": derived.id,
        "params": {"target_hex": "#8B0000", "strength": 1.0, "feather_px": 3},
    })
    assert result.metrics["outside_diff"]["max_absdiff"] == 0
    engine.commit(result)
    source = engine.source_array()
    current = decode_image(engine.current_image())
    op = engine.manifest.ops[engine.manifest.head_op]
    affected = decode_mask(
        engine.store.get_bytes(op.affected_blob), source.shape[:2])
    assert np.array_equal(current[~affected], source[~affected])

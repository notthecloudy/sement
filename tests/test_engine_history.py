import json

import numpy as np
import pytest

from sement.engine import Engine, decode_image
from sement.schema import LowConfidenceError


def _recolour_req(engine, **over):
    region = engine.manifest.regions[0]
    req = {
        "op": "color", "region_id": region.id,
        "params": {"target_hex": "#8B0000", "strength": 1.0, "feather_px": 2},
    }
    req.update(over)
    return req


def test_preview_commit_undo_redo_reject_persist(shirt_project):
    engine = shirt_project["engine"]
    project = shirt_project["project"]
    region = engine.manifest.regions[0]
    assert region.confidence.detection is None  # manual import: null confidences pass gate

    manifest_bytes_before = (project / "manifest.json").read_bytes()
    result = engine.preview(_recolour_req(engine))
    # preview mutates nothing in manifest
    assert (project / "manifest.json").read_bytes() == manifest_bytes_before
    assert engine.manifest.head_op == -1

    op = engine.commit(result)
    assert op.index == 0 and engine.manifest.head_op == 0
    edited = engine.current_image()
    source_bytes = (shirt_project["tmp"] / "source.png").read_bytes()
    assert edited != source_bytes

    src = decode_image(source_bytes)
    cur = decode_image(edited)
    mask = engine.region_mask(region, src.shape[:2])
    assert np.array_equal(cur[~mask], src[~mask])  # changed inside mask only
    assert not np.array_equal(cur[mask], src[mask])

    assert engine.undo() == -1
    assert engine.current_image() == source_bytes
    assert engine.redo() == 0
    assert engine.current_image() == edited

    # reject leaves head unchanged
    result2 = engine.preview(_recolour_req(engine))
    engine.reject(result2)
    assert engine.manifest.head_op == 0
    assert engine.current_image() == edited

    # save + reload persists
    engine.save()
    reloaded = Engine(project)
    assert reloaded.manifest.head_op == 0
    assert len(reloaded.manifest.ops) == 1
    assert reloaded.manifest.ops[0].output_blob == op.output_blob
    assert reloaded.current_image() == edited


def test_no_target_and_ambiguous(shirt_project, tmp_path):
    import cv2
    from conftest import rect_mask, write_png

    engine = shirt_project["engine"]
    with pytest.raises(Exception) as ei:
        engine.build_plan({"op": "color", "label": "nonexistent",
                           "params": {"target_hex": "#FF0000"}})
    assert ei.value.code == "E_NO_TARGET"

    # second identical-label region makes the label selector ambiguous
    mask2 = tmp_path / "m2.png"
    write_png(mask2, rect_mask())
    mj = tmp_path / "m.json"
    mj.write_text(json.dumps([{"label": "shirt", "mask": str(mask2)}]))
    engine.import_masks(mj)
    with pytest.raises(Exception) as ei:
        engine.build_plan({"op": "color", "label": "shirt",
                           "params": {"target_hex": "#FF0000"}})
    assert ei.value.code == "E_AMBIGUOUS"


def test_low_confidence_gate(shirt_project):
    engine = shirt_project["engine"]
    region = engine.manifest.regions[0]
    region.confidence.detection = 0.2
    region.confidence.label = 0.9
    engine.save()
    with pytest.raises(LowConfidenceError) as ei:
        engine.build_plan(_recolour_req(engine))
    assert ei.value.code == "E_LOW_CONFIDENCE"
    plan = engine.build_plan(_recolour_req(engine, confirm_low_confidence=True))
    assert plan.region_id == region.id


def test_stale_plan_rejected(shirt_project):
    engine = shirt_project["engine"]
    result = engine.preview(_recolour_req(engine))
    engine.commit(result)
    result2 = engine.preview(_recolour_req(engine))
    engine.undo()
    with pytest.raises(Exception) as ei:
        engine.commit(result2)
    assert ei.value.code == "E_STALE_PLAN"


def test_commit_after_undo_truncates(shirt_project):
    engine = shirt_project["engine"]
    r1 = engine.preview(_recolour_req(engine))
    engine.commit(r1)
    engine.undo()
    req = _recolour_req(engine)
    req["params"] = {"target_hex": "#00B000", "strength": 1.0, "feather_px": 2}
    r2 = engine.preview(req)
    engine.commit(r2)
    assert len(engine.manifest.ops) == 1
    assert engine.manifest.head_op == 0
    assert engine.manifest.ops[0].params["target_hex"] == "#00B000"
    assert engine.redo() == 0


def test_fill_marks_stale_and_degraded(shirt_project):
    engine = shirt_project["engine"]
    region = engine.manifest.regions[0]
    result = engine.preview({"op": "fill", "region_id": region.id,
                             "params": {"feather_px": 0}})
    assert result.degraded is True
    engine.commit(result)
    assert engine.get_region(region.id).stale is True
    with pytest.raises(Exception) as ei:
        engine.build_plan({"op": "color", "region_id": region.id,
                           "params": {"target_hex": "#FF0000"}})
    assert ei.value.code == "E_STALE_PLAN"


def test_missing_provider_rejected(shirt_project):
    engine = shirt_project["engine"]
    with pytest.raises(Exception) as ei:
        engine.build_plan(_recolour_req(engine, provider_id="grounding-sam"))
    assert ei.value.code == "E_PROVIDER_MISSING"

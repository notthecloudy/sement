import json

import numpy as np
import pytest

from sement.engine import Engine, decode_image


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
    assert region.confidence.detection is None  # manual import: null confidences
    assert region.status == "accepted"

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


def test_confidence_does_not_gate_accepted_region(shirt_project):
    # CONFIDENCE_GATE removed: scores are stored/displayed only; an accepted
    # region plans fine regardless of detection/label values.
    engine = shirt_project["engine"]
    region = engine.manifest.regions[0]
    region.confidence.detection = 0.2
    region.confidence.label = 0.9
    engine.save()
    plan = engine.build_plan(_recolour_req(engine))
    assert plan.region_id == region.id
    assert not hasattr(plan, "confirm_low_confidence")


def test_stale_plan_rejected(shirt_project):
    engine = shirt_project["engine"]
    result = engine.preview(_recolour_req(engine))
    engine.commit(result)
    result2 = engine.preview(_recolour_req(engine))
    engine.undo()
    with pytest.raises(Exception) as ei:
        engine.commit(result2)
    assert ei.value.code == "E_STALE_PLAN"


def test_commit_after_undo_keeps_orphan_rows(shirt_project):
    engine = shirt_project["engine"]
    r1 = engine.preview(_recolour_req(engine))
    engine.commit(r1)
    engine.undo()
    req = _recolour_req(engine)
    req["params"] = {"target_hex": "#00B000", "strength": 1.0, "feather_px": 2}
    r2 = engine.preview(req)
    engine.commit(r2)
    # No truncation: redo-tail row is retained as an orphan branch.
    assert len(engine.manifest.ops) == 2
    assert engine.manifest.head_op == 1
    assert engine.manifest.ops[0].params["target_hex"] == "#8B0000"
    assert engine.manifest.ops[1].params["target_hex"] == "#00B000"
    assert engine.manifest.ops[1].parent_id is None
    assert engine.manifest.ops[1].op_hash
    assert engine.current_image() == engine.store.get_bytes(r2.preview_blob)
    # redo at branch tip is a no-op; undo returns to genesis (parent of both)
    assert engine.redo() == 1
    assert engine.undo() == -1


def test_fill_marks_stale_and_degraded(shirt_project):
    engine = shirt_project["engine"]
    region = engine.manifest.regions[0]
    result = engine.preview({"op": "fill", "region_id": region.id,
                             "params": {"feather_px": 0}})
    assert result.degraded is True
    # Degraded commits are blocked without explicit confirmation.
    with pytest.raises(Exception) as ei:
        engine.commit(result)
    assert ei.value.code == "E_DEGRADED_CONFIRM_REQUIRED"
    assert engine.manifest.head_op == -1
    assert engine.manifest.ops == []
    engine.commit(result, confirm_degraded=True)
    op = engine.manifest.ops[-1]
    assert op.confirm_degraded is True and op.actor == "user"
    assert op.parent_id is None and op.parent_hash and op.op_hash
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

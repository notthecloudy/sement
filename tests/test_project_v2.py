import hashlib
import json
import sqlite3

import cv2
import numpy as np
import pytest

from sement import store as store_mod
from sement.engine import Engine
from sement.schema import (
    Confidence,
    ImageTooLargeError,
    ProjectCorruptError,
    Provenance,
)
from sement.store import CASStore, load_project, project_lock


def _hashes(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _v1_project(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    cas = CASStore(project)
    ok, enc = cv2.imencode(".png", np.full((64, 64, 3), 180, dtype=np.uint8))
    assert ok
    source_blob = cas.put_bytes(enc.tobytes())
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255
    ok, enc = cv2.imencode(".png", mask)
    assert ok
    mask_blob = cas.put_bytes(enc.tobytes())
    ok, enc = cv2.imencode(".png", mask)
    assert ok
    old_blob = cas.put_bytes(enc.tobytes() + b"old")
    manifest = {
        "schema_version": 1,
        "project_id": "0123456789abcdef0123456789abcdef",
        "source": {"blob": source_blob, "width": 64, "height": 64,
                   "kind": "photo", "rights_note": ""},
        "characters": [{"id": "char-1", "label": "character", "bbox": [0, 0, 64, 64]}],
        "regions": [{
            "id": "region-1", "character_id": "char-1", "label": "shirt",
            "custom": False, "mask_blob": mask_blob, "bbox": [16, 16, 48, 48],
            "depth_rank": 0, "visible": True, "occluded_by": [],
            "confidence": {"detection": None, "label": None, "mask_iou_pred": None},
            "appearance": None, "stale": False,
            "provenance": {"source": "manual", "provider_id": "manual",
                           "provider_version": "1", "params_hash": "abc", "op_id": None},
        }],
        "landmarks": [],
        "relations": [],
        "analyses": [{
            "provider_id": "grounding-sam", "labels": ["hair"],
            "region_ids": ["region-9"], "ts": "2026-01-01T00:00:00+00:00",
            "threshold": 0.25,
            "replaced_regions": [{
                "id": "region-9", "character_id": "char-1", "label": "hair",
                "custom": False, "mask_blob": old_blob, "bbox": [4, 4, 20, 20],
                "depth_rank": 0, "visible": True, "occluded_by": [],
                "confidence": {"detection": 0.9, "label": 0.9, "mask_iou_pred": 0.8},
                "appearance": None, "stale": False,
                "provenance": {"source": "model", "provider_id": "grounding-sam",
                               "provider_version": "1", "params_hash": "def", "op_id": None},
            }],
            "warnings": [],
        }],
        "ops": [],
        "head_op": -1,
    }
    (project / "manifest.json").write_text(json.dumps(manifest))
    return project, {source_blob, mask_blob, old_blob}


def test_v1_loads_migrates_on_save_blobs_untouched(tmp_path):
    project, blob_hashes = _v1_project(tmp_path)
    blobs_before = {
        h: hashlib.sha256(CASStore(project).get_bytes(h)).hexdigest()
        for h in blob_hashes
    }

    loaded = load_project(project)
    assert loaded.schema_version == 2
    assert [r.status for r in loaded.regions] == ["accepted"]
    assert loaded.regions[0].scope == "character"
    assert loaded.regions[0].label == "shirt"
    assert len(loaded.proposals) == 1
    prop = loaded.proposals[0]
    assert prop.label is None and prop.prompt == "hair"
    assert prop.provenance.source == "historical_replaced"
    # snapshot stays v1 until first save
    assert json.loads((project / "manifest.json").read_text())["schema_version"] == 1

    engine = Engine(project)
    engine.save()
    snapshot = json.loads((project / "manifest.json").read_text())
    assert snapshot["schema_version"] == 2
    assert snapshot["regions"][0]["status"] == "accepted"
    assert snapshot["proposals"][0]["prompt"] == "hair"
    assert snapshot["proposals"][0]["label"] is None
    conn = sqlite3.connect(project / "project.db")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    conn.close()

    for h, digest in blobs_before.items():
        assert CASStore(project).path_for(h).exists()
        assert hashlib.sha256(CASStore(project).get_bytes(h)).hexdigest() == digest


def test_new_project_is_v2(shirt_project):
    engine = shirt_project["engine"]
    assert engine.manifest.schema_version == 2
    region = engine.manifest.regions[0]
    assert region.status == "accepted"
    assert region.scope == "character"
    assert region.character_id == engine.manifest.characters[0].id
    assert (shirt_project["project"] / "project.db").exists()


def test_corrupt_db_coded_error_files_preserved(shirt_project):
    project = shirt_project["project"]
    (project / "project.db").write_bytes(b"not a database at all" * 64)
    before = _hashes(project)
    with pytest.raises(ProjectCorruptError) as ei:
        load_project(project)
    assert ei.value.code == "E_PROJECT_CORRUPT"
    assert _hashes(project) == before


def test_corrupt_manifest_json_coded_error(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text("{not json")
    with pytest.raises(ProjectCorruptError) as ei:
        load_project(project)
    assert ei.value.code == "E_PROJECT_CORRUPT"
    assert (project / "manifest.json").read_text() == "{not json"


def test_unknown_schema_version_refused(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(json.dumps({
        "schema_version": 99, "project_id": "x",
        "source": {"blob": "ab", "width": 1, "height": 1}}))
    with pytest.raises(ProjectCorruptError) as ei:
        load_project(project)
    assert ei.value.code == "E_PROJECT_CORRUPT"


def test_verify_clean_missing_and_tampered(shirt_project):
    engine = shirt_project["engine"]
    report = engine.verify()
    assert report["ok"] is True, report
    assert report["errors"] == [] and report["missing_blobs"] == []
    assert report["hash_mismatches"] == [] and report["dangling_refs"] == []

    mask_hash = engine.manifest.regions[0].mask_blob
    engine.store.delete(mask_hash)
    report = engine.verify()
    assert report["ok"] is False
    assert mask_hash in report["missing_blobs"]


def test_verify_detects_tampered_blob(shirt_project):
    engine = shirt_project["engine"]
    mask_hash = engine.manifest.regions[0].mask_blob
    path = engine.store.path_for(mask_hash)
    path.write_bytes(b"tampered bytes")
    report = engine.verify()
    assert report["ok"] is False
    assert mask_hash in report["hash_mismatches"]


def test_gc_dry_run_lists_then_apply_deletes_only_orphan(shirt_project):
    engine = shirt_project["engine"]
    orphan = engine.store.put_bytes(b"orphan-blob-bytes")
    keep = {engine.manifest.source.blob, engine.manifest.regions[0].mask_blob}

    dry = engine.gc(dry_run=True)
    assert orphan in dry["candidates"]
    assert engine.store.exists(orphan)

    applied = engine.gc(dry_run=False)
    assert orphan in applied["deleted"]
    assert not engine.store.exists(orphan)
    for h in keep:
        assert engine.store.exists(h)
    assert engine.verify()["ok"] is True


def test_lock_contention_blocks_commit_then_releases(shirt_project):
    engine = shirt_project["engine"]
    region = engine.manifest.regions[0]
    result = engine.preview({"op": "color", "region_id": region.id,
                             "params": {"target_hex": "#8B0000"}})
    with project_lock(shirt_project["project"]):
        with pytest.raises(Exception) as ei:
            engine.commit(result)
        assert ei.value.code == "E_PROJECT_LOCKED"
        assert engine.manifest.head_op == -1
        assert engine.manifest.ops == []
    engine.commit(result)
    assert engine.manifest.head_op == 0


class _Draft:
    pass


class _FakeSegment:
    info = None

    def segment(self, image, labels, threshold=0.25):
        from sement.providers.base import ProviderInfo

        self.info = ProviderInfo(id="grounding-sam", kind="segment", version="1",
                                 licence_spdx="Apache-2.0", status="available")
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[4:20, 4:20] = 255
        ok, enc = cv2.imencode(".png", mask)
        draft = _Draft()
        draft.label = "hair"
        draft.mask = mask
        draft.mask_bytes = enc.tobytes()
        draft.bbox = [4, 4, 20, 20]
        draft.confidence = Confidence(detection=0.2, label=0.9, mask_iou_pred=0.5)
        draft.character_id = None
        draft.region_id = "provider-supplied-1"
        draft.provenance = Provenance(source="model", provider_id="grounding-sam",
                                      provider_version="1", params_hash="ph")
        return [draft]


def test_analyse_makes_proposals_not_regions_then_accept(shirt_project):
    engine = shirt_project["engine"]
    before_regions = [r.id for r in engine.manifest.regions]
    proposals = engine.analyse(["hair"], provider=_FakeSegment())
    assert len(proposals) == 1
    prop = proposals[0]
    assert prop.label is None and prop.prompt == "hair"
    assert prop.confidence.label is None
    assert prop.confidence.detection == pytest.approx(0.2)
    assert prop.source_head_op == -1
    assert prop.source_sha256 == engine.manifest.source.blob
    assert [r.id for r in engine.manifest.regions] == before_regions
    record = engine.manifest.analyses[-1]
    assert record["proposal_ids"] == [prop.id]
    assert any("<0.35" in w for w in record["warnings"])

    with pytest.raises(Exception) as ei:
        engine.build_plan({"op": "color", "label": "hair",
                           "params": {"target_hex": "#FF0000"}})
    assert ei.value.code == "E_INVALID_REGION"
    with pytest.raises(Exception) as ei:
        engine.build_plan({"op": "color", "region_id": prop.id,
                           "params": {"target_hex": "#FF0000"}})
    assert ei.value.code == "E_INVALID_REGION"
    with pytest.raises(Exception) as ei:
        engine.accept_proposal("no-such-id")
    assert ei.value.code == "E_INVALID_REGION"

    region = engine.accept_proposal(prop.id)
    assert region.label == "hair" and region.status == "accepted"
    assert region.scope == "character" and region.character_id is not None
    assert region.derived_from == [prop.id]
    assert engine.get_proposal(prop.id).status == "accepted"
    plan = engine.build_plan({"op": "color", "label": "hair",
                              "params": {"target_hex": "#FF0000"}})
    assert plan.region_id == region.id


def test_image_side_limit_refused(tmp_path):
    img = np.zeros((8, 20000, 3), dtype=np.uint8)
    img_path = tmp_path / "huge.png"
    assert cv2.imwrite(str(img_path), img)
    with pytest.raises(ImageTooLargeError) as ei:
        Engine.create(tmp_path / "proj", img_path)
    assert ei.value.code == "E_IMAGE_TOO_LARGE"
    assert not (tmp_path / "proj" / "project.db").exists()


def test_warp_off_canvas_refused(limb_project):
    engine = limb_project["engine"]
    region = engine.manifest.regions[0]
    with pytest.raises(Exception) as ei:
        engine.build_plan({"op": "warp", "region_id": region.id, "params": {
            "anchor": {"x": 10, "y": 32}, "tip": {"x": 40, "y": 32},
            "target_tip": {"x": 500, "y": 32}, "feather_px": 0}})
    assert ei.value.code == "E_OFF_CANVAS"


def test_pixel_limit_helper():
    with pytest.raises(ImageTooLargeError):
        store_mod._check_image_limits(9000, 8000)  # 72 MP > 64 MP
    store_mod._check_image_limits(64, 64)  # no raise

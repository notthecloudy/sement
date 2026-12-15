import json

import pytest

from sement import store as store_mod
from sement.engine import Engine


def _req(engine, target="#8B0000"):
    region = engine.manifest.regions[0]
    return {"op": "color", "region_id": region.id,
            "params": {"target_hex": target, "strength": 1.0, "feather_px": 2}}


def _boom(*args, **kwargs):
    raise RuntimeError("simulated crash")


def test_crash_before_db_commit_keeps_old_head_and_pending(shirt_project, monkeypatch):
    engine = shirt_project["engine"]
    project = shirt_project["project"]
    result = engine.preview(_req(engine))
    engine.save_pending(result)
    # preview blobs are durable CAS files before the DB stage runs
    assert engine.store.exists(result.preview_blob)

    monkeypatch.setattr(store_mod, "_write_db", _boom)
    with pytest.raises(RuntimeError):
        engine.commit(result)
    monkeypatch.undo()

    reopened = Engine(project)
    assert reopened.manifest.head_op == -1
    assert reopened.manifest.ops == []
    assert reopened.verify()["ok"] is True
    # pending intact and committable after the crash point
    again = reopened.load_pending(result.result_id)
    reopened.commit(again)
    assert reopened.manifest.head_op == 0


def test_crash_mid_db_txn_rolls_back(shirt_project, monkeypatch):
    engine = shirt_project["engine"]
    project = shirt_project["project"]
    result = engine.preview(_req(engine))

    def _insert_then_crash(conn, manifest, project_dir):
        conn.execute("DELETE FROM ops")
        raise RuntimeError("simulated crash mid-txn")

    monkeypatch.setattr(store_mod, "_insert_all", _insert_then_crash)
    with pytest.raises(RuntimeError):
        engine.commit(result)
    monkeypatch.undo()

    reopened = Engine(project)
    assert reopened.manifest.head_op == -1
    assert reopened.manifest.ops == []
    assert reopened.verify()["ok"] is True


def test_crash_after_db_commit_before_snapshot_new_head_wins(shirt_project, monkeypatch):
    engine = shirt_project["engine"]
    project = shirt_project["project"]
    result = engine.preview(_req(engine))

    monkeypatch.setattr(store_mod, "_write_snapshot", _boom)
    with pytest.raises(RuntimeError):
        engine.commit(result)
    monkeypatch.undo()

    reopened = Engine(project)
    assert reopened.manifest.head_op == 0
    assert len(reopened.manifest.ops) == 1
    assert reopened.verify()["ok"] is True
    # snapshot regenerated on open/save, agrees with DB head
    reopened.save()
    snapshot = json.loads((project / "manifest.json").read_text())
    assert snapshot["head_op"] == 0
    assert snapshot["schema_version"] == 2


def test_two_previews_coexist_reject_one_shared_blob_safe(shirt_project):
    engine = shirt_project["engine"]
    r1 = engine.preview(_req(engine))
    r2 = engine.preview(_req(engine))
    assert r1.result_id != r2.result_id
    assert r1.preview_blob == r2.preview_blob  # deterministic shared CAS blob
    engine.save_pending(r1)
    engine.save_pending(r2)
    pending_dir = shirt_project["project"] / "pending"
    assert (pending_dir / f"{r1.result_id}.json").exists()
    assert (pending_dir / f"{r2.result_id}.json").exists()
    assert len(engine.list_pending()) == 2

    engine.reject(r1)
    assert not (pending_dir / f"{r1.result_id}.json").exists()
    # shared blob survives reject of the other preview
    assert engine.store.exists(r2.preview_blob)
    loaded = engine.load_pending(r2.result_id)
    engine.save_pending(loaded)  # still saveable/readable
    engine.commit(loaded)
    assert engine.manifest.head_op == 0
    assert engine.list_pending() == []


def test_commit_drops_only_own_pending(shirt_project):
    engine = shirt_project["engine"]
    r1 = engine.preview(_req(engine, "#8B0000"))
    r2 = engine.preview(_req(engine, "#00B000"))
    engine.save_pending(r1)
    engine.save_pending(r2)
    engine.commit(r1)
    remaining = [rec["result_id"] for rec in engine.list_pending()]
    assert remaining == [r2.result_id]
    # r2 was built at the old head: committable only as stale refusal
    with pytest.raises(Exception) as ei:
        engine.commit(engine.load_pending(r2.result_id))
    assert ei.value.code == "E_STALE_PLAN"


def test_colour_commit_does_not_clear_stale(shirt_project):
    engine = shirt_project["engine"]
    result = engine.preview(_req(engine))
    region = engine.get_region(result.region_id)
    region.stale = True
    engine.save()
    engine.commit(result)
    assert engine.get_region(result.region_id).stale is True


def test_legacy_pending_json_migrated_on_load(shirt_project):
    engine = shirt_project["engine"]
    project = shirt_project["project"]
    result = engine.preview(_req(engine))
    legacy = project / "pending.json"
    legacy.write_text(json.dumps({result.result_id: result.to_dict()}))
    assert not (project / "pending").exists()

    reopened = Engine(project)
    assert (project / "pending" / f"{result.result_id}.json").exists()
    assert not legacy.exists()
    loaded = reopened.load_pending(result.result_id)
    reopened.commit(loaded)
    assert reopened.manifest.head_op == 0

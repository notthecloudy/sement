import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import rect_mask, shirt_image, write_png
from sement import mcp_server as ms

EXPECTED_TOOLS = {
    "accept_proposal",
    "analyse",
    "apply_mask_op",
    "capabilities",
    "commit_preview",
    "create_region",
    "current_info",
    "delete_region",
    "discard_preview",
    "duplicate_region",
    "export_image",
    "history",
    "import_image",
    "import_manual_masks",
    "inspect_project",
    "list_regions",
    "preview_fill",
    "preview_recolour",
    "preview_warp",
    "redo",
    "rename_region",
    "revalidate_region",
    "set_region_visible",
    "undo",
}


def _setup_project(ws: Path) -> str:
    """Create ws/source.png + shirt mask and import them as project 'proj'."""
    ws.mkdir(parents=True, exist_ok=True)
    write_png(ws / "source.png", shirt_image())
    write_png(ws / "shirt_mask.png", rect_mask())
    (ws / "masks.json").write_text(
        json.dumps({"masks": [{"label": "shirt", "mask": "shirt_mask.png"}]})
    )
    imported = ms.import_image(ws, "proj", "source.png")
    assert "error_code" not in imported, imported
    regions = ms.import_manual_masks(ws, "proj", "masks.json")
    assert "error_code" not in regions, regions
    assert regions["labels"] == ["shirt"]
    return regions["regions"][0]["id"]


def _assert_error(result, code=None):
    assert isinstance(result, dict), result
    assert result["error_code"], result
    assert result["message"], result
    if code is not None:
        assert result["error_code"] == code, result


def test_capabilities_and_inspect_on_empty_workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()

    caps = ms.capabilities(ws)
    assert isinstance(caps, list)
    by_id = {c["id"]: c for c in caps}
    assert by_id["manual"]["status"] == "available"
    assert by_id["grounding-sam"]["status"] == "missing_weights"

    # no project yet in the empty workspace: coded error, no trace
    _assert_error(ms.inspect_project(ws, "proj"), "E_NO_TARGET")

    write_png(ws / "source.png", shirt_image())
    created = ms.import_image(ws, "proj", "source.png")
    assert "error_code" not in created, created

    info = ms.inspect_project(ws, "proj")
    assert info["head_op"] == -1
    assert info["ops_count"] == 0
    assert info["regions"] == []
    assert info["source"]["width"] == 64
    assert info["source"]["height"] == 64
    assert info["source"]["kind"] == "photo"


def test_workspace_escape_rejected(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    write_png(ws / "source.png", shirt_image())
    write_png(tmp_path / "outside.png", shirt_image())  # outside the workspace
    created = ms.import_image(ws, "proj", "source.png")
    assert "error_code" not in created, created

    for bad_project in ("../evil", "proj/../../evil", str(tmp_path / "absoutside")):
        _assert_error(ms.inspect_project(ws, bad_project), "E_INVALID_PATH")
        _assert_error(ms.current_info(ws, bad_project), "E_INVALID_PATH")

    _assert_error(ms.import_image(ws, "p2", "../outside.png"), "E_INVALID_PATH")
    _assert_error(
        ms.import_image(ws, "p2", str(tmp_path / "outside.png")), "E_INVALID_PATH"
    )
    _assert_error(ms.import_image(ws, "../p2", "source.png"), "E_INVALID_PATH")

    # absolute path INSIDE the workspace is allowed
    info = ms.inspect_project(ws, str(ws / "proj"))
    assert "error_code" not in info, info

    # masks: escape via masks_json path, via json entry, and via inline entry
    _assert_error(ms.import_manual_masks(ws, "proj", "../masks.json"), "E_INVALID_PATH")
    _assert_error(
        ms.import_manual_masks(
            ws, "proj", [{"label": "shirt", "mask": "../outside.png"}]
        ),
        "E_INVALID_PATH",
    )
    bad_json = ws / "bad_masks.json"
    bad_json.write_text(json.dumps([{"label": "shirt", "mask": "../outside.png"}]))
    _assert_error(ms.import_manual_masks(ws, "proj", "bad_masks.json"), "E_INVALID_PATH")

    # export escape is rejected even though the project exists
    _assert_error(ms.export_image(ws, "proj", "../evil.png"), "E_INVALID_PATH")
    _assert_error(
        ms.export_image(ws, "proj", str(tmp_path / "evil.png")), "E_INVALID_PATH"
    )

    # re-importing over an existing project is an error
    _assert_error(ms.import_image(ws, "proj", "source.png"), "E_PROJECT_EXISTS")


def test_full_flow_function_level(tmp_path):
    ws = tmp_path / "ws"
    region_id = _setup_project(ws)

    inspected = ms.inspect_project(ws, "proj")
    assert inspected["head_op"] == -1
    assert inspected["ops_count"] == 0
    assert len(inspected["regions"]) == 1
    region = inspected["regions"][0]
    assert region["id"] == region_id
    assert region["label"] == "shirt"
    assert region["custom"] is False
    assert region["stale"] is False
    assert region["confidence"]["detection"] is None

    analysis = ms.analyse(ws, "proj")
    assert analysis["ml_analysis_performed"] is False
    assert [r["label"] for r in analysis["regions"]] == ["shirt"]
    assert analysis["provider_statuses"]["grounding-sam"] == "missing_weights"
    assert any(
        "grounding-sam" in w and "missing_weights" in w
        for w in analysis["warnings"]
    ), analysis["warnings"]

    before = ms.current_info(ws, "proj")
    assert before["head_op"] == -1
    assert before["size"] == [64, 64]
    assert before["source_sha"] == before["current_sha"]

    preview = ms.preview_recolour(
        ws, "proj", {"region_id": region_id}, "#8B0000", strength=1.0, feather_px=2.0
    )
    assert "error_code" not in preview, preview
    assert preview["committed"] is False
    assert preview["metrics"]["outside_diff"]["max_absdiff"] == 0
    preview_path = Path(preview["preview_path"])
    assert preview_path.is_file()
    assert preview_path.resolve().is_relative_to(ws.resolve())

    # preview committed nothing: head and current blob unchanged
    after_preview = ms.current_info(ws, "proj")
    assert after_preview["head_op"] == before["head_op"] == -1
    assert after_preview["current_sha"] == before["current_sha"]

    committed = ms.commit_preview(ws, "proj", preview["result_id"])
    assert committed["committed"] is True, committed
    assert committed["head_op"] == 0

    records = ms.history(ws, "proj")
    assert isinstance(records, list) and len(records) == 1
    assert records[0]["type"] == "color"
    assert records[0]["index"] == 0

    exported = ms.export_image(ws, "proj", "exports/out.png")
    assert "error_code" not in exported, exported
    out = Path(exported["path"])
    assert out.is_file()
    assert out.resolve().is_relative_to(ws.resolve())
    assert hashlib.sha256(out.read_bytes()).hexdigest() == exported["sha256"]

    info = ms.current_info(ws, "proj")
    assert info["head_op"] == 0
    assert info["current_sha"] != info["source_sha"]

    assert ms.undo(ws, "proj")["head_op"] == -1
    assert ms.current_info(ws, "proj")["current_sha"] == info["source_sha"]

    assert ms.redo(ws, "proj")["head_op"] == 0
    assert ms.current_info(ws, "proj")["current_sha"] == info["current_sha"]


def test_preview_warp_fill_discard_and_no_target(tmp_path):
    ws = tmp_path / "ws"
    _setup_project(ws)

    warp = ms.preview_warp(
        ws,
        "proj",
        {"label": "shirt"},
        {"x": 20, "y": 32},
        {"x": 40, "y": 32},
        {"x": 48, "y": 32},
    )
    assert "error_code" not in warp, warp
    assert warp["metrics"]["outside_diff"]["max_absdiff"] == 0
    assert Path(warp["preview_path"]).is_file()

    fill = ms.preview_fill(ws, "proj", {"label": "shirt"})
    assert "error_code" not in fill, fill
    assert fill["metrics"]["degraded"] is True
    assert fill["degraded"] is True

    # neither preview committed
    assert ms.current_info(ws, "proj")["head_op"] == -1

    discarded = ms.discard_preview(ws, "proj", fill["result_id"])
    assert discarded["discarded"] is True, discarded
    _assert_error(ms.discard_preview(ws, "proj", fill["result_id"]), "E_NO_TARGET")
    assert ms.current_info(ws, "proj")["head_op"] == -1

    _assert_error(
        ms.preview_recolour(ws, "proj", {"label": "nope"}, "#FF0000"), "E_NO_TARGET"
    )
    _assert_error(ms.preview_recolour(ws, "proj", {}, "#FF0000"), "E_NO_TARGET")


def test_preview_fill_sd_missing_weights_structured_error(tmp_path, monkeypatch):
    monkeypatch.delenv("SEMENT_SD_INPAINT_MODEL", raising=False)
    ws = tmp_path / "ws"
    _setup_project(ws)
    assert ms.current_info(ws, "proj")["head_op"] == -1

    res = ms.preview_fill(
        ws, "proj", {"label": "shirt"},
        provider="sd-inpaint", prompt="short black hair", seed=42,
    )
    _assert_error(res, "E_PROVIDER_MISSING")
    assert ms.current_info(ws, "proj")["head_op"] == -1
    assert not (ws / "proj" / "pending.json").exists()


def test_preview_fill_sd_fake_provider_preview_and_commit(tmp_path, monkeypatch):
    import sement.engine as engine_mod

    from sement.providers.base import ProviderInfo

    seen = {}

    class FakeSd:
        def inpaint(self, image, mask, params=None):
            seen.update(params or {})
            out = np.array(image, copy=True)
            out[np.asarray(mask) > 0] = (10, 20, 30)
            return out, None, {
                "provider": "sd-inpaint", "provider_id": "sd-inpaint",
                "degraded": False, "seed": (params or {}).get("seed"),
            }

    info = ProviderInfo(id="sd-inpaint", kind="inpaint", version="1",
                        licence_spdx="CreativeML-OpenRAIL-M",
                        status="available", reason=None)
    monkeypatch.setattr(engine_mod, "get_provider_info", lambda pid: info)
    monkeypatch.setattr(engine_mod, "get_provider", lambda pid: FakeSd())

    ws = tmp_path / "ws"
    _setup_project(ws)

    # "sd" alias must canonicalize to the sd-inpaint plan.
    res = ms.preview_fill(
        ws, "proj", {"label": "shirt"},
        provider="sd", prompt="short black hair", seed=42,
    )
    assert "error_code" not in res, res
    assert res["provider"] == "sd-inpaint"
    assert res["actual_provider"] == "sd-inpaint"
    assert res["metrics"]["provider"] == "sd-inpaint"
    assert res["metrics"]["degraded"] is False
    assert res["degraded"] is False
    assert res["committed"] is False
    assert seen["prompt"] == "short black hair" and seen["seed"] == 42
    assert (ws / "proj" / "pending" / f"{res['result_id']}.json").exists()
    assert not (ws / "proj" / "pending.json").exists()
    assert ms.current_info(ws, "proj")["head_op"] == -1

    committed = ms.commit_preview(ws, "proj", res["result_id"])
    assert committed["committed"] is True, committed
    assert committed["head_op"] == 0


def test_degraded_commit_requires_confirm(tmp_path):
    ws = tmp_path / "ws"
    _setup_project(ws)
    fill = ms.preview_fill(ws, "proj", {"label": "shirt"})
    assert "error_code" not in fill, fill
    assert fill["degraded"] is True  # classical telea is honestly degraded
    blocked = ms.commit_preview(ws, "proj", fill["result_id"])
    _assert_error(blocked, "E_DEGRADED_CONFIRM_REQUIRED")
    assert ms.current_info(ws, "proj")["head_op"] == -1
    committed = ms.commit_preview(ws, "proj", fill["result_id"], confirm_degraded=True)
    assert committed["committed"] is True, committed
    assert committed["head_op"] == 0


def _stdio_smoke(ws: Path) -> dict:
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "sement.mcp_server", "--workspace", str(ws)],
        env=env,
        cwd=str(ws),
    )

    async def run() -> dict:
        async with asyncio.timeout(15):
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    result = await session.call_tool("capabilities", {})
                    payload = result.structured_content
                    if payload is None:
                        payload = json.loads(result.content[0].text)
                    return {"tools": sorted(t.name for t in tools.tools), "caps": payload}

    return asyncio.run(run())


def test_manual_region_tools_function_level(tmp_path):
    ws = tmp_path / "ws"
    shirt_id = _setup_project(ws)

    listed = ms.list_regions(ws, "proj")
    assert isinstance(listed, list) and len(listed) == 1
    entry = listed[0]
    for key in ("id", "label", "custom", "status", "stale", "visible",
                "bbox", "derived_from", "character_id"):
        assert key in entry, entry
    assert entry["id"] == shirt_id and entry["derived_from"] == []

    created = ms.create_region(
        ws, "proj", "hat", "brush",
        {"points": [[10, 4], [20, 4]], "radius": 2}, actor="alice")
    assert "error_code" not in created, created
    assert created["label"] == "hat" and created["status"] == "accepted"
    assert created["provenance"]["accepted_by"] == "alice"

    grown = ms.apply_mask_op(ws, "proj", shirt_id, "grow", {"px": 2})
    assert "error_code" not in grown, grown
    assert grown["id"] != shirt_id
    assert grown["derived_from"] == [shirt_id] and grown["label"] == "shirt"

    renamed = ms.rename_region(ws, "proj", grown["id"], "top")
    assert "error_code" not in renamed, renamed
    assert renamed["label"] == "top" and renamed["derived_from"] == [grown["id"]]

    dup = ms.duplicate_region(ws, "proj", renamed["id"])
    assert "error_code" not in dup, dup
    assert dup["id"] != renamed["id"] and dup["label"] == "top"

    hidden = ms.set_region_visible(ws, "proj", dup["id"], False)
    assert "error_code" not in hidden, hidden
    assert hidden["id"] == dup["id"] and hidden["visible"] is False

    deleted = ms.delete_region(ws, "proj", dup["id"])
    assert "error_code" not in deleted, deleted
    assert deleted["status"] == "deleted"

    ids = {r["id"]: r for r in ms.list_regions(ws, "proj")}
    assert ids[dup["id"]]["status"] == "deleted"
    assert ids[grown["id"]]["status"] == "superseded"

    # WorkspaceTools wrapper carries the same surface
    tools = ms.WorkspaceTools(ws)
    assert len(tools.list_regions("proj")) == len(ids)
    via_wrapper = tools.create_region(
        "proj", "cap", "rectangle", {"p1": [5, 50], "p2": [15, 55]})
    assert "error_code" not in via_wrapper, via_wrapper


def test_mask_op_coded_refusals(tmp_path):
    ws = tmp_path / "ws"
    _setup_project(ws)
    dot = ms.create_region(
        ws, "proj", "dot", "brush",
        {"points": [[10, 4], [12, 4]], "radius": 1})
    assert "error_code" not in dot, dot
    before = len(ms.list_regions(ws, "proj"))

    erased = ms.apply_mask_op(
        ws, "proj", dot["id"], "brush",
        {"points": [[10, 4], [12, 4]], "radius": 5, "erase": True})
    _assert_error(erased, "E_INVALID_REGION")
    assert len(ms.list_regions(ws, "proj")) == before

    _assert_error(
        ms.apply_mask_op(ws, "proj", dot["id"], "bogus", {}), "E_INVALID_REGION")
    _assert_error(
        ms.create_region(ws, "proj", "x", "bogus", {}), "E_INVALID_REGION")
    _assert_error(
        ms.apply_mask_op(ws, "proj", "nope", "grow", {"px": 1}), "E_NO_TARGET")
    _assert_error(
        ms.apply_mask_op(ws, "proj", dot["id"], "grow", {}), "E_INVALID_REGION")


def test_accept_and_revalidate_tools_with_affected(tmp_path):
    from sement.engine import Engine
    from sement.schema import Proposal

    ws = tmp_path / "ws"
    shirt_id = _setup_project(ws)

    engine = Engine(str(ws / "proj"))
    src = engine.manifest.regions[0]
    engine.manifest.proposals.append(Proposal(
        id="prop-hat", prompt="hat", label=None,
        character_id=src.character_id, scope="character", status="proposal",
        mask_blob=src.mask_blob, bbox=list(src.bbox),
        source_head_op=engine.manifest.head_op,
        source_sha256=engine.manifest.source.blob,
    ))
    engine.save()

    accepted = ms.accept_proposal(ws, "proj", "prop-hat", actor="alice")
    assert "error_code" not in accepted, accepted
    assert accepted["label"] == "hat" and accepted["status"] == "accepted"
    assert accepted["provenance"]["accepted_by"] == "alice"
    _assert_error(ms.accept_proposal(ws, "proj", "prop-hat"), "E_INVALID_REGION")

    engine = Engine(str(ws / "proj"))
    engine.get_region(shirt_id).stale = True
    engine.save()
    _assert_error(
        ms.preview_recolour(ws, "proj", {"region_id": shirt_id}, "#8B0000"),
        "E_STALE_PLAN")

    out = ms.revalidate_region(ws, "proj", shirt_id)
    assert "error_code" not in out, out
    assert out["id"] == shirt_id and out["stale"] is False

    preview = ms.preview_recolour(
        ws, "proj", {"region_id": shirt_id}, "#8B0000", feather_px=2.0)
    assert "error_code" not in preview, preview
    affected = preview["affected"]
    assert affected["requested_region_id"] == shirt_id
    assert affected["bbox"] == [16, 16, 48, 48]
    assert affected["affected_pixels"] > 0
    assert affected["grown_px"] == 2.0
    assert affected["outside_diff"]["max_absdiff"] == 0
    assert "holes_count" not in affected


def test_stdio_tools_list_smoke(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    try:
        out = _stdio_smoke(ws)
    except ImportError as exc:  # SDK client path unavailable in this environment
        pytest.skip(f"stdio MCP client smoke unavailable: {exc}")
    assert set(out["tools"]) == EXPECTED_TOOLS
    caps = out["caps"]["capabilities"]
    assert {c["id"]: c["status"] for c in caps}["grounding-sam"] == "missing_weights"

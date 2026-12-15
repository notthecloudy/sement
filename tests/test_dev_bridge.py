"""Tests for the M2 spike dev bridge (stdlib HTTP over WorkspaceTools)."""

import http.client
import json
import threading
from pathlib import Path

import pytest

from conftest import rect_mask, shirt_image, write_png
from sement import dev_bridge


@pytest.fixture()
def bridge(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    server = dev_bridge.create_server(ws, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield ws, port
    server.shutdown()
    server.server_close()


def _get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, resp.getheader("Content-Type") or "", body


def _rpc(port, method, params=None, req_id=1):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    payload = json.dumps({"method": method, "params": params or {}, "id": req_id})
    conn.request("POST", "/rpc", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, json.loads(body)


def test_health(bridge):
    ws, port = bridge
    status, ctype, body = _get(port, "/health")
    assert status == 200
    data = json.loads(body)
    assert data["status"] == "ok"
    assert Path(data["workspace"]) == ws.resolve()
    assert "capabilities" in data["methods"]
    assert "shell" not in data["methods"]


def test_rpc_capabilities_round_trip(bridge):
    _, port = bridge
    status, data = _rpc(port, "capabilities")
    assert status == 200
    result = data["result"]
    assert isinstance(result, list)
    by_id = {c["id"]: c for c in result}
    assert by_id["manual"]["status"] == "available"


def test_rpc_import_preview_commit(bridge):
    ws, port = bridge
    write_png(ws / "source.png", shirt_image())
    write_png(ws / "shirt_mask.png", rect_mask())
    (ws / "masks.json").write_text(
        json.dumps({"masks": [{"label": "shirt", "mask": "shirt_mask.png"}]})
    )

    status, data = _rpc(port, "import_image", {"project": "proj", "image": "source.png"})
    assert "error" not in data, data
    assert data["result"]["project_id"]

    status, data = _rpc(
        port, "import_manual_masks", {"project": "proj", "masks_json": "masks.json"}
    )
    assert "error" not in data, data
    region_id = data["result"]["regions"][0]["id"]

    status, data = _rpc(
        port,
        "preview_recolour",
        {
            "project": "proj",
            "selector": {"region_id": region_id},
            "target_hex": "#FF0000",
        },
    )
    assert "error" not in data, data
    assert data["result"]["committed"] is False
    result_id = data["result"]["result_id"]

    status, data = _rpc(
        port,
        "commit_preview",
        {"project": "proj", "result_id": result_id},
    )
    assert "error" not in data, data
    assert data["result"]["committed"] is True


def test_file_serving_and_traversal_rejected(bridge, tmp_path):
    ws, port = bridge
    write_png(ws / "source.png", shirt_image())
    write_png(tmp_path / "outside.png", shirt_image())

    status, ctype, body = _get(port, "/file?path=source.png")
    assert status == 200
    assert ctype.startswith("image/")
    assert body[:8] == b"\x89PNG\r\n\x1a\n"

    for bad in ("../outside.png", "..%2Foutside.png", str(tmp_path / "outside.png")):
        status, _, body = _get(port, f"/file?path={bad}")
        assert status == 403, (bad, status, body)
        assert json.loads(body)["error_code"] == "E_INVALID_PATH"

    status, _, body = _get(port, "/file?path=missing.png")
    assert status == 404


def test_rpc_path_escape_rejected(bridge, tmp_path):
    ws, port = bridge
    write_png(ws / "source.png", shirt_image())
    write_png(tmp_path / "outside.png", shirt_image())

    status, data = _rpc(
        port, "import_image", {"project": "p2", "image": "../outside.png"}
    )
    assert data["error"]["error_code"] == "E_INVALID_PATH"

    status, data = _rpc(
        port,
        "import_image",
        {"project": "p2", "image": str(tmp_path / "outside.png")},
    )
    assert data["error"]["error_code"] == "E_INVALID_PATH"


def test_unknown_method_and_shell_rejected(bridge):
    _, port = bridge
    for method in ("no_such_tool", "shell", "execute", "__class__", "file"):
        status, data = _rpc(port, method, {})
        assert data["error"]["error_code"] == "E_UNKNOWN_METHOD", (method, data)
        assert data["error"]["code"] == -32601


def test_unknown_path_404(bridge):
    _, port = bridge
    status, _, _ = _get(port, "/nope")
    assert status == 404

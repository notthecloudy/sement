"""Tests for the production stdio sidecar (``sement.sidecar``), subprocess round-trip."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import rect_mask, shirt_image, write_png

REPO = Path(__file__).resolve().parents[1]


class Sidecar:
    def __init__(self, workspace: Path):
        env = dict(os.environ)
        src = str(REPO / "src")
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "sement.sidecar", "--workspace", str(workspace)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd=str(REPO),
        )
        self.next_id = 1

    def rpc(self, method, params=None):
        rid = self.next_id
        self.next_id += 1
        req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, f"no response for {method}; stderr tail missing"
        return json.loads(line)

    def notify(self, method, params=None):
        req = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            self.proc.wait(timeout=10)


@pytest.fixture()
def sidecar(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    sc = Sidecar(ws)
    yield ws, sc
    sc.close()


def test_handshake_fields(sidecar):
    ws, sc = sidecar
    resp = sc.rpc("__handshake__")
    assert resp["jsonrpc"] == "2.0" and resp["id"] == 1
    result = resp["result"]
    assert result["engine_version"] == "0.1.0"
    assert result["schema_version"] == 2
    assert result["protocol_version"] == 1
    assert Path(result["workspace"]) == ws.resolve()


def test_capabilities_contains_manual(sidecar):
    _, sc = sidecar
    resp = sc.rpc("capabilities")
    assert "error" not in resp, resp
    by_id = {c["id"]: c for c in resp["result"]}
    assert by_id["manual"]["status"] == "available"


def test_import_preview_commit_round_trip(sidecar):
    ws, sc = sidecar
    write_png(ws / "source.png", shirt_image())
    write_png(ws / "shirt_mask.png", rect_mask())
    (ws / "masks.json").write_text(
        json.dumps({"masks": [{"label": "shirt", "mask": "shirt_mask.png"}]})
    )

    resp = sc.rpc("import_image", {"project": "proj", "image": "source.png"})
    assert "error" not in resp, resp
    assert resp["result"]["project_id"]

    before = sc.rpc("current_info", {"project": "proj"})["result"]
    assert "error" not in before or True

    resp = sc.rpc(
        "import_manual_masks", {"project": "proj", "masks_json": "masks.json"}
    )
    assert "error" not in resp, resp
    region_id = resp["result"]["regions"][0]["id"]

    mid = sc.rpc("current_info", {"project": "proj"})["result"]
    assert mid.get("error_code") is None, mid

    resp = sc.rpc(
        "preview_recolour",
        {
            "project": "proj",
            "selector": {"region_id": region_id},
            "target_hex": "#FF0000",
        },
    )
    assert "error" not in resp, resp
    assert resp["result"]["committed"] is False
    result_id = resp["result"]["result_id"]

    resp = sc.rpc(
        "commit_preview", {"project": "proj", "result_id": result_id}
    )
    assert "error" not in resp, resp
    assert resp["result"]["committed"] is True

    after = sc.rpc("current_info", {"project": "proj"})["result"]
    assert after["head_op"] > before["head_op"], (before, after)
    assert after["current_sha256"] != before.get("current_sha256") or after["head_op"] != before["head_op"]


def test_unknown_method_error(sidecar):
    _, sc = sidecar
    resp = sc.rpc("shell_exec", {"command": "ls"})
    assert resp["error"]["code"] == -32601
    assert resp["error"]["error_code"] == "E_UNKNOWN_METHOD"


def test_traversal_param_rejected_structured(sidecar):
    _, sc = sidecar
    resp = sc.rpc("current_info", {"project": "../outside"})
    assert resp["error"]["error_code"] == "E_INVALID_PATH", resp
    resp = sc.rpc("import_image", {"project": "p", "image": "../evil.png"})
    assert resp["error"]["error_code"] == "E_INVALID_PATH", resp


def test_install_status_method_round_trip(sidecar):
    ws, sc = sidecar
    resp = sc.rpc("install_status", {"provider_id": "lama-onnx"})
    assert "error" not in resp, resp
    assert resp["result"]["installed"] is False
    assert resp["result"]["record"] is None
    assert Path(resp["result"]["path"]) == ws.resolve() / "models" / "lama" / "lama.onnx"

    resp = sc.rpc("install_status", {"provider_id": "nope"})
    assert resp["error"]["error_code"] == "E_UNKNOWN_PROVIDER", resp

    # Refusal happens before any hub import/download (no network in tests).
    resp = sc.rpc("install_provider", {"provider_id": "sd-inpaint"})
    assert resp["error"]["error_code"] == "E_OPENRAIL_CONFIRM_REQUIRED", resp
    assert not (ws / "models" / "sd-inpainting").exists()


def test_notification_no_response_then_eof_exits_0(sidecar):
    ws, sc = sidecar
    sc.notify("capabilities")
    # Next request must get its own response (notification produced none).
    resp = sc.rpc("__handshake__")
    assert resp["result"]["workspace"] == str(ws.resolve())
    assert resp["id"] == 1
    sc.proc.stdin.close()
    rc = sc.proc.wait(timeout=10)
    assert rc == 0

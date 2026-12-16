"""Tests for the M2 spike dev bridge (stdlib HTTP over WorkspaceTools)."""

import base64
import hashlib
import http.client
import json
import threading
from pathlib import Path

import pytest

import sement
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


# --- /upload + CORS gap lane ---


def _request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, hdrs, data


def _upload(port, name, raw_bytes, headers=None):
    payload = json.dumps(
        {"name": name, "data_base64": base64.b64encode(raw_bytes).decode()}
    )
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    status, resp_hdrs, body = _request(port, "POST", "/upload", payload, hdrs)
    return status, resp_hdrs, json.loads(body)


def _png_bytes(arr=None):
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.png"
        write_png(p, shirt_image() if arr is None else arr)
        return p.read_bytes()


def test_upload_import_current_info_flow(bridge):
    ws, port = bridge
    raw = _png_bytes()
    status, _, data = _upload(port, "pic.png", raw, {"Origin": "http://localhost:5173"})
    assert status == 200, data
    assert data["path"] == "uploads/pic.png"
    assert data["sha256"] == hashlib.sha256(raw).hexdigest()
    assert data["size"] == len(raw)
    assert (ws / "uploads" / "pic.png").read_bytes() == raw

    status, data = _rpc(
        port, "import_image", {"project": "proj", "image": "uploads/pic.png"}
    )
    assert "error" not in data, data
    status, data = _rpc(port, "current_info", {"project": "proj"})
    assert "error" not in data, data
    assert (data["result"]["width"], data["result"]["height"]) == (64, 64)


def test_upload_oversized_rejected(bridge, monkeypatch):
    ws, port = bridge
    monkeypatch.setattr(dev_bridge, "UPLOAD_MAX_BYTES", 16)
    status, _, data = _upload(port, "big.png", _png_bytes())
    assert status == 413, data
    assert data["error"]["error_code"] == "E_UPLOAD_TOO_LARGE"
    assert not (ws / "uploads" / "big.png").exists()


def test_upload_invalid_env_cap_rejected(bridge, monkeypatch):
    _, port = bridge
    monkeypatch.setenv(dev_bridge.UPLOAD_MAX_ENV, "not-a-number")
    status, _, data = _upload(port, "pic.png", _png_bytes())
    assert status == 400, data
    assert data["error"]["error_code"] == "E_INVALID_UPLOAD"


def test_upload_traversal_name_rejected(bridge, tmp_path):
    ws, port = bridge
    for bad in ("../evil.png", "sub/evil.png", "..\\evil.png", ".", ".."):
        status, _, data = _upload(port, bad, _png_bytes())
        assert status == 400, (bad, data)
        assert data["error"]["error_code"] == "E_INVALID_PATH"
    assert not (tmp_path / "evil.png").exists()
    assert not (ws / "evil.png").exists()
    assert not (ws / "uploads" / "evil.png").exists()


def test_upload_bad_extension_and_base64_rejected(bridge):
    _, port = bridge
    status, _, data = _upload(port, "evil.exe", _png_bytes())
    assert status == 400, data
    assert data["error"]["error_code"] == "E_UNSUPPORTED_TYPE"

    payload = json.dumps({"name": "x.png", "data_base64": "!!not-base64!!"})
    status, _, body = _request(
        port, "POST", "/upload", payload, {"Content-Type": "application/json"}
    )
    assert status == 400
    assert json.loads(body)["error"]["error_code"] == "E_INVALID_UPLOAD"


def test_upload_idempotent_and_collision_suffix(bridge):
    ws, port = bridge
    raw1 = _png_bytes()
    other = shirt_image()
    other[:] = (10, 200, 10)
    raw2 = _png_bytes(other)

    s1, _, d1 = _upload(port, "a.png", raw1)
    s2, _, d2 = _upload(port, "a.png", raw1)
    assert (s1, s2) == (200, 200)
    assert d1["path"] == d2["path"] == "uploads/a.png"

    s3, _, d3 = _upload(port, "a.png", raw2)
    assert s3 == 200
    assert d3["path"] == "uploads/a-1.png"
    assert (ws / "uploads" / "a.png").read_bytes() == raw1
    assert (ws / "uploads" / "a-1.png").read_bytes() == raw2

    # Re-uploading either content reuses its existing path.
    _, _, d4 = _upload(port, "a.png", raw2)
    assert d4["path"] == "uploads/a-1.png"
    _, _, d5 = _upload(port, "a.png", raw1)
    assert d5["path"] == "uploads/a.png"


def test_health_enriched_fields(bridge):
    ws, port = bridge
    status, _, body = _get(port, "/health")
    assert status == 200
    data = json.loads(body)
    assert data["status"] == "ok"
    assert data["engine_version"] == sement.__version__
    assert data["schema_version"] == 2
    assert Path(data["workspace"]) == ws.resolve()


def test_cors_localhost_reflected_and_preflight(bridge):
    _, port = bridge
    for origin in ("http://localhost:5173", "http://127.0.0.1:9999"):
        status, hdrs, _ = _request(port, "GET", "/health", headers={"Origin": origin})
        assert status == 200
        assert hdrs.get("access-control-allow-origin") == origin
        assert "origin" in hdrs.get("vary", "").lower()

    status, hdrs, _ = _request(
        port,
        "OPTIONS",
        "/upload",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert status == 204
    assert hdrs.get("access-control-allow-origin") == "http://localhost:5173"
    assert "POST" in hdrs.get("access-control-allow-methods", "")
    assert "GET" in hdrs.get("access-control-allow-methods", "")
    assert "OPTIONS" in hdrs.get("access-control-allow-methods", "")
    assert "content-type" in hdrs.get("access-control-allow-headers", "").lower()


def test_cors_non_localhost_not_reflected(bridge):
    _, port = bridge
    origin = "https://evil.example.com"
    status, hdrs, _ = _request(port, "GET", "/health", headers={"Origin": origin})
    assert status == 200
    assert "access-control-allow-origin" not in hdrs

    status, hdrs, _ = _request(
        port, "OPTIONS", "/upload", headers={"Origin": origin}
    )
    assert status == 204
    assert "access-control-allow-origin" not in hdrs


def test_upload_case_insensitive_extension(bridge):
    ws, port = bridge
    status, _, data = _upload(port, "Photo.PNG", _png_bytes())
    assert status == 200, data
    assert data["path"] == "uploads/Photo.PNG"
    assert (ws / "uploads" / "Photo.PNG").is_file()


# --- /install lane (R7 provider install, fakes only) ---


class _FakeHubDownloader:
    def __init__(self, file_bytes=b"fake-lama"):
        self.file_bytes = file_bytes
        self.calls = []

    def hf_hub_download(self, repo_id, filename, revision, local_dir):
        self.calls.append(("hf_hub_download", repo_id, filename, revision))
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.file_bytes)
        return str(dest)

    def snapshot_download(self, repo_id, revision, local_dir):
        self.calls.append(("snapshot_download", repo_id, revision))
        base = Path(local_dir)
        base.mkdir(parents=True, exist_ok=True)
        (base / "model_index.json").write_text("{}")
        return str(base)


def test_install_lama_round_trip_and_status(bridge, monkeypatch):
    from sement import installer

    ws, port = bridge
    fake = _FakeHubDownloader()
    monkeypatch.setattr(installer, "DEFAULT_DOWNLOADER", fake)

    payload = json.dumps({"provider_id": "lama-onnx"})
    status, _, body = _request(
        port, "POST", "/install", payload, {"Content-Type": "application/json"}
    )
    assert status == 200, body
    data = json.loads(body)
    assert data["provider_id"] == "lama-onnx"
    assert data["files"][0]["name"] == "lama/lama.onnx"
    assert data["files"][0]["sha256"] == hashlib.sha256(b"fake-lama").hexdigest()
    record = json.loads((ws / "models" / "lama" / "install-record.json").read_text())
    assert record["files"] == data["files"]

    status, _, body = _request(port, "GET", "/install/status?provider=lama-onnx")
    assert status == 200, body
    data = json.loads(body)
    assert data["installed"] is True
    assert data["record"]["provider_id"] == "lama-onnx"
    assert Path(data["path"]) == ws.resolve() / "models" / "lama" / "lama.onnx"

    # RPC surface (same installer methods the web client calls).
    status, data = _rpc(port, "install_status", {"provider_id": "lama-onnx"})
    assert status == 200 and data["result"]["installed"] is True

    # sd-inpaint without OpenRAIL confirmation: coded refusal, no download.
    payload = json.dumps({"provider_id": "sd-inpaint"})
    status, _, body = _request(
        port, "POST", "/install", payload, {"Content-Type": "application/json"}
    )
    assert status == 400, body
    assert json.loads(body)["error"]["error_code"] == "E_OPENRAIL_CONFIRM_REQUIRED"
    assert [c for c in fake.calls if c[0] == "snapshot_download"] == []

    status, _, body = _request(port, "GET", "/install/status?provider=sd-inpaint")
    assert status == 200
    assert json.loads(body)["installed"] is False

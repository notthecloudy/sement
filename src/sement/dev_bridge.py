"""Dev-only HTTP bridge for the desktop spike (stdlib only).

Spike lane M2: serves the engine's public ``WorkspaceTools`` over
127.0.0.1 HTTP so a Tauri/WebKitGTK frontend can be exercised against
the real engine without the MCP SDK or a packaged sidecar.

Endpoints
---------
- ``GET /health`` -> ``{"status": "ok", "engine_version": ...,
  "schema_version": 2, "workspace": ..., "methods": [...]}``
- ``POST /rpc`` with ``{"method": str, "params": object, "id": ...}``
  dispatching to the whitelisted ``WorkspaceTools`` methods only.
  Replies are JSON-RPC 2.0 shaped: ``{"jsonrpc": "2.0", "id": ...,
  "result": ...}`` or ``{"error": {"code", "error_code", "message"}}``.
  A tool returning an ``{"error_code": ...}`` dict is surfaced as the
  JSON-RPC error (error_code preserved verbatim).
- ``POST /upload`` with ``{"name": str, "data_base64": str}`` writing an
  image under ``<workspace>/uploads/``; replies
  ``{"path": "uploads/<name>", "sha256": ..., "size": ...}``. Errors use
  the same nested ``{"error": {"code", "error_code", "message"}}`` shape.
- ``GET /file?path=<workspace-relative>`` confined file serving.
- ``POST /install`` with ``{"provider_id": str, "confirm_openrail": bool}``
  -> pinned, hash-verified model install under ``<workspace>/models``
  (synchronous; downloads can take minutes — the threaded server keeps
  serving other requests). Errors use the nested upload error shape.
- ``GET /install/status?provider=<provider_id>`` -> ``{installed, record,
  path}`` for that provider under ``<workspace>/models``.
- ``POST /rpc`` also accepts the synthetic ``install_provider`` /
  ``install_status`` methods (same installer, transports only — not MCP),
  so the web client works identically over this bridge and the sidecar.

CORS: the server binds 127.0.0.1 only. ``Access-Control-Allow-Origin``
is reflected only when the request ``Origin`` host is ``localhost`` or
``127.0.0.1`` (any port); all responses carry ``Vary: Origin``.
``OPTIONS`` preflight replies 204 for local origins.

There is deliberately no shell execution and no generic-filesystem RPC:
only the ``WorkspaceTools`` public methods are callable, and every
path goes through the engine's own workspace confinement.

Launch: ``python -m sement.dev_bridge --workspace <DIR> [--port 8765]``
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__ as _PACKAGE_VERSION
from . import installer
from .mcp_server import WorkspaceTools, _inside, _ws
from .schema import ProviderFailedError

__all__ = [
    "ENGINE_VERSION",
    "INSTALL_METHODS",
    "METHODS",
    "SCHEMA_VERSION",
    "UPLOAD_EXTENSIONS",
    "UPLOAD_MAX_BYTES",
    "UPLOAD_MAX_ENV",
    "UploadError",
    "create_server",
    "dispatch",
    "handle_upload",
    "main",
]

#: Reported by GET /health. Mirrors sement.__version__ (pyproject).
ENGINE_VERSION = _PACKAGE_VERSION
#: Mirrors schema.ProjectManifest.schema_version default.
SCHEMA_VERSION = 2

#: Default decoded-size cap for POST /upload (25 MiB).
UPLOAD_MAX_BYTES = 25 * 1024 * 1024
#: Env var overriding UPLOAD_MAX_BYTES when set (invalid value -> 400).
UPLOAD_MAX_ENV = "SEMENT_BRIDGE_MAX_UPLOAD_BYTES"
#: Image extensions accepted by POST /upload (case-insensitive).
UPLOAD_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})

#: Whitelist: WorkspaceTools public tool methods only (no shell, no fs).
METHODS = (
    "capabilities",
    "inspect_project",
    "history",
    "import_image",
    "import_manual_masks",
    "analyse",
    "preview_recolour",
    "preview_warp",
    "preview_fill",
    "commit_preview",
    "discard_preview",
    "undo",
    "redo",
    "export_image",
    "current_info",
    "accept_proposal",
    "revalidate_region",
    "list_regions",
    "create_region",
    "apply_mask_op",
    "rename_region",
    "delete_region",
    "duplicate_region",
    "set_region_visible",
    # Synthetic installer methods (transports only, not MCP/WorkspaceTools):
    # dispatched to sement.installer under <workspace>/models, mirroring
    # the sidecar's __handshake__-style synthetic dispatch.
    "install_provider",
    "install_status",
)

INSTALL_METHODS = ("install_provider", "install_status")


class RpcError(Exception):
    def __init__(self, code: int, error_code: str, message: str):
        super().__init__(message)
        self.code = code
        self.error_code = error_code
        self.message = message


def _clean_coded_message(exc: ProviderFailedError) -> str:
    text = str(exc)
    prefix = f"{exc.code}: "
    return text[len(prefix):] if text.startswith(prefix) else text


def _dispatch_install(workspace: Path, method: str, params: dict[str, Any]) -> Any:
    """Run one synthetic installer method under ``<workspace>/models``."""
    provider_id = params.get("provider_id") or params.get("provider")
    if not isinstance(provider_id, str) or not provider_id:
        raise RpcError(-32602, "E_INVALID_PARAMS", "provider_id required")
    models_dir = Path(workspace) / "models"
    try:
        if method == "install_provider":
            return installer.install_provider(
                provider_id,
                models_dir,
                confirm_openrail=bool(params.get("confirm_openrail", False)),
            )
        return installer.install_status(provider_id, models_dir)
    except ProviderFailedError as exc:
        raise RpcError(-32000, exc.code, _clean_coded_message(exc)) from exc


def dispatch(tools: WorkspaceTools, method: Any, params: Any) -> Any:
    """Call one whitelisted WorkspaceTools method; raise RpcError on misuse."""
    if not isinstance(method, str) or method not in METHODS:
        raise RpcError(-32601, "E_UNKNOWN_METHOD", f"unknown method: {method!r}")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise RpcError(-32602, "E_INVALID_PARAMS", "params must be an object")
    if method in INSTALL_METHODS:
        return _dispatch_install(Path(tools.workspace), method, params)
    fn = getattr(tools, method)
    try:
        return fn(**params)
    except TypeError as exc:
        raise RpcError(-32602, "E_INVALID_PARAMS", str(exc)) from exc


def _result_envelope(req_id: Any, result: Any) -> dict[str, Any]:
    if isinstance(result, dict) and result.get("error_code"):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32000,
                "error_code": result["error_code"],
                "message": result.get("message", ""),
            },
        }
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error_envelope(req_id: Any, exc: RpcError) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {
            "code": exc.code,
            "error_code": exc.error_code,
            "message": exc.message,
        },
    }


def _serve_file(workspace: Path, raw_path: str) -> tuple[int, bytes, str]:
    try:
        cand = _inside(workspace, raw_path, "path")
    except Exception as exc:  # _ToolError carries code/message attrs
        code = getattr(exc, "code", "E_INVALID_PATH")
        body = json.dumps({"error_code": code, "message": str(exc)}).encode()
        return 403, body, "application/json"
    if not cand.is_file():
        body = json.dumps(
            {"error_code": "E_NO_TARGET", "message": f"file not found: {raw_path!r}"}
        ).encode()
        return 404, body, "application/json"
    ctype = mimetypes.guess_type(cand.name)[0] or "application/octet-stream"
    return 200, cand.read_bytes(), ctype


class UploadError(Exception):
    def __init__(self, status: int, error_code: str, message: str):
        super().__init__(message)
        self.status = status
        self.error_code = error_code
        self.message = message


def _upload_error_body(exc: UploadError) -> dict[str, Any]:
    # Same nested shape as the RPC error envelope: code mirrors error_code.
    return {"error": {"code": exc.error_code, "error_code": exc.error_code, "message": exc.message}}


def _max_upload_bytes() -> int:
    raw = os.environ.get(UPLOAD_MAX_ENV)
    if raw is None:
        return UPLOAD_MAX_BYTES
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise UploadError(
            400, "E_INVALID_UPLOAD", f"{UPLOAD_MAX_ENV} is not an integer: {raw!r}"
        ) from exc
    if value < 0:
        raise UploadError(400, "E_INVALID_UPLOAD", f"{UPLOAD_MAX_ENV} must be >= 0: {raw!r}")
    return value


def _upload_name(name: Any) -> str:
    """Validate (never silently rename) an upload file name."""
    if not isinstance(name, str) or not name.strip():
        raise UploadError(400, "E_INVALID_PATH", "name required")
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise UploadError(400, "E_INVALID_PATH", f"name contains control characters: {name!r}")
    if "/" in name or "\\" in name:
        raise UploadError(400, "E_INVALID_PATH", f"name must be a plain file name: {name!r}")
    p = Path(name)
    if p.name != name or name in (".", "..") or p.stem in ("", ".", ".."):
        raise UploadError(400, "E_INVALID_PATH", f"name must be a plain file name: {name!r}")
    if p.suffix.lower() not in UPLOAD_EXTENSIONS:
        raise UploadError(
            400,
            "E_UNSUPPORTED_TYPE",
            f"unsupported extension {p.suffix!r}; allowed: {sorted(UPLOAD_EXTENSIONS)}",
        )
    return name


def handle_upload(workspace: Path, payload: Any) -> dict[str, Any]:
    """Validate + store one base64 upload under <workspace>/uploads/.

    Idempotent on identical content (same sha256 reuses the path);
    different content under the same name gets ``-1``, ``-2``, ...
    suffixes before the extension. Raises UploadError on any misuse.
    """
    if not isinstance(payload, dict):
        raise UploadError(400, "E_INVALID_UPLOAD", "request body must be an object")
    name = _upload_name(payload.get("name"))
    data_b64 = payload.get("data_base64")
    if not isinstance(data_b64, str):
        raise UploadError(400, "E_INVALID_UPLOAD", "data_base64 required")
    try:
        data = base64.b64decode(data_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise UploadError(400, "E_INVALID_UPLOAD", f"invalid base64: {exc}") from exc
    cap = _max_upload_bytes()
    if len(data) > cap:
        raise UploadError(
            413, "E_UPLOAD_TOO_LARGE", f"upload is {len(data)} bytes; limit is {cap}"
        )
    digest = hashlib.sha256(data).hexdigest()
    ws = Path(workspace).resolve()
    uploads_dir = ws / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    stem, suffix = Path(name).stem, Path(name).suffix
    candidate = uploads_dir / name
    counter = 0
    while True:
        resolved = candidate.resolve()
        if resolved != ws and ws not in resolved.parents:
            raise UploadError(403, "E_INVALID_PATH", f"upload escapes workspace: {name!r}")
        if not candidate.exists():
            candidate.write_bytes(data)
            break
        if hashlib.sha256(candidate.read_bytes()).hexdigest() == digest:
            break  # identical content already stored: reuse path
        counter += 1
        candidate = uploads_dir / f"{stem}-{counter}{suffix}"
    return {"path": f"uploads/{candidate.name}", "sha256": digest, "size": len(data)}


def make_handler(workspace: Path):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "sement-dev-bridge/0"

        def log_message(self, fmt: str, *args: Any) -> None:  # keep logs quiet
            pass

        def _cors_origin(self) -> str | None:
            """Reflect Origin only for loopback hosts (localhost/127.0.0.1)."""
            origin = self.headers.get("Origin") or ""
            parsed = urlparse(origin)
            if parsed.scheme in ("http", "https") and parsed.hostname in ("localhost", "127.0.0.1"):
                return origin
            return None

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Vary", "Origin")
            acao = self._cors_origin()
            if acao:
                self.send_header("Access-Control-Allow-Origin", acao)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.send_header("Vary", "Origin")
            acao = self._cors_origin()
            if acao:
                self.send_header("Access-Control-Allow-Origin", acao)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def _send_json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine_version": ENGINE_VERSION,
                        "schema_version": SCHEMA_VERSION,
                        "workspace": str(workspace),
                        "methods": list(METHODS),
                    },
                )
                return
            if parsed.path == "/file":
                qs = parse_qs(parsed.query)
                raw = (qs.get("path") or [""])[0]
                if not raw:
                    self._send_json(
                        400,
                        {"error_code": "E_INVALID_PATH", "message": "path required"},
                    )
                    return
                status, body, ctype = _serve_file(workspace, raw)
                self._send(status, body, ctype)
                return
            if parsed.path == "/install/status":
                qs = parse_qs(parsed.query)
                provider = (qs.get("provider") or qs.get("provider_id") or [""])[0]
                if not provider:
                    err = UploadError(400, "E_INVALID_PARAMS", "provider query parameter required")
                    self._send_json(400, _upload_error_body(err))
                    return
                try:
                    result = installer.install_status(provider, Path(workspace) / "models")
                except ProviderFailedError as exc:
                    err = UploadError(400, exc.code, _clean_coded_message(exc))
                    self._send_json(400, _upload_error_body(err))
                    return
                except Exception as exc:  # never leak a trace to the client
                    err = UploadError(500, "E_ERROR", str(exc) or exc.__class__.__name__)
                    self._send_json(500, _upload_error_body(err))
                    return
                self._send_json(200, result)
                return
            self._send_json(
                404, {"error_code": "E_NO_TARGET", "message": f"unknown path: {parsed.path}"}
            )

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/upload":
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw.decode() or "{}")
                except (ValueError, UnicodeDecodeError) as exc:
                    err = UploadError(400, "E_INVALID_UPLOAD", f"invalid JSON: {exc}")
                    self._send_json(400, _upload_error_body(err))
                    return
                try:
                    result = handle_upload(workspace, payload)
                except UploadError as exc:
                    self._send_json(exc.status, _upload_error_body(exc))
                    return
                except Exception as exc:  # never leak a trace to the client
                    err = UploadError(500, "E_ERROR", str(exc) or exc.__class__.__name__)
                    self._send_json(500, _upload_error_body(err))
                    return
                self._send_json(200, result)
                return
            if parsed.path == "/install":
                # Synchronous pinned download (can take minutes); the
                # ThreadingHTTPServer keeps serving other requests meanwhile.
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw.decode() or "{}")
                except (ValueError, UnicodeDecodeError) as exc:
                    err = UploadError(400, "E_INVALID_UPLOAD", f"invalid JSON: {exc}")
                    self._send_json(400, _upload_error_body(err))
                    return
                if not isinstance(payload, dict):
                    err = UploadError(400, "E_INVALID_PARAMS", "request body must be an object")
                    self._send_json(400, _upload_error_body(err))
                    return
                try:
                    result = _dispatch_install(
                        Path(workspace), "install_provider", payload
                    )
                except RpcError as exc:
                    err = UploadError(400, exc.error_code, str(exc))
                    self._send_json(400, _upload_error_body(err))
                    return
                except Exception as exc:  # never leak a trace to the client
                    err = UploadError(500, "E_ERROR", str(exc) or exc.__class__.__name__)
                    self._send_json(500, _upload_error_body(err))
                    return
                self._send_json(200, result)
                return
            if parsed.path != "/rpc":
                self._send_json(
                    404,
                    {"error_code": "E_NO_TARGET", "message": f"unknown path: {parsed.path}"},
                )
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                req = json.loads(raw.decode() or "{}")
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json(
                    400,
                    _error_envelope(
                        None, RpcError(-32700, "E_PARSE_ERROR", f"invalid JSON: {exc}")
                    ),
                )
                return
            if not isinstance(req, dict):
                self._send_json(
                    400,
                    _error_envelope(
                        None, RpcError(-32600, "E_INVALID_REQUEST", "request must be an object")
                    ),
                )
                return
            req_id = req.get("id")
            tools = WorkspaceTools(workspace)
            try:
                result = dispatch(tools, req.get("method"), req.get("params"))
            except RpcError as exc:
                self._send_json(200, _error_envelope(req_id, exc))
                return
            except Exception as exc:  # never leak a trace to the client
                self._send_json(
                    200,
                    _error_envelope(
                        req_id, RpcError(-32603, "E_ERROR", str(exc) or exc.__class__.__name__)
                    ),
                )
                return
            self._send_json(200, _result_envelope(req_id, result))

    return Handler


def create_server(
    workspace: str | Path, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    ws = _ws(workspace)
    if not ws.is_dir():
        raise FileNotFoundError(f"workspace not found: {workspace!r}")
    server = ThreadingHTTPServer((host, port), make_handler(ws))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sement-dev-bridge")
    parser.add_argument("--workspace", required=True, help="workspace directory (all paths confined to it)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    server = create_server(args.workspace, host=args.host, port=args.port)
    print(f"dev_bridge listening on http://{args.host}:{args.port} workspace={args.workspace}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Dev-only HTTP bridge for the desktop spike (stdlib only).

Spike lane M2: serves the engine's public ``WorkspaceTools`` over
127.0.0.1 HTTP so a Tauri/WebKitGTK frontend can be exercised against
the real engine without the MCP SDK or a packaged sidecar.

Endpoints
---------
- ``GET /health`` -> ``{"status": "ok", "workspace": ..., "methods": [...]}``
- ``POST /rpc`` with ``{"method": str, "params": object, "id": ...}``
  dispatching to the whitelisted ``WorkspaceTools`` methods only.
  Replies are JSON-RPC 2.0 shaped: ``{"jsonrpc": "2.0", "id": ...,
  "result": ...}`` or ``{"error": {"code", "error_code", "message"}}``.
  A tool returning an ``{"error_code": ...}`` dict is surfaced as the
  JSON-RPC error (error_code preserved verbatim).
- ``GET /file?path=<workspace-relative>`` confined file serving.

There is deliberately no shell execution and no generic-filesystem RPC:
only the ``WorkspaceTools`` public methods are callable, and every
path goes through the engine's own workspace confinement.

Launch: ``python -m sement.dev_bridge --workspace <DIR> [--port 8765]``
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .mcp_server import WorkspaceTools, _inside, _ws

__all__ = [
    "METHODS",
    "create_server",
    "dispatch",
    "main",
]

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
)


class RpcError(Exception):
    def __init__(self, code: int, error_code: str, message: str):
        super().__init__(message)
        self.code = code
        self.error_code = error_code
        self.message = message


def dispatch(tools: WorkspaceTools, method: Any, params: Any) -> Any:
    """Call one whitelisted WorkspaceTools method; raise RpcError on misuse."""
    if not isinstance(method, str) or method not in METHODS:
        raise RpcError(-32601, "E_UNKNOWN_METHOD", f"unknown method: {method!r}")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise RpcError(-32602, "E_INVALID_PARAMS", "params must be an object")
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


def make_handler(workspace: Path):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "sement-dev-bridge/0"

        def log_message(self, fmt: str, *args: Any) -> None:  # keep logs quiet
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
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
            self._send_json(
                404, {"error_code": "E_NO_TARGET", "message": f"unknown path: {parsed.path}"}
            )

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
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

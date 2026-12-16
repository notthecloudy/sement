"""Production stdio sidecar for the Tauri desktop shell (M2).

Newline-delimited JSON-RPC 2.0 over stdin/stdout, spoken by the Rust
supervisor in ``apps/desktop`` (ADR-0008). Dispatches the same
whitelisted ``WorkspaceTools`` methods as ``sement.dev_bridge`` plus
the synthetic installer methods ``install_provider``/``install_status``
(``sement.installer`` under ``<workspace>/models``; transports only, not
MCP) and a synthetic ``__handshake__``; nothing else is callable (no
shell, no generic filesystem). stdout carries protocol frames ONLY —
all log output goes to stderr. Clean shutdown on stdin EOF.

Launch: ``python -m sement.sidecar --workspace <DIR>``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import installer
from .mcp_server import WorkspaceTools
from .schema import ProviderFailedError

__all__ = ["INSTALL_METHODS", "METHODS", "dispatch", "handshake", "main", "serve"]

#: Whitelist: WorkspaceTools public tool methods only (mirrors dev_bridge).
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
    # Synthetic installer methods (transports only, not MCP/WorkspaceTools).
    "install_provider",
    "install_status",
)

INSTALL_METHODS = ("install_provider", "install_status")

SCHEMA_VERSION = 2
PROTOCOL_VERSION = 1


class _RpcError(Exception):
    def __init__(self, code: int, error_code: str, message: str):
        super().__init__(message)
        self.code = code
        self.error_code = error_code
        self.message = message


def _engine_version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except Exception:
        pass
    try:
        from importlib.metadata import version

        return version("sement")
    except Exception:
        return "unknown"


def handshake(workspace: str | Path) -> dict[str, Any]:
    return {
        "engine_version": _engine_version(),
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "workspace": str(Path(workspace).expanduser().resolve()),
    }


def _dispatch_install(workspace: Path, method: str, params: dict[str, Any]) -> Any:
    """Run one synthetic installer method under ``<workspace>/models``."""
    provider_id = params.get("provider_id") or params.get("provider")
    if not isinstance(provider_id, str) or not provider_id:
        raise _RpcError(-32602, "E_INVALID_PARAMS", "provider_id required")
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
        text = str(exc)
        prefix = f"{exc.code}: "
        message = text[len(prefix):] if text.startswith(prefix) else text
        raise _RpcError(-32000, exc.code, message) from exc


def dispatch(tools: WorkspaceTools, method: Any, params: Any) -> Any:
    """Call ``__handshake__``, an installer method, or one whitelisted method."""
    if method == "__handshake__":
        return handshake(tools.workspace)
    if not isinstance(method, str) or method not in METHODS:
        raise _RpcError(-32601, "E_UNKNOWN_METHOD", f"unknown method: {method!r}")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise _RpcError(-32602, "E_INVALID_PARAMS", "params must be an object")
    if method in INSTALL_METHODS:
        return _dispatch_install(Path(tools.workspace), method, params)
    fn = getattr(tools, method)
    try:
        return fn(**params)
    except TypeError as exc:
        raise _RpcError(-32602, "E_INVALID_PARAMS", str(exc)) from exc


def _error_frame(req_id: Any, code: int, error_code: str, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "error_code": error_code, "message": message},
    }


def _result_frame(req_id: Any, result: Any) -> dict[str, Any]:
    # WorkspaceTools report failures as {"error_code", "message"} dicts.
    if isinstance(result, dict) and result.get("error_code"):
        return _error_frame(
            req_id, -32000, str(result["error_code"]), str(result.get("message", ""))
        )
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def handle_line(tools: WorkspaceTools, line: str) -> dict[str, Any] | None:
    """One protocol line -> one response frame, or None for notifications."""
    line = line.strip()
    if not line:
        return None
    try:
        req = json.loads(line)
    except ValueError as exc:
        return _error_frame(None, -32700, "E_PARSE_ERROR", f"invalid JSON: {exc}")
    if not isinstance(req, dict):
        return _error_frame(None, -32600, "E_INVALID_REQUEST", "request must be an object")
    if "id" not in req:
        return None  # notification: ignore, no response (never executed)
    req_id = req.get("id")
    try:
        result = dispatch(tools, req.get("method"), req.get("params"))
    except _RpcError as exc:
        return _error_frame(req_id, exc.code, exc.error_code, exc.message)
    except Exception as exc:  # never leak a trace to the client
        code = getattr(exc, "error_code", None) or getattr(exc, "code", None) or "E_ERROR"
        return _error_frame(
            req_id, -32603, str(code), str(exc) or exc.__class__.__name__
        )
    return _result_frame(req_id, result)


def serve(workspace: str | Path) -> int:
    ws = Path(workspace).expanduser().resolve()
    ws.mkdir(parents=True, exist_ok=True)
    tools = WorkspaceTools(ws)
    print(f"sidecar ready workspace={ws}", file=sys.stderr, flush=True)
    out = sys.stdout
    for line in sys.stdin:
        try:
            resp = handle_line(tools, line)
        except Exception as exc:  # a bad frame must not kill the loop
            print(f"sidecar: frame error: {exc}", file=sys.stderr, flush=True)
            continue
        if resp is None:
            continue
        out.write(json.dumps(resp) + "\n")
        out.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sement-sidecar")
    parser.add_argument(
        "--workspace", required=True, help="workspace directory (all paths confined to it)"
    )
    args = parser.parse_args(argv)
    return serve(args.workspace)


if __name__ == "__main__":
    raise SystemExit(main())

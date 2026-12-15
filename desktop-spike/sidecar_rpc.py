"""Stdio newline JSON-RPC sidecar smoke harness (M2 spike, T4b).

Reads one JSON-RPC request per line on stdin, writes one response per
line on stdout. Dispatches to the same whitelisted WorkspaceTools
methods as ``sement.dev_bridge``. This is the protocol shape the
PyInstaller sidecar would speak (ADR-0008); it exists to measure
latency / restart behaviour, not as production code.

Usage: python sidecar_rpc.py --workspace <DIR>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sement.dev_bridge import METHODS, RpcError, dispatch  # noqa: E402
from sement.mcp_server import WorkspaceTools  # noqa: E402


def serve(workspace: str | Path) -> int:
    tools = WorkspaceTools(workspace)
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            result = dispatch(tools, req.get("method"), req.get("params"))
        except RpcError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": exc.code, "error_code": exc.error_code, "message": exc.message},
            }
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "error_code": "E_ERROR", "message": str(exc)},
            }
        else:
            if isinstance(result, dict) and result.get("error_code"):
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32000,
                        "error_code": result["error_code"],
                        "message": result.get("message", ""),
                    },
                }
            else:
                resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        out.write(json.dumps(resp) + "\n")
        out.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sement-sidecar-rpc")
    parser.add_argument("--workspace", required=True)
    args = parser.parse_args(argv)
    return serve(args.workspace)


if __name__ == "__main__":
    raise SystemExit(main())

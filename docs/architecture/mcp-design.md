# MCP design

Status: **implementing (planned)**. No MCP server code exists in `src/sement/` today (no `mcp` import in deps: pyproject has numpy/Pillow/opencv/pydantic only). This doc is the contract the implementing lane builds to; CLI remains reference consumer until it lands.

## Tool list (planned, 1:1 over Engine API)

| Tool | Engine call | Notes |
|---|---|---|
| `capabilities` | `registry.capabilities_dict()` | pure, no loads/downloads |
| `inspect` | load manifest | read-only |
| `import_masks` | `Engine.import_masks` | path args restricted to workspace (below) |
| `analyse` | (pending-E1) GDINO→SAM provider | until landed: returns honest unavailable/`missing_weights`, never fake regions |
| `previews` (list/get pending) | `list_pending/load_pending` | preview inspection without commit |
| `commit` | `Engine.commit(load_pending(id))` | head/stale re-checked |
| `undo` / `redo` | `Engine.undo/redo` | head pointer only |
| `export` | current image PNG bytes | return artefact, not arbitrary path write |

Edit ops (`recolour/warp/fill`) map to preview tools returning `Result` dicts (metrics, degraded, affected fraction) so MCP clients preview before commit — same lifecycle as CLI, no bypass.

## Workspace restriction

Server bound to one project/workspace root: all file paths (mask imports, exports) resolved and confined under that root; reject absolute/`..` escapes; no shell, no arbitrary FS read beyond workspace + explicitly passed mask files inside it. Errors returned as coded JSON (`E_*`), no tracebacks/paths leaked beyond workspace-relative names.

## Churn mitigation

Thin adapter over Engine only; pin MCP SDK version; transport/protocol changes confined to the server module. See framework-comparison.md (MCP SDK churn risk).

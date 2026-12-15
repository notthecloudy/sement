# MCP design

Status: **Implemented** (`sement-mcp`, stdio transport, `mcp==2.3.0` pinned in core deps; smoke-tested). Server module `src/sement/mcp_server.py`; thin adapter over Engine — no edit logic in the server. CLI remains a co-equal consumer.

## Tool list (15 tools, landed)

| Tool | Engine call | Notes |
|---|---|---|
| `capabilities` | `registry.capabilities_dict()` | pure, no loads/downloads |
| `inspect_project` | load manifest | read-only |
| `history` | `Engine.history` | committed op records |
| `import_image` | `Engine.create` equivalent | image path confined to workspace |
| `import_manual_masks` | `Engine.import_masks` | path args restricted to workspace (below) |
| `analyse` | `Engine.analyse` (grounding-sam) | see extension behaviour below |
| `preview_recolour` / `preview_warp` / `preview_fill` | `Engine.preview` + save pending | preview PNG written in workspace; returns result_id + metrics |
| `commit_preview` / `discard_preview` | `Engine.commit(load_pending(id))` / reject | head/stale re-checked |
| `undo` / `redo` | `Engine.undo/redo` | head pointer only |
| `export_image` | current head image | writes inside workspace, returns path + sha256 |
| `current_info` | manifest/blob snapshot | head_op, blob shas, image size |

Edit ops map to preview tools returning `Result` dicts (metrics, degraded) so MCP clients preview before commit — same lifecycle as CLI, no bypass. `preview_fill` defaults to the classical (`classical-telea`) path (`degraded` true from provider metrics) and accepts `provider`/`prompt`/`negative_prompt`/`seed`/`steps`/`guidance` args (aliases `sd`/`generative` → `sd-inpaint`); generative fills report `degraded` false, and a missing provider returns the structured `E_PROVIDER_MISSING` error with no pending result written.

## `analyse` extension behaviour (landed)

- **No labels:** reports existing/manual regions only, `ml_analysis_performed=false`, warnings list every non-`available` provider.
- **Labels + available provider (default `grounding-sam`):** runs real GDINO→SAM2.1 analysis via `Engine.analyse`, returns created regions + warnings (`ml_analysis_performed=true`, `analysis_source=<provider>`).
- **Labels + unavailable/missing provider:** honest degraded report — existing regions, `ml_analysis_performed=false`, explicit warning naming provider status/reason. Never fake regions.
- Engine attaches all analysed regions to the first character (single-figure assumption, warned) — see [analysis-pipeline](analysis-pipeline.md).

## Workspace restriction

Server bound to one project/workspace root: all file paths (mask imports, exports) resolved and confined under that root; reject absolute/`..` escapes; no shell, no arbitrary FS read beyond workspace + explicitly passed mask files inside it. Errors returned as coded JSON (`E_*`), no tracebacks/paths leaked beyond workspace-relative names.

## Churn mitigation

Thin adapter over Engine only; pin MCP SDK version; transport/protocol changes confined to the server module. See framework-comparison.md (MCP SDK churn risk).

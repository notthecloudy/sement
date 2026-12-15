# MCP and SDK — Python stdio primary, thin clients speak MCP

Status: MCP server **Demonstrated** in the PoC (15 tools, workspace-scoped, stdio smoke + contract tests green). Production changes below are additive; the plain-function core in `src/sement/mcp_server.py` is retained (see [migration-from-poc.md](migration-from-poc.md)).

## 1. Surfaces

| Surface | Audience | Transport | Status |
|---|---|---|---|
| Python MCP server (`sement-mcp`) | Agent hosts (Claude Code, etc.) | stdio, `mcp==2.3.0` pinned | Primary, production v1 |
| CLI (`sement …`) | Humans, scripts | subprocess JSON | Same engine, same errors |
| Python library API (`Engine` facade) | Embedders | in-process | **Public SDK v1** together with MCP |
| Desktop sidecar | Tauri/Electron shell | stdio newline JSON-RPC 2.0 | Separate entrypoint (§4) |
| Thin clients (TS / C# / Go / Rust) | Non-Python hosts | MCP over stdio | Tier 1 targets (§5) |
| HTTP | — | — | **Not in v1** (§6) |

One engine, several adapters. No adapter reimplements editing semantics; all call the same `Engine` lifecycle (`build_plan → preview → commit / discard`, `undo/redo`, export).

## 2. MCP server contract (production)

- **Pin:** `mcp==2.3.0` (MIT). The PoC's insulation strategy is retained: all tool logic lives in **plain `(workspace, …)` functions** returning plain dicts/lists; only `register_tools` / `create_server` touch the SDK (`MCPServer` 2.x name, `FastMCP` fallback). An SDK major bump is a one-file change plus contract-test run.
- **Entrypoint:** `uv run sement-mcp --workspace <DIR>` (stdio). The desktop sidecar is a **separate process and protocol** (§4) — it must never be exposed as, or confused with, the MCP server.
- **Workspace confinement (existing guard, retained verbatim in behaviour):** every path argument (project, image, masks, export output, mask-store entries) is resolved against `--workspace` and rejected with `E_INVALID_PATH` when absolute-outside or escaping via `..`/symlinks (`_inside()` in `mcp_server.py`). There is deliberately **no shell tool, no generic file-read/write tool, no arbitrary-path tool**.
- **Responses:** structured, bounded. Errors are `{"error_code": …, "message": …}` with the engine's coded errors (`E_NO_TARGET`, `E_STALE_PLAN`, `E_LOW_CONFIDENCE`, …) — never stack traces, never unbounded pixel payloads. Images travel as workspace files or CAS blob ids + sha256, exactly as in the desktop protocol.
- **Capabilities honesty:** `capabilities` is a pure read of the registry. A provider without verified weights reports `missing_weights` with an actionable reason and an `ml_analysis_performed: false` + warnings path in `analyse` — no fake results, no silent substitution.

### Tool set

Existing 15 tools (PoC, retained): `capabilities`, `inspect_project`, `history`, `import_image`, `import_manual_masks`, `analyse`, `preview_recolour`, `preview_warp`, `preview_fill` (provider/prompt/seed args included), `commit_preview`, `discard_preview`, `undo`, `redo`, `export_image`, `current_info`.

Production additions (from the engine requirements R1–R10 in [desktop-application.md](desktop-application.md)):

| Tool | Purpose |
|---|---|
| `accept_proposal` | Promote a proposal region to accepted, recording provenance (R1) |
| `list_proposals` | Enumerate pending proposals with pair/ambiguity diagnostics (R3) |
| `swap_labels` | Swap a left/right pair's labels, recorded in op log (R3) |
| `revalidate_region` | Recompute staleness/appearance or refuse with reason (R6) |
| `preview` results gain | affected breakdown (requested/destination/holes/vacated counts, achieved tip, outside-diff or explicit null) (R4) |
| `install_provider` / `cancel_install` | Explicit, cancellable, hash-verified model install; `capabilities()` never downloads (R7) |
| `cancel` | Cancel a long-running op by request id (R10) |

All additions are **additive**: existing tool names, argument names, and response fields keep their meaning. New required behaviour (e.g. proposals-only `analyse`) ships under the versioned schema rules in §3.

## 3. Stability and versioning

- **Versioned tool schemas.** Tool input/output shapes are versioned contract. A breaking change (renamed/removed field, changed semantics of `analyse` replacing regions) requires a schema version bump and is announced in the changelog; it is never smuggled into a patch release.
- **Protocol handshake.** MCP's own version negotiation covers the wire protocol. The engine additionally exposes `engine_version` / `schema_version` in `current_info` / `inspect_project` so hosts can detect a project written by an incompatible schema before issuing edits.
- **Internal swaps are invisible.** Detector (GDINO↔OWLv2), segmenter (SAM2↔MobileSAM), fill (Telea↔LaMa↔SD) providers swap behind the registry without changing tool shapes. `provider_id` values are stable strings; aliases (`sd`, `generative`, `lama`) resolve centrally.
- **Error codes are contract.** `error_code` values are stable; new codes are additive. Clients must branch on `error_code`, not on message text.

## 4. Desktop sidecar vs MCP (do not conflate)

The desktop shell talks to a **PyInstaller-packaged Python sidecar** over stdio newline JSON-RPC 2.0 (progress + cancel by request id; handshake `{engine_version, schema_version, protocol_version}` mismatch refuses start). This is a private, version-pinned channel between our shell and our engine. The MCP server is the **public** agent channel. They share the `Engine` facade and the plain-function tool core's semantics, but:

- MCP is not used for desktop transport (its tool-discovery/versioning surface is wrong for a pinned private channel, and the canvas needs progress/cancel/pixel-file semantics the sidecar protocol defines directly).
- Sidecar protocol changes do **not** change the MCP contract, and vice versa.

## 5. Thin clients and the public SDK v1

- **Public SDK v1 = Python library API (`Engine` facade) + MCP.** That is the commitment. Everything else is best-effort.
- **Thin clients per language speak MCP only.** TypeScript, C#, Go, and Rust clients are Tier 1 targets using **official MCP SDKs**. Licence note: official SDKs are transitioning MIT → Apache-2.0 per vendor; each adopted client SDK is registered with its SPDX id at adoption time, and an **SBOM is generated per contribution** (client SDKs ship in separate repos/packages, so their licences are recorded per contribution, never assumed from the Python server).
- Thin clients contain no engine logic: they call MCP tools, render returned files/ids, and surface `error_code`s. A thin client that needs a capability the server lacks files a server feature request — it does not fork semantics.

## 6. HTTP: not in v1

No custom HTTP transport in v1. If a future requirement forces one, the minimum bar is: bind `127.0.0.1` only, validate `Origin`, require an auth token minted by the local process, keep the same workspace confinement and structured errors. This is a recorded non-goal, not an oversight — stdio's process boundary is the security model (see [security-and-privacy.md](security-and-privacy.md) §5).

## 7. Destructive-action rules (MCP)

- **Preview-before-commit is structural.** `preview_*` never writes project state; `commit_preview` is the only path that advances head_op.
- **`overwrite-source` is impossible by design.** No tool writes over the imported source image; edits append ops. Export writes a new file inside the workspace (existing behaviour).
- **Commit-after-undo truncation is named, not silent.** The PoC destroys the redo tail on commit-after-undo (`del ops[head+1:]`). Production keeps the semantics but the response must **name the truncated steps** (indices/types/timestamps) so an agent (or human, via CLI) can warn before committing. A confirm flag is required when truncation would discard ≥1 op and the caller did not explicitly acknowledge it. (Branching history remains out of scope unless a measured trigger fires — see Phase-1 roadmap.)
- Agents must follow: open → inspect → analyse (get **proposals**) → accept/correct → preview → inspect affected breakdown + warnings → validate (outside-diff, degraded reasons) → commit **or** reject → undo/redo as needed → export → history audit. Autonomous commit on confidence alone is **Not demonstrated** and forbidden by workflow, not just by UI manners.

## 8. Evidence status

| Item | Status |
|---|---|
| 15-tool stdio MCP server, workspace guard, structured errors | Demonstrated (PoC tests) |
| `preview_fill` provider/prompt/seed threading (CLI+MCP parity) | Demonstrated |
| Proposals/accept flow, affected breakdown, install ops | Experimental — engine requirements R1–R10, not yet built |
| Thin clients (TS/C#/Go/Rust) | Not demonstrated — SDK targets named, none built |
| HTTP transport | Rejected for v1 |

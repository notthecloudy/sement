# PoC results: implemented vs planned

Status as landed at commit `be2f992` (full log in [../final-report.md](../final-report.md)).
Evidence numbers: [../evaluation/results.md](../evaluation/results.md).
Failures: [../evaluation/failure-analysis.md](../evaluation/failure-analysis.md).
"This PoC is not a complete product" is a finding, not a disclaimer: the GUI,
multi-character analysis, and ground-truth quality evidence do not exist.

## Master demos

### Demo 1 — Recolour a region (DONE, with mask-source caveats)

| Aspect | Status |
|---|---|
| Manual-mask recolour (Lab delta-shift, luminance preserved, outside pixels byte-identical) | **implemented**, CLI + engine API; tests in light suite |
| Auto-mask recolour (`grounding-sam` regions → recolour) | **implemented**; photo parts correct in E1/smoke, flat/pixel/render part-boxes unreliable (F1–F4) |
| MCP recolour | **implemented** as `preview_recolour` tool (preview → commit) |
| "Preset" recolour flows | **not a named feature in code** — no `preset` symbol exists in `src/` or `tests/`; recolour is driven by explicit target hex + selector via CLI/engine/MCP only |

### Demo 2 — Localisation reconstruction / fill (DONE in 3 tiers)

| Tier | Provider | Status |
|---|---|---|
| Classical | `classical-telea` (OpenCV Telea) | **implemented**, always `degraded=true`, small holes only |
| Learned erase | `lama-onnx` (Apache-2.0, user-supplied ONNX) | **implemented**, real-run verified (outside max diff 0, `degraded=false`); per-call session load ~1–2 s |
| Generative | `sd-inpaint` (SD1.5-inpaint, CreativeML OpenRAIL-M, user-download-only) | **implemented**, E2 PASS (19.07 s < 60 s kill line) with artifacts (F6) and safety-checker disabled (F7); pixel-art refused |

All tiers feed the same engine compositing path: provider output outside the
affected (feathered) mask is discarded, so outside-diff is 0 by construction
in every tier. Legacy `sd2-inpaint` stub was **removed** (commit `be2f992`) —
it is not a provider and appears in no current registry output.

### Demo 3 — Warp / structural stretch (PARTIAL — honest)

| Aspect | Status |
|---|---|
| Axial warp on synthetic/manual masks (`core-warp`, anchor/tip/target-tip) | **implemented**; benchmark warp cases pass (synthetic) |
| Hole honesty | **implemented**: holes Telea-filled, flagged `degraded`, uncertainty blob stored |
| Re-layering / occlusion repair | **absent** (F11): neighbours go stale, nothing re-occludes |
| Real-image warp with perfect masks (formal E3 spike) | **NOT done** — no real-image seam/hole acceptability evidence exists |

## Platform features: verification status

Counts are orchestrator-verified (not rerun for docs):
**light env 79 passed, 3 skipped** (env-gated real lama/sd/grounding integrations);
generative-mode runs: grounding-sam **17 passed** incl. real integration,
sd-inpaint **26 passed** incl. real, lama **18 passed** with env
(**17 passed + 1 skipped** without). Provider counts are separate runs.

| Feature | Surface | Status |
|---|---|---|
| `analyse` (GDINO→SAM2.1, trailing-period prompts, sequential unload) | CLI `analyse`, MCP `analyse`, engine `analyse` | implemented; single-character assumption (F9); photo-exact smoke reproduced |
| Manual mask import | CLI `import-masks`, MCP `import_manual_masks` | implemented (zero-weights baseline) |
| Preview (build+execute, no commit, pending result) | CLI op verbs, MCP `preview_*` | implemented |
| Commit / discard | CLI `commit`/`discard`, MCP `commit_preview`/`discard_preview` | implemented |
| Undo / redo | CLI, MCP | implemented (linear head pointer; commit-after-undo truncates redo tail) |
| Export | CLI `export`, MCP `export_image` | implemented (PNG) |
| Save / reload project | manifest + CAS store, `Engine.save/reload`, MCP inspect/history/current_info | implemented |
| History | CLI `history`, MCP `history` | implemented |
| Capabilities honesty | CLI `capabilities`, MCP `capabilities` | implemented: `missing_weights`/`unavailable` with reasons, never downloads |
| MCP server | `sement-mcp` (stdio, `mcp==2.3.0`, 15 tools) | **implemented** (see mcp-design) |
| GUI | — | **NOT implemented** (below) |

MCP tool surface (15): `capabilities`, `inspect_project`, `history`,
`import_image`, `import_manual_masks`, `analyse`, `preview_recolour`,
`preview_warp`, `preview_fill`, `commit_preview`, `discard_preview`, `undo`,
`redo`, `export_image`, `current_info`. Note: MCP `preview_fill` currently
exercises the classical fill path; provider/prompt/seed selection for SD fill
is exposed at engine-request level (params `prompt`/`seed`), not as MCP tool
arguments, and the CLI `fill` verb has `--provider` but no `--prompt`/`--seed`
flags (see [usage.md](usage.md)).

## GUI: explicitly not implemented

There is **no GUI**. Clients today are the CLI and MCP (LLM/agent tool
calling). Rationale, recorded during research and unchanged by results:
prove the deterministic engine + provider lifecycle headlessly first; a GUI
built before the compositing/preview semantics settled would encode the
wrong workflow. Production direction (from framework-comparison): a thin
Gradio client over the same engine for PoC-grade interactive use, then a
Tauri desktop shell later — both as *consumers* of the engine, never as
places where edit logic lives. Neither exists in this repo.

## Gate outcomes (E1/E2/E3)

| Gate | Outcome |
|---|---|
| E1 segmentation | **run, kill criterion NOT evaluable** (no GT masks); photos strong, small-part prompts fail by style (F1–F4); eyeball proxy 4/8 wrong-region on flat synthetics |
| E2 generative fill | **PASS** (19.07 s inference, 1259.6 MB inference peak, coherent-with-artifacts output); in-product SD differs on VRAM (2156 MB) and checker (disabled) |
| E3 warp | **partial**: synthetic warp cases pass with hole flagging; perfect-mask real-image spike not run |

## What "done" does not mean

Demo-complete ≠ production-ready. Missing before any production claim:
ground-truth IoU study for segmentation, multi-character analyse, calibrated
confidence, real-image warp evidence, an explicit safety-filtering decision
for `sd-inpaint`, session caching to remove per-call reload latency, and any
GUI. See [../final-report.md](../final-report.md) §production recommendations.

# sement documentation

Deterministic, offline-first image-editing engine core (Python 3.12, uv).
Docs describe code as landed in `src/sement/`; planned work labelled `pending-E1/E2/E3`.

Status key: `current` = describes landed code · `pending-E1` = gated on segmentation spike · `pending-E2` = gated on generative-fill spike · `pending-E3` = gated on warp spike. Execution order per `docs/research/research-gaps.md`: masks → pixels → structure.

## Project

| Doc | Purpose | Status |
|---|---|---|
| [project/vision.md](project/vision.md) | Why sement exists, one-sentence product claim | current |
| [project/goals-and-non-goals.md](project/goals-and-non-goals.md) | In-scope goals, explicit non-goals | current |
| [project/requirements.md](project/requirements.md) | Functional + non-functional requirements, invariants | current |
| [project/environment-audit.md](project/environment-audit.md) | Measured dev env, hardware, risks (pre-existing) | current |
| [project/terminology.md](project/terminology.md) | Canonical terms: region, plan/preview/commit, CAS blob, stale, degraded | current |

## Research (synthesis + primary sources)

| Doc | Purpose | Status |
|---|---|---|
| [research/README.md](research/README.md) | Research index | current |
| [research/executive-summary.md](research/executive-summary.md) | Adopted stack, licence rejects, top unknowns | current |
| [research/framework-comparison.md](research/framework-comparison.md) | Python-first, ONNX vs torch, Pillow IO, Gradio now / Tauri later, MCP churn risk | current |
| [research/hardware-and-performance.md](research/hardware-and-performance.md) | Measured env; E1/E2 numbers pending | pending-E1/E2 |
| [research/segmentation-and-parsing.md](research/segmentation-and-parsing.md) | Detection/segmentation candidates, licence evidence (pre-existing) | current |
| [research/character-understanding.md](research/character-understanding.md) | Representation + confidence semantics (pre-existing) | current |
| [research/image-editing-and-reconstruction.md](research/image-editing-and-reconstruction.md) | Op ladder, preservation invariant, warp/fill evidence (pre-existing) | current |
| [research/licensing-and-provenance.md](research/licensing-and-provenance.md) | Licence matrix code vs weights vs data (pre-existing) | current |
| [research/research-gaps.md](research/research-gaps.md) | Ranked risks, E1/E2/E3 kill experiments (pre-existing) | current |
| [research/bibliography.md](research/bibliography.md) | Primary-source bibliography (pre-existing) | current |

## Decisions

| Doc | Purpose | Status |
|---|---|---|
| [decisions/ADR-0001-project-and-weights-licensing.md](decisions/ADR-0001-project-and-weights-licensing.md) | Apache-2.0 code; weights separate, never bundled under project licence | current |
| [decisions/ADR-0002-segmentation-stack.md](decisions/ADR-0002-segmentation-stack.md) | Grounding DINO tiny → SAM 2.1 small; no parser adopted | pending-E1 |
| [decisions/ADR-0003-python-312-uv-runtime.md](decisions/ADR-0003-python-312-uv-runtime.md) | Python 3.12 via uv; Python-first; Rust deferred by trigger | current |

## Architecture

| Doc | Purpose | Status |
|---|---|---|
| [architecture/system-overview.md](architecture/system-overview.md) | System diagram: CLI → engine → providers; CAS store | current (MCP/GUI planned) |
| [architecture/engine-architecture.md](architecture/engine-architecture.md) | Module table from `src/sement/` | current |
| [architecture/character-representation.md](architecture/character-representation.md) | Schema v1 fields from `schema.py` | current |
| [architecture/analysis-pipeline.md](architecture/analysis-pipeline.md) | Manual import now; GDINO→SAM2.1 planned | current / pending-E1 |
| [architecture/editing-pipeline.md](architecture/editing-pipeline.md) | build_plan → preview → commit lifecycle, gates, op ladder | current |
| [architecture/reconstruction-pipeline.md](architecture/reconstruction-pipeline.md) | Compositing invariant, feather, warp holes, classical vs LaMa vs diffusion | current / pending-E2 |
| [architecture/model-orchestration.md](architecture/model-orchestration.md) | Registry/capabilities, `missing_weights` honesty, fallback reality | current |
| [architecture/document-and-history-model.md](architecture/document-and-history-model.md) | Manifest + CAS, op log, `pending.json`, undo/redo head pointer, atomic save | current |
| [architecture/storage-and-project-format.md](architecture/storage-and-project-format.md) | Directory layout, blob addressing, export format | current |
| [architecture/api-design.md](architecture/api-design.md) | Engine Python API + CLI verb table (from `--help`) | current |
| [architecture/mcp-design.md](architecture/mcp-design.md) | Planned MCP tool surface, workspace restriction | implementing |
| [architecture/security-and-privacy.md](architecture/security-and-privacy.md) | Offline, no telemetry/shell, hash-pinned user weights, error hygiene | current |

## PoC

| Doc | Purpose | Status |
|---|---|---|
| [poc/README.md](poc/README.md) | PoC overview | current |
| [poc/scope.md](poc/scope.md) | Demos a/b/c, E1/E2/E3 gates + status | current |
| [poc/installation.md](poc/installation.md) | uv + Python 3.12 setup, exact commands | current |
| [poc/usage.md](poc/usage.md) | Real CLI examples (synthetic) from `--help` | current |
| [poc/limitations.md](poc/limitations.md) | No ML providers, no GUI, warp re-layering absent, etc. | current |

## Evaluation

| Doc | Purpose | Status |
|---|---|---|
| [evaluation/benchmark-design.md](evaluation/benchmark-design.md) | Metrics, sample plan 16–24, hard gates | pending-E1 |
| [evaluation/datasets-and-provenance.md](evaluation/datasets-and-provenance.md) | CC0/CC-BY/self-made only, `samples.tsv`, no images in repo distribution | pending-E1 |
| [evaluation/metrics.md](evaluation/metrics.md) | Per-metric definitions + threshold status | pending-E1 |
| evaluation/results.md | Benchmark run outputs | **not created — no runs exist yet** |
| evaluation/failure-analysis.md | Failure taxonomy from runs | **not created — no runs exist yet** |

## Production

| Doc | Purpose | Status |
|---|---|---|
| [production/production-architecture.md](production/production-architecture.md) | Target: Python engine retained, replaceable providers, GUI as separate consumer | pending-E1/E2 |
| [production/rewrite-recommendations.md](production/rewrite-recommendations.md) | Keep invariants; replace providers freely; Rust only on triggers | pending-E1/E2 |
| [production/migration-strategy.md](production/migration-strategy.md) | PoC → production migration path | pending-E1/E2 |
| [production/technical-debt.md](production/technical-debt.md) | Known PoC shortcuts from actual code | current |
| [production/implementation-roadmap.md](production/implementation-roadmap.md) | Milestones M1–M6 gated by E1/E2/E3, exit criteria | pending-E1/E2 |

# sement documentation

Deterministic, offline-first image-editing engine core (Python 3.12, uv).
Docs describe code as landed in `src/sement/` (PoC at `be2f992`). Master report: [final-report.md](final-report.md) — PoC, **not** a complete product.

Status key: `current` = describes landed code · `measured` = numbers from E1/E2/benchmark runs · `pending-*` = gated on a spike/study not yet run (GT IoU study, real-image E3). Execution order per `docs/research/research-gaps.md`: masks → pixels → structure.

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
| [research/hardware-and-performance.md](research/hardware-and-performance.md) | Measured env + E1/E2 measured numbers | current / measured |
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
| [decisions/ADR-0002-segmentation-stack.md](decisions/ADR-0002-segmentation-stack.md) | Grounding DINO tiny → SAM 2.1 small; no parser adopted; E1 outcome addendum | current (GT study owed) |
| [decisions/ADR-0003-python-312-uv-runtime.md](decisions/ADR-0003-python-312-uv-runtime.md) | Python 3.12 via uv; Python-first; Rust deferred by trigger | current |

## Architecture

| Doc | Purpose | Status |
|---|---|---|
| [architecture/system-overview.md](architecture/system-overview.md) | System diagram: CLI → engine → providers; CAS store | current (GUI planned, not built) |
| [architecture/engine-architecture.md](architecture/engine-architecture.md) | Module table from `src/sement/` | current |
| [architecture/character-representation.md](architecture/character-representation.md) | Schema v1 fields from `schema.py` | current |
| [architecture/analysis-pipeline.md](architecture/analysis-pipeline.md) | Manual import + landed grounding-sam flow (env vars, trailing-period, sequential unload) | current |
| [architecture/editing-pipeline.md](architecture/editing-pipeline.md) | build_plan → preview → commit lifecycle, gates, op ladder | current |
| [architecture/reconstruction-pipeline.md](architecture/reconstruction-pipeline.md) | Compositing invariant, feather, warp holes, classical vs LaMa vs diffusion (all landed) | current |
| [architecture/model-orchestration.md](architecture/model-orchestration.md) | Registry/capabilities, `missing_weights` honesty, fallback reality | current |
| [architecture/document-and-history-model.md](architecture/document-and-history-model.md) | Manifest + CAS, op log, `pending.json`, undo/redo head pointer, atomic save | current |
| [architecture/storage-and-project-format.md](architecture/storage-and-project-format.md) | Directory layout, blob addressing, export format | current |
| [architecture/api-design.md](architecture/api-design.md) | Engine Python API + CLI verb table (from `--help`) | current |
| [architecture/mcp-design.md](architecture/mcp-design.md) | MCP tool surface (15 tools, stdio), workspace restriction | **implemented** |
| [architecture/security-and-privacy.md](architecture/security-and-privacy.md) | Offline, no telemetry/shell, hash-pinned user weights, error hygiene | current |

## PoC

| Doc | Purpose | Status |
|---|---|---|
| [poc/README.md](poc/README.md) | PoC overview | current |
| [poc/scope.md](poc/scope.md) | Demos a/b/c, E1/E2/E3 gates + outcomes | current |
| [poc/results.md](poc/results.md) | Implemented-vs-planned matrix per master demo; GUI not implemented | current |
| [poc/installation.md](poc/installation.md) | uv + Python 3.12 setup, generative extra, model acquisition + env vars | current |
| [poc/usage.md](poc/usage.md) | Real CLI examples incl. `analyse`, `fill --provider`, capabilities env note | current |
| [poc/limitations.md](poc/limitations.md) | No GUI, single-char analyse, zero-shot part failures, SD checker disabled, reload latency, etc. | current |

## Evaluation

| Doc | Purpose | Status |
|---|---|---|
| [evaluation/benchmark-design.md](evaluation/benchmark-design.md) | Metrics, sample plan 16–24, hard gates; harness implemented, synthetic demo run | current (real-sample run pending) |
| [evaluation/datasets-and-provenance.md](evaluation/datasets-and-provenance.md) | CC0/CC-BY/self-made only, `samples.tsv`, no images in repo distribution | current |
| [evaluation/metrics.md](evaluation/metrics.md) | Per-metric definitions + threshold status | current |
| [evaluation/results.md](evaluation/results.md) | Measured E1/E2/provider/benchmark numbers, provenance, hard gates, caveats | **current (measured)** |
| [evaluation/failure-analysis.md](evaluation/failure-analysis.md) | Failure catalogue F1–F13 from runs | **current (measured)** |
| [final-report.md](final-report.md) | Master §19 final report: implemented vs proposed, repo status, production recommendations | **current** |

## Production

| Doc | Purpose | Status |
|---|---|---|
| [production/production-architecture.md](production/production-architecture.md) | Target: Python engine retained, replaceable providers, GUI as separate consumer | pending-E1/E2 |
| [production/rewrite-recommendations.md](production/rewrite-recommendations.md) | Keep invariants; replace providers freely; Rust only on triggers | pending-E1/E2 |
| [production/migration-strategy.md](production/migration-strategy.md) | PoC → production migration path | pending-E1/E2 |
| [production/technical-debt.md](production/technical-debt.md) | Known PoC shortcuts from actual code | current |
| [production/implementation-roadmap.md](production/implementation-roadmap.md) | Milestones M1–M6 gated by E1/E2/E3, exit criteria | pending-E1/E2 |

## Production Architecture (target)

Branch `production-architecture`: foundations set (M0–M4) superseding the Phase-1 drafts above. Binding evidence: [validation-2/report.md](validation-2/report.md).

| Doc | Purpose | Status |
|---|---|---|
| [production/architecture/overview.md](production/architecture/overview.md) | Purpose, evidence summary, system + dependency diagrams, design principles, worked data-flow | target |
| [production/architecture/requirements.md](production/architecture/requirements.md) | FR/NFR catalogue (M0–M4) + traceability matrix | target |
| [production/architecture/system-boundaries.md](production/architecture/system-boundaries.md) | Engine/shell/frontend/MCP/SDK boundaries, trust + process diagrams, single-writer lock | target |
| [production/architecture/domain-model.md](production/architecture/domain-model.md) | Entities, lifecycles, invariants, identity rules, confidence policy, schema-v2 example | target |
| [production/architecture/region-and-structure-model.md](production/architecture/region-and-structure-model.md) | Schema-v2 field table, relations, merge/split/invert lineage, v1 migration map | target |
| [decisions/ADR-0004-language-runtime-strategy.md](decisions/ADR-0004-language-runtime-strategy.md) | Python 3.12 retained; Rust = Tauri supervisor / triggered PyO3 only; desktop spike gate (Electron shell-only fallback) | accepted (conditional §3) |
| [decisions/ADR-0005-region-model-v2.md](decisions/ADR-0005-region-model-v2.md) | Flat regions + relations, proposal lifecycle, immutable masks, no score gating | accepted (target) |

## Validation 2

Branch `validation-2`: GT segmentation eval, structural benchmark, confidence calibration, SD safety, dataset + licensing. Master: [validation-2/report.md](validation-2/report.md).

| Doc | Purpose | Status |
|---|---|---|
| [validation-2/report.md](validation-2/report.md) | Executive summary + decision-gate table (10 capabilities) | **current (measured)** |
| [validation-2/dataset.md](validation-2/dataset.md) | 37-entry dataset: strata, schema, provenance, human-review queue (9 Commons) | **current (measured)** |
| [validation-2/segmentation-results.md](validation-2/segmentation-results.md) | GT eval: 39.9% correct, oracle separation, left/right collapse, timing | **current (measured)** |
| [validation-2/structural-editing-results.md](validation-2/structural-editing-results.md) | Warp extend/shorten/move, LaMa stage-2 negative result, determinism | **current (measured)** |
| [validation-2/confidence-calibration.md](validation-2/confidence-calibration.md) | Detection/SAM/label confidence: no auto threshold survives; policy + API guidance | **current (measured)** |
| [validation-2/generative-safety.md](validation-2/generative-safety.md) | SD checker on/off experiment (C2 false positive) + shipped `E_SAFETY_BLOCKED` policy | **current (measured)** |
| [validation-2/licensing-review.md](validation-2/licensing-review.md) | Candidate matrix (BUNDLE_OK / LOCAL_EVAL_ONLY / REJECT), Commons recipe, weights | current |
| [validation-2/reproduction.md](validation-2/reproduction.md) | Measured env, exact commands per artifact, `/tmp`-only artifacts + reacquisition, determinism | current |
| [validation-2/production-recommendations.md](validation-2/production-recommendations.md) | Retain / extend / redesign-research, rewrite scope, prioritised risks | current |

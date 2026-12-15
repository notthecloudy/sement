# Migration from PoC — per-component disposition

Dispositions: **REUSE** (verbatim or near-verbatim), **ADAPT** (same role, changed internals/contract), **REPLACE** (new implementation of the role), **DROP** (removed). PoC projects must remain loadable throughout (schema v1 → v2 migration, §3).

## 1. Explicit non-preservations (behaviour that must NOT survive)

These PoC behaviours are defects measured in Validation 2/technical-debt, and migration removes them deliberately:

1. **`analyse` replaces all regions.** PoC `engine.analyse` snapshots previous regions into `analyses[]` then overwrites `manifest.regions`. Production: analyse produces **proposals**; accepted regions are mutated only via `accept_proposal` (R1/R2).
2. **Fused hole-fill in warp.** PoC warp fills holes in the same op (`hole_fill`), which Validation 2 showed makes vacated-region results worse (LaMa vacated MAE 1.50 → 6.80). Production: warp is a **TransformProvider**; hole/vacated handling is a separate, previewed step (M4 staging).
3. **Silent degraded commit.** PoC `commit()` accepts degraded previews with no confirm step. Production: degraded previews require explicit confirm-with-reason (`confirm_degraded`), recorded in the op.
4. **Per-call provider reload.** Replaced by ProviderSessionManager single-flight cache (performance doc §1).
5. **Single-file `pending.json`** (whole-file last-writer-wins, corrupt→`{}`). Replaced by per-result pending records under the project lock (security doc §6).
6. **Uncalibrated `CONFIDENCE_GATE = 0.45` refusal.** Removed — Validation 2: detection score is not calibrated (Brier ≥ base rate). Scores are displayed/labelled; they do not gate manual-first work. (Existing `confirm_low_confidence` plumbing is dropped with it; agents get the R4 affected/warning inspect step instead.)

## 2. Per-module disposition

| Module | Disposition | Notes |
|---|---|---|
| `src/sement/schema.py` | **ADAPT** | Schema v2 (§3): proposals list, `Region.label: str \| None` for new drafts, provenance/actor fields, affected-breakdown types. Legacy label alias read path retained for v1 files. Coded-error classes (`E_*`) retained verbatim. |
| `src/sement/store.py` (CAS) | **ADAPT → REPLACE internals** | CAS blob addressing/hashing retained; project state moves to Docs-B hybrid: SQLite `project.db` + CAS blobs + generated `manifest.json` snapshot (§3). Poisoned-corrupt-`{}` behaviours removed. |
| `src/sement/engine.py` | **ADAPT** (staged split) | Lifecycle retained: create/import/build_plan/preview/commit/reject/undo/redo/history. Changes: proposals-not-regions analyse; project **lock**; `confirm_degraded` on commit; `E_OFF_CANVAS` refusal for warp targets outside canvas (pixel extend off-canvas measured **unsupported** — refuse, don't clamp); accept/revalidate ops (R1/R6); actor + plan_hash on ops (R5). Structural split staged per milestone (M0 lock/pending/verify plumbing → M1 mask ops → M4 structural pipeline), not a big-bang rewrite. |
| `src/sement/composite.py` | **REUSE** | Feather/alpha compositing + outside-affected invariant — the demonstrated preservation core. Gaussian-feather semantics kept; doc wording aligned (technical-debt drift item). |
| `src/sement/appearance.py` | **REUSE** | Advisory appearance recompute; production removes the silent `except: pass` swallow in commit paths (failures surface as warnings, stale-marking failure becomes visible). |
| `src/sement/registry.py` | **ADAPT** | Registry + honest `missing_weights` retained; gains install metadata (size/SHA-256/licence/env-var) for R7; `capabilities()` stays pure. |
| `src/sement/providers/base.py` | **ADAPT** | Protocols retained; session lifecycle hooks added (load/unload/reset via ProviderSessionManager). |
| `src/sement/providers/manual.py` | **REUSE** | Manual mask import — the demonstrated reliable path. |
| `src/sement/providers/classical.py` + `ops/inpaint_classical.py` | **REUSE** | Telea fill, `degraded=True` honesty retained. |
| `src/sement/providers/lama.py` | **ADAPT** | Provider retained; gains session caching (remove per-call session overhead); hash-verify-before-load enforced. |
| `src/sement/providers/grounding_sam.py` | **ADAPT** | Retained behind ProviderSessionManager. **Two behaviours preserved deliberately:** trailing-period prompt mapping (`"person."` 0.925 vs `"person"` 0.044), and sequential detector→segmenter unload. Output becomes proposals (R1); `label == detection` confidence semantics labelled, never merged. |
| `src/sement/providers/sd_inpaint.py` | **ADAPT** | Retained as optional extra. **SD safety policy retained and made default-on** (Validation-2 fix): checker on, `E_SAFETY_BLOCKED` on block, black frame never returned/committed. CUDA-required honesty retained (no silent CPU fallback). |
| `src/sement/ops/color.py` | **REUSE verbatim** | Recolour op unchanged. |
| `src/sement/ops/warp.py` | **REPLACE (as op) → TransformProvider** | Axial-warp maths retained inside a TransformProvider per §1.2: holes unfused, requested/destination/holes/vacated broken out (R4), off-canvas refused (`E_OFF_CANVAS`). |
| `src/sement/mcp_server.py` | **ADAPT** | Plain-function core + `WorkspaceTools` + `_inside` guard retained (SDK insulation proven). Gains R1/R3/R4/R6/R7/R10 tools; schema-versioned (§3 of mcp doc). Separate entrypoint from desktop sidecar — no change needed, sidecar is new code reusing the plain-function semantics. |
| `src/sement/cli.py` | **ADAPT** | All 14 current verbs retained (`init`, `import-masks`, `analyse`, `inspect`, `capabilities`, `recolour`, `warp`, `fill`, `commit`, `discard`, `undo`, `redo`, `export`, `history`). Gains: `accept`, `revalidate`, `verify`, `gc`, `install` (provider), plus `--confirm-degraded` on commit paths. |
| `src/sement/__init__.py`, `__main__.py` | **REUSE** | Package surface; `__main__` keeps CLI entry. |
| `experiments/benchmark.py`, `e1_spike.py`, `e2_spike.py` | **REUSE as harnesses** | Benchmark repeat-hash check retained; spikes become regression references, not shipped code. |
| `validation/` harness (eval_segmentation, structural_benchmark, confidence_analysis, gen_programmatic, safety_experiment, acquire_external) | **REUSE** | Carried forward as the production benchmark/calibration harness (testing doc §2–3), with committed-JSON outputs. |

New code (no PoC counterpart): ProviderSessionManager, project lock + GC + verify, sidecar entrypoint, Tauri shell + TS canvas, provider-manager install ops, schema-v2 migration loader.

## 3. Schema v1 → v2 migration

- Loader accepts v1 (`extra="ignore"` today) and v2; v1 projects load read-write and are **rewritten as v2 on next save**. CAS blobs untouched (hash-addressed, format-agnostic) — same roll-back property as the Phase-1 strategy.
- **Added in v2:** `proposals[]` (region-shaped drafts with diagnostics, R3); `actor` on op records/previews (R5); affected-breakdown record on ops (requested/destination/holes/vacated counts + blob refs, R4); provider-install records; head-revision/hash for external-change detection (R8).
- **`label=None` for new drafts:** proposal-region drafts carry `label: str | None = None` until accepted/labelled; legacy v1 label strings read through an alias path so old manifests validate unchanged. A proposal with `label=None` is never targetable (R2).
- **Analyse-replacement fix:** the v2 loader does not resurrect replaced-region semantics; v1 `analyses[].replaced_regions` are read as historical proposals, not as live regions.
- Rollback: every step additive; reverting = registry/flag flip. A v2-written project loaded by v1 code degrades via `extra="ignore"` (new fields ignored) — acceptable for emergency rollback, not a supported downgrade path.

## 4. Tests carried

The carried suite (111 cases collected on this branch; unit ops/providers with fake injection, engine txn, preservation, MCP contract, CLI) moves with each module's disposition; new suites land per milestone (crash injection + migration at M0, mask-op engine tests at M1, spike + packaging smoke at M2, localisation re-gate at M3, structural plates at M4). Env-gated real-model tests stay env-gated and visible.

## 5. Evidence notes

- Manual-first path, compositing invariant, registry honesty, MCP guard: **Demonstrated** — reuse is justified by measurement, not nostalgia.
- Warp mechanics in-canvas: **Limited** (endpoint err 0.8–5.5 px; holes/vacated unresolved) — hence TransformProvider replacement rather than verbatim reuse.
- Automatic localisation: **Experimental** (39.9%) — proposals-only until M3 gate passes.

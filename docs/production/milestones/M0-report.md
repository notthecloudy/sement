# M0 completion report — Harden the engine

Status: **COMPLETE (verified 2026-12-15)**. Branch `m0-harden`, commits
`4d00a65` (core), `54574a8` (providers/security/CLI/MCP), `3f2a943`
(engine eviction). Scope source: `../architecture/implementation-roadmap.md`
(M0 section). Decisions: ADR-0005/0006/0007/0009/0010.

Test run at report time (`uv run pytest -q`):

```text
150 passed, 3 skipped in 6.70s
```

153 tests collected. The 3 skips are env-gated real-model integrations
(`SEMENT_LAMA_MODEL`, `SEMENT_SD_INPAINT_MODEL`,
`SEMENT_GDINO_MODEL`+`SEMENT_SAM2_MODEL` unset).

## 1. Implemented requirements

| Roadmap M0 item | Implementation | Test evidence |
|---|---|---|
| Schema v2 + migration loader | `src/sement/schema.py:188` Region (status/scope/derived_from/geometry_head_op, label `str\|None`), `:208` Proposal, `:318` manifest `proposals`; `store.py:830` `_migrate_to_v2`, `:949` `load_project` (DB-first, v1 manifest builds DB, snapshot stays v1 until save) | `tests/test_project_v2.py::test_v1_loads_migrates_on_save_blobs_untouched`, `test_new_project_is_v2`, `test_unknown_schema_version_refused`, `test_corrupt_manifest_json_coded_error` |
| Proposals-vs-accepted split + `accept_proposal` | `engine.py:502` `analyse` appends Proposal records only (regions untouched, label confidence forced None, `<0.35` warning); `engine.py:665` `accept_proposal` mints accepted Region; selector accepted-only (`E_INVALID_REGION` for proposal id/label) | `test_project_v2.py::test_analyse_makes_proposals_not_regions_then_accept`; `test_grounding_sam.py::test_engine_analyse_stores_proposals_and_record`, `test_engine_analyse_unknown_label_warns_not_fakes` |
| Project lock | `store.py:93` `ProjectLock` (`<project>/.lock`, `fcntl.flock` LOCK_EX\|LOCK_NB, msvcrt fallback); `engine.py:336` reentrant `_locked()` on commit/import_masks/analyse/accept/save/undo/redo/reject/save_pending/gc-apply; preview/execute unlocked | `test_project_v2.py::test_lock_contention_blocks_commit_then_releases` |
| Per-result pending records | `engine.py:1025` `pending/<result_id>.json` atomic per-result files; legacy `pending.json` migrated on Engine load then removed; reject deletes only unreferenced candidate blobs | `test_transactions.py::test_two_previews_coexist_reject_one_shared_blob_safe`, `test_commit_drops_only_own_pending`, `test_legacy_pending_json_migrated_on_load` |
| Blob GC | `store.py:1189` `gc_manifest` mark-sweep (roots below, §3); `engine.py:413` `gc()`; CLI `gc [--apply]` | `test_project_v2.py::test_gc_dry_run_lists_then_apply_deletes_only_orphan`; `test_cli.py::test_cli_verify_and_gc` |
| `verify` verb | `store.py:1032` `verify_manifest` (CAS rehash, referential integrity, hash-chain walk); `engine.py:406` `verify()` (loads on-disk DB); CLI `verify` exit 1 if not ok | `test_project_v2.py::test_verify_clean_missing_and_tampered`, `test_verify_detects_tampered_blob`; `test_cli.py::test_cli_verify_and_gc` |
| ProviderSessionManager (ADR-0009) | `registry.py:113` `ProviderSessionManager` (env budget, single-flight lock, LRU eviction with unload hooks, `call()` exception-evicts); `default_session_manager`, `get_provider` delegates; provider instance caching (below); engine exception eviction `engine.py:55,72` at analyse-segment and execute-fill (lama/sd) call sites | `tests/test_session_manager.py` (12 tests incl. `test_engine_analyse_provider_exception_evicts_session`); `test_grounding_sam.py::test_segment_releases_gdino_before_sam_and_keeps_sam_resident`; SD/LaMa cache tests in `test_sd_provider.py`/`test_lama_provider.py` |
| Confidence semantics fix | `CONFIDENCE_GATE` + `confirm_low_confidence` plumbing deleted (engine `build_plan`/`Plan`/`PlanRequest`); grounding drafts `Confidence(label=None)` (`grounding_sam.py` SegmentDraft construction); scores stored/displayed only, `<0.35` analyse-time warning, no stored band (ADR-0007) | `test_engine_history.py::test_confidence_does_not_gate_accepted_region`; `test_grounding_sam.py` label-is-None assertions; `test_project_v2.py` analyse warnings |
| `E_OFF_CANVAS` | `engine.py:765` `_validate_warp_on_canvas` in `build_plan` + `execute_plan` (anchor/tip/target_tip inside canvas) | `test_project_v2.py::test_warp_off_canvas_refused` |
| Degraded-commit block (`confirm_degraded`) | `engine.py:1127` `commit(result, confirm_degraded=False, actor="user")` → `E_DEGRADED_CONFIRM_REQUIRED`, no mutation; persisted on OpRecord; CLI `--confirm-degraded`, MCP `commit_preview(confirm_degraded=...)` | `test_engine_history.py::test_fill_marks_stale_and_degraded`; `test_cli.py::test_cli_degraded_commit_requires_confirm`; `test_mcp.py::test_degraded_commit_requires_confirm` |
| Hybrid SQLite+CAS+snapshot (Docs-B) | `store.py` `project.db` tables meta/blobs/characters/regions/proposals/relations/analyses/ops (`:444` DELETE journal, `:445` FULL sync, `:625` user_version=2), CAS `blobs/<hh>/<rest>` unchanged, `manifest.json` generated snapshot (`:651` `save_project`: DB txn then snapshot); hash chain `:276` genesis, `:284` `compute_op_hash` (project-format formula) | `test_store.py::test_atomic_manifest_save_load`; `test_transactions.py` crash suite; `test_preservation_export.py` |

Exit criteria check: migration + preservation + crash-injection suites
green (full suite above); v1 fixtures load and edit in
`test_project_v2.py` (load → save as v2 → reload, blob hashes unchanged);
`verify` clean on fixture projects and via CLI `verify` test.

## 2. Files/modules changed

Per commit (`git show --stat`):

- `4d00a65` core: `src/sement/schema.py`, `src/sement/store.py`,
  `src/sement/engine.py`, `tests/test_project_v2.py`,
  `tests/test_transactions.py`, adapted `tests/test_store.py` +
  `tests/test_engine_history.py`; caller fixes in
  `experiments/benchmark.py`, `validation/structural_benchmark.py`
  (`commit(confirm_degraded=True)`).
- `54574a8` providers/security: `src/sement/registry.py`,
  `src/sement/providers/base.py` (SessionProvider protocol),
  `providers/grounding_sam.py`, `providers/sd_inpaint.py`,
  `providers/lama.py`, `src/sement/cli.py`, `src/sement/mcp_server.py`,
  `store.py` (containment only); tests `test_grounding_sam.py`,
  `test_mcp.py`, `test_cli.py`, `test_sd_provider.py`,
  `test_lama_provider.py`, new `test_session_manager.py`,
  `test_security_paths.py`.
- `3f2a943` eviction fix: `src/sement/engine.py` (provider-call wrapping
  only), `tests/test_session_manager.py` (+1 test).

Reused PoC components verbatim (untouched by all three commits):
`src/sement/composite.py` (feather/composite/outside-diff preservation
core), `src/sement/appearance.py`, `src/sement/ops/color.py`,
`src/sement/providers/classical.py`, `src/sement/providers/manual.py`
(engine import logic adapted around it; provider unchanged), MCP
plain-function core + `WorkspaceTools` + workspace guard shape in
`mcp_server.py`, CAS addressing (`blobs/<hh>/<rest>`, SHA-256 names —
byte-compatible with v1, which is what makes blob-untouched migration
possible).

## 3. Design deviations (with reasons)

Task/lane specifications took precedence over doc readings where they
conflict; each deviation below was deliberate:

- **Separate `proposals[]` list** (schema field + DB table) instead of
  ADR-0005's "proposal is a Region with status=proposal" single-table
  reading. Reason: lane-A spec required a distinct Proposal model;
  accepted-only targeting is enforced in the selector either way.
- **Per-result pending FILES** (`pending/<result_id>.json`) instead of
  project-format's DB `pending` table. Reason: lane-A spec; keeps
  preview persistence outside the DB transaction domain and matches the
  security doc's per-result files wording.
- **`accept_proposal` mints a new Region** (new uuid, `derived_from=[proposal_id]`,
  proposal kept with status `accepted`) instead of in-place status
  transition. Reason: lane-A spec; preserves the draft record for audit.
- **GC roots = head-chain ops only** (plus source/clean-plate, region +
  proposal masks, pending blobs) instead of project-format §6 "every ops
  row including orphans". Reason: lane-A spec; orphan-branch blobs become
  reclaimable without an explicit prune step (prune verb itself is not M0).
- **`reject` deletes unreferenced candidate blobs** (after removing its
  own pending record, computed against manifest + other pendings)
  instead of project-format §6 "reject never deletes blobs". Reason:
  lane-A spec's shared-blob-safe rule; CAS dedup safety is preserved by
  the referenced-set computation.
- **v1 migration: all regions → accepted** (scope from `character_id`,
  `geometry_head_op` from stale/head_op, depth/occluded recomputed from
  relations) instead of ADR-0006's manual→accepted / model→proposal
  split. Reason: lane-A spec + region-model §9; v1 had one live region
  set. `analyses[].replaced_regions` become historical proposals
  (provenance `historical_replaced`).
- **Op-hash formula**: project-format doc canonical-JSON dict
  (parent_hash, idx, type, catalogue_op, plan_hash, region_id, blobs,
  params, seed, actor, confirm_degraded, providers_used, degraded),
  genesis `SHA256("sement-v2-genesis:"+project_id)`. The lane-A task
  shorthand string formula was superseded by its own "follow
  project-format exactly" instruction.
- **CONFIDENCE_GATE resolution**: fully removed — accepted regions are
  ungated by any score; detection `<0.35` is an analyse-time warning
  string only; no stored band. This resolves the designer-R2 floor
  proposal against roadmap/ADR-0007: the gate that exists is proposal
  status + explicit accept. `E_LOW_CONFIDENCE` class retained, unused
  by the planner (ADR-0007 decision 4).
- **VRAM budget default 6144 MB** (env `SEMENT_VRAM_BUDGET_MB`) per
  lane-B spec; ADR-0009 text cites 5120 usable of 6144. SD estimate
  raised 1300→2160 (measured load+infer peak) as both require.
- **Manager keys by `provider_id` only** (no `grounding-sam/gdino-tiny`
  vs `sam2.1-small` sub-session keys per ADR-0009 §1). Lane-B spec
  defined id-keyed caching; SAM residency is handled inside
  `GroundingSamProvider`. Consequence vs roadmap acceptance wording:
  repeat analyse does **not** reload resident SAM, but GDINO still
  loads per call by design (sequential-unload retained).
- **CLI `--confirm-low-confidence`** retained as a deprecated no-op
  flag (accepted, not threaded) for invocation compatibility; the
  engine plumbing is gone.
- Provenance/confidence/appearance persisted as JSON columns in
  `project.db` rather than project-format's flattened columns
  (functional equivalent; snapshot shape unchanged).

## 4. Security improvements

- **Blob containment** (`store.py:166`): blob hashes must be 64-hex and
  the resolved path must stay inside `<project>/blobs`; traversal hashes
  (`../`) and symlinked prefix dirs escaping the CAS root raise coded
  `E_PROJECT_CORRUPT` before any outside read/write. Verify reports
  invalid refs; GC/tmp-sweep never enumerate or unlink through symlinks.
- **MCP workspace guard**: `_inside` resolves both workspace and target
  (symlinks followed) before containment — symlink-inside→outside
  rejected on import/export/masks.
- **Image limits**: 16,384 px/side and 64 MP checked from the image
  header before decode (`store.py:38,1262`); Pillow
  `Image.MAX_IMAGE_PIXELS` set to 64 MP; oversized → `E_IMAGE_TOO_LARGE`,
  no partial project written.
- **Lock**: non-blocking single-writer flock; contention →
  `E_PROJECT_LOCKED` immediately (no hang, no partial mutation).
- **Corrupt-project fail-preserve**: garbage `project.db`, corrupt
  manifest JSON, or unknown `schema_version`/`user_version` → coded
  `E_PROJECT_CORRUPT`, files byte-identical afterwards (never silently
  regenerated). DB is authoritative; `manifest.json` is a derived
  snapshot regenerated on open only when the DB head differs (a v1
  snapshot is left untouched until first save).

## 5. Integrity / recovery behaviour

Write order for commits (project-format §4): CAS blob tmp-write +
file fsync + `os.replace` + **directory fsync**, then one SQLite
transaction (`BEGIN IMMEDIATE … COMMIT`, DELETE journal, FULL sync)
inserting blob registry + op/region rows and moving `meta.head_*`,
then snapshot regeneration (tmp + fsync + replace + dir fsync).
Snapshot failure does not roll back the DB commit; load prefers DB.

Crash-injection coverage (`tests/test_transactions.py`, 7 tests):
monkeypatched failures at (a) blob-stage→DB stage: old head, pending
intact and committable, verify clean; (b) mid-DB-transaction (after
DELETEs, before commit): rollback, old head, verify clean; (c)
DB-commit→snapshot stage: new head wins on reopen, snapshot
regenerated, verify clean. Invariant in all stages: head is exactly
old-or-new, never torn, no dangling refs.

Lock semantics: preview/build/execute run outside the writer lock;
commit/accept/import/analyse/gc-apply/save take it briefly and recheck
head + region status under lock (stale → `E_STALE_PLAN`).

Undo/redo deviation (explicit): commit-after-undo **no longer
truncates** the redo tail (PoC behaviour removed). The new op appends
with `parent_id` = current head; orphaned rows remain until an
explicit prune/GC. `history()` returns the genesis→head parent chain.
Snapshot `ops` stays seq-ordered with `head_op` = head's seq position
(v1-compatible fields preserved).

## 6. Tests added / adapted

New suites (collected counts verified by `pytest --collect-only`):

- `tests/test_project_v2.py` — **13 tests**: v1 migration, corrupt
  DB/manifest, unknown version, verify missing/tampered, GC, lock
  contention, analyse→accept, off-canvas, image limits.
- `tests/test_transactions.py` — **7 tests**: 3 crash stages,
  per-result pending coexistence + shared-blob reject safety,
  commit-drops-own-pending, colour-commit stale flag, legacy pending
  migration.
- `tests/test_session_manager.py` — **12 tests**: cache/LRU/eviction/
  budget/unavailable/delegation + engine-exception eviction.
- `tests/test_security_paths.py` — **5 tests**: MCP symlink escapes,
  blob symlink escape, DB hash-traversal tamper, oversized PNG header
  (engine + CLI).

(Note: the lane briefs quoted 12/8 for the first two files; actual
collected counts are 13/7 — reported as measured.)

Adapted existing suites (semantics intentionally changed, assertions
kept equally strict): `test_store.py` (v2 snapshot/DB assertions),
`test_engine_history.py` (gate removal, orphan-retaining
commit-after-undo, degraded confirm block), `test_grounding_sam.py`
(proposals-not-regions, SAM-resident caching, label=None, CLI/MCP
analyse output), `test_mcp.py` (per-result pending path, degraded
confirm), `test_cli.py` (+verify/gc/degraded tests), `test_sd_provider.py`
(2160 estimate, pipeline caching), `test_lama_provider.py` (session
caching). `test_preservation_export.py` needed no changes.

Full result at report time: `150 passed, 3 skipped in 6.70s`.
Env-gated skips: real LaMa (`SEMENT_LAMA_MODEL`), real SD
(`SEMENT_SD_INPAINT_MODEL`), real GroundingSAM
(`SEMENT_GDINO_MODEL`+`SEMENT_SAM2_MODEL`).

## 7. Performance impact (test-measured only)

Load-count evidence from fake-factory counters in the suites:

- Session manager: factory instantiated once across repeated `get()`
  (cache hit); exception in `call()` evicts → next `get()` re-instantiates.
- SD: pipeline factory count 1 across two `inpaint()` calls on one
  instance (`load_ms` only on first); `unload()` → next call reloads (2).
- LaMa: session factory count 1 across two `inpaint()` calls;
  `unload()` closes the session → next call creates a second (2).
- GroundingSAM: `sam_factory` count 1 across two `segment()` calls
  (`gdino_factory` 2, by design — GDINO loads/releases per call);
  `unload()` → `sam_factory` 2.
- Engine path: failed `analyse` evicts (factory count 2 after retry);
  successful `analyse` keeps the cache entry.

Per the roadmap perf targets, **no production performance claims** are
made; these are load-count assertions on fakes inside tests only. No
wall-clock/VRAM measurements were taken in M0.

## 8. Remaining risks

- Windows `msvcrt` lock fallback is untested on this Linux host
  (best-effort code path only).
- Concurrent CLI+MCP writers get immediate `E_PROJECT_LOCKED` (no
  queue/retry); long provider calls inside `analyse` hold the writer
  lock for the segment call duration.
- Corrupt DB recovery is fail-preserve: `verify` reports, but there is
  no repair verb yet — the operator restores from backup/copy.
- Real-model paths (GDINO/SAM/SD/LaMa weights) are covered only by
  env-gated tests and fakes; no real-weight run happened in M0.
- Single-character assumption persists, now deferred to accept-time
  (first existing character, or one created) until M3.
- Snapshot-vs-DB divergence after a crash resolves DB-wins by design;
  hand-edits to `manifest.json` are discarded on regeneration.

## 9. Explicitly unfinished (NOT M0)

- M1: R9 in-engine manual mask ops (brush/polygon/lasso/grow/feather/
  invert/combine); `revalidate_region`; CLI `accept`/`revalidate`
  verbs; MCP `accept_proposal`/`revalidate_region` tools.
- Agent actor wiring through MCP/CLI (engine `actor` field exists,
  defaults to `"user"`; no tool currently sets `"agent"`).
- R3 pair/ambiguity diagnostics + Swap-labels; R4 full
  affected-breakdown record (requested/destination/holes/vacated/
  reconstruction sets) — warp holes remain fused in the op (M4).
- R7 provider-install ops; R8 external-change diff; R10
  progress/cancel; provider stage timeouts (ADR-0009 §6 deferred).
- Warp unfusing / TransformProvider extraction (M4); vacated/hole
  reconstruction staging.
- Tauri shell + sidecar (M2); provider-manager download flow (M2).

## 10. Exact next steps for M1

1. Add in-engine mask-op module (`engine.py` staged split): brush/
   polygon/lasso/grow/feather/invert/combine as engine ops creating new
   immutable Region records (uuid, `derived_from`, provenance
   `source="derived"`), with coded refusals for empty/full-canvas
   results — never clamp.
2. Ship mask-op algebra unit suite (grow/feather/invert/combine on
   synthetic masks) alongside the ops.
3. Complete the accept/correct flow end-to-end: MCP `accept_proposal`
   + `revalidate_region` tools, CLI `accept`/`revalidate` verbs, and
   supersession (`SUPERSEDES`, old region → `superseded`) in one
   transaction per region-model §6.4.
4. Wire `actor` (`user`/`agent`) and `plan_hash` through MCP/CLI
   preview→commit paths (R5); persistence fields already exist on ops.
5. Add R4 affected breakdown to preview/Result output
   (requested/destination/holes/vacated counts + refs, outside-diff or
   explicit null), keeping degraded previews behind the
   `confirm_degraded` gate.
6. Begin warp→TransformProvider extraction (no maths change): return
   footprint/holes/vacated as stage data while keeping current fused
   behaviour behind the existing preview contract.
7. Run the per-category manual demo (photo/anime/render/pixel-art):
   import/draw → correct → recolour → fill → undo/redo → export via
   CLI and MCP, asserting preservation diff 0 outside affected in each
   category; pixel-art must pass manual-only.
8. Measure mask-op latency on 16 MP reference inputs (record numbers,
   publish pipeline timings) and re-check empty/full-mask edge cases
   refuse coded.

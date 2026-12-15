# History and transactions — op log, head pointer, preview/commit protocol

Status: production design v2. Storage substrate: `project-format.md`
(ADR-0006). Records: `editing-pipeline.md` §3. This document fixes the
semantics the PoC left implicit — and explicitly reverses two PoC behaviours.

Runtime posture: Python 3.12 engine; Rust only Tauri shell + future PyO3
accelerators on profile trigger. No Rust core.

## 1. Op-log + head semantics: the decision

**Decision: parent-linked op log with a head pointer; orphan-until-GC.**

- Every op row carries `op_id` (uuid4 hex), `parent_id` (previous op, null
  for the first), `parent_hash`, and `op_hash` (hash chain,
  `project-format.md` §2).
- The **head** is `meta.head_op_id` (+ `meta.head_op_hash`). The current
  image is the head op's `output_blob`, or `source_blob` when head is genesis.
- The committed history of the project at any moment is the chain
  genesis → … → head obtained by walking `parent_id` backwards.
- `undo` = move head to `head.parent_id`. `redo` = move head to a child of
  head (if several children exist, the most recently committed one is the
  default redo target; explicit redo-to-op is available by `op_id`).
- **Commit-after-undo does NOT delete rows.** The new op's `parent_id` is the
  current head; the previously-redoable child becomes an **orphan branch**:
  its row (and descendants) remain in `ops`, unreachable from head, until an
  explicit prune (GC phase 2, §5) removes them. Nothing is ever deleted by
  commit, undo, or redo.

### Explicit deviation from the PoC

PoC `Engine.commit` does `del self.manifest.ops[self.manifest.head_op + 1:]`
— commit-after-undo **truncates the redo tail, destroying those op rows**
(their blobs are then unreferenced garbage). v2 removes truncation entirely.
Consequences, accepted deliberately:

- History is append-only; disk use grows until prune. The prune action is
  explicit, dry-run-first, and separate from commit (mirrors GC,
  `project-format.md` §6).
- Undo/redo across a branch point needs a branch choice (redo target rule
  above). PoC linear lists never face this; the head-pointer model makes it
  explicit instead of destructive.
- The v1 importer preserves redo tails as orphan rows for the same reason
  (`project-format.md` §5 step 4): importing must not destroy history the
  truncation rule would have deleted.

**Branching-ready, not branching UI:** the schema supports branches
(`parent_id` is many-to-one), but v2 ships no branch-named UX. The semantics
above are the whole commitment.

## 2. Transaction protocol: preview / commit / reject

### Lock scope

| Phase | Lock | Why |
|---|---|---|
| `build_plan` | none (read snapshot) | pure computation over DB state + registry |
| `execute_plan` / preview | **outside any DB lock** | provider calls take seconds; holding a writer lock would serialise the project behind GPU inference |
| `commit` | **single-writer lock** (`BEGIN IMMEDIATE`), short | recheck head + plan hash, write op row + any region updates, move head, COMMIT, regenerate snapshot |
| `reject` | brief writer lock (pending-row delete only) | no blob deletion (GC's job) |
| undo/redo/accept-region | brief writer lock | head/status update only |

### Steps

**Preview** (`preview(request) → Result`, persists pending):

1. `build_plan` — resolves accepted `region_id`, validates params/provider,
   checks requested-affected bounds, computes `plan_hash` (includes
   `head_op_hash`).
2. `execute_plan(plan)` — runs stages (ADR-0010) with **no DB writes**;
   stage blobs go to CAS as they are produced (orphans if later steps fail —
   GC reclaims). Validation gates run here; a fail produces no committable
   result.
3. Persist pending: one short transaction inserting the `pending` row
   (full Result JSON). From here the preview survives process restarts.
4. Any exception in steps 1–2: **no pending row, no manifest/DB mutation**
   (the binding all-stage-failure rule).

**Commit** (`commit(result_id) → OpRecord`):

1. `BEGIN IMMEDIATE` (single writer).
2. **Recheck under lock:** `meta.head_op_hash == result.head_op_hash` and
   `meta.head_op_hash == plan_hash`'s bound head, region still `accepted`,
   region not stale. Any mismatch ⇒ rollback, `E_STALE_PLAN` (or
   `E_INVALID_REGION`). This is the authoritative staleness check — the
   execute-time checks are advisory.
3. If `result.degraded` and not `result.confirm_degraded` ⇒ rollback,
   `E_DEGRADED_UNCONFIRMED`.
4. Insert `ops` row: `parent_id = meta.head_op_id`, `parent_hash =
   meta.head_op_hash`, `op_hash` computed over the row (§ project-format
   §2). Update `meta.head_op_id/head_op_hash`. Update affected regions'
   `geometry_head_op`/appearance/stale flag in the same transaction.
5. `COMMIT`. Then regenerate `manifest.json` snapshot (§ project-format §4
   step 3). Snapshot failure does not roll back the commit — verify-on-open
   regenerates.
6. Delete the `pending` row **in the same transaction as step 4** (a crash
   between commit and pending-delete would otherwise leave a committable
   zombie; with same-txn delete, committed ⇒ pending gone, atomically).
   Blob files are untouched (they are now referenced by the op row).

Drop-pending-on-commit is a correction of PoC ordering (PoC: save manifest,
then `_drop_pending` as a separate write — crash between leaves a stale
pending that commit-after-reopen would happily re-apply… except the head
check caught it. v2 closes it structurally).

**Reject** (`reject(result_id)`):

1. Brief writer lock; delete the `pending` row. Nothing else.
2. **No blob deletion.** (PoC deleted the preview's blobs when unreferenced
   by the manifest — unsafe under CAS dedup sharing, see
   `project-format.md` §6.) Orphaned preview blobs are reclaimed by GC
   mark-sweep, whose root set includes live pending rows.

### Region accept/reject/supersede transactions

- `accept_region(region_id)`: `BEGIN IMMEDIATE`; require `status='proposal'`;
  set `accepted`. (Optionally supersede a prior accepted region for the same
  label+character in the same txn when the UI asks "replace" — that is the
  correction flow: new row `accepted` with `DERIVED_FROM`, old row
  `superseded`, relation inserted, all atomic.)
- `reject_region(region_id)`: `proposal → rejected`. Row and mask retained
  (audit + GC root) until explicit prune.

## 3. Undo/redo

| Action | Semantics |
|---|---|
| `undo()` | head := head.parent_id (genesis ⇒ no-op, returns genesis). One brief txn updating `meta.head_*`. |
| `redo()` | head := youngest child of head, or genesis-child chain; no child ⇒ no-op. |
| `redo(op_id)` | head := that op (must be a descendant reachable by walking children from current head's chain position — arbitrary jump allowed only along parent/child edges; implementation walks and sets head directly, recording nothing extra) |
| `history()` | rows on the genesis→head chain, in order. Orphan branches listed separately by `sement history --all` (excludes nothing from GC roots) |

Undo/redo never rewrite rows, blobs, or regions. Region `stale` flags are
**recomputed** by verify/reload from `geometry_head_op` vs head position,
not maintained incrementally across head moves (the PoC sets stale at commit
only; v2 treats the flag as a cache — `geometry_head_op` is the record).

## 4. Crash recovery scenarios

Open procedure (always): open DB → `integrity_check` → hash-chain verify to
head → sweep `blobs/**/.tmp-*` and root `.tmp-*` → compare snapshot head vs
DB head, regenerate `manifest.json` if different → expire nothing
automatically (pending rows older than head-moved are left for the user to
reject; they commit-fail with `E_STALE_PLAN` if attempted).

| # | Crash point | DB state | On reopen |
|---|---|---|---|
| 1 | during preview stage execution | no pending row; some CAS blobs | orphans → GC. User re-runs preview |
| 2 | after execute, before pending insert | same as 1 | same as 1 |
| 3 | during pending insert txn | rollback ⇒ no row (or full row) | preview either absent or intact+committable-if-head-unchanged |
| 4 | during CAS put for commit-bound blobs | blobs pre-date txn; tmp swept | blobs without rows = GC garbage; project unchanged |
| 5 | mid commit txn (before COMMIT) | rollback journal restores pre-txn state; head unchanged; pending row intact | user can retry commit — identical result (deterministic recheck) |
| 6 | after COMMIT, before snapshot regen | DB ahead of `manifest.json` | snapshot regenerated on open; DB authoritative |
| 7 | during snapshot write | old snapshot intact (atomic replace + dir fsync) | regenerated on open if head differs |
| 8 | power loss | DELETE-journal + FULL sync + blob/dir fsyncs (§ project-format §4) | acknowledged commits survive whole; nothing half-applied |
| 9 | crash during GC `--apply` | files deleted, rows deleted in one txn after | worst case: rows pointing at deleted files → verify reports them by hash; GC is only run on quiesced projects, and candidates were unreachable by construction |

## 5. Prune (orphan-branch removal) and GC interplay

Two distinct explicit operations, both dry-run-first:

1. **Prune branches:** delete `ops` rows not on the genesis→head chain
   (and their exclusive blobs via GC root recomputation). This is the
   replacement for PoC truncation — same effect, but deliberate and
   reported. `sement prune --dry-run` (default) lists rows/blobs/bytes;
   `--apply` executes in one transaction.
2. **GC:** mark-sweep of CAS files with no DB reference
   (`project-format.md` §6). Runs independently; after a prune it reclaims
   the branch blobs.

Neither runs implicitly. Undo safety is therefore never time-limited by the
system — only by the user's explicit prune.

## 6. Reproducibility record

Every op row is a complete replay recipe. Fields persisted (all on the op):

| Field | Role |
|---|---|
| `params` (effective, post-default, post-forcing) | exact inputs |
| `seed` | provider seed (SD/LaMa determinism input) |
| `plan_hash`, `op_hash`, `parent_hash` | integrity + chain |
| `input_blob`, `output_blob`, `affected_blob`, `stage_blobs` | byte-level before/after + per-stage sets |
| `providers_used`, `stage_providers`, per-stage `metrics` incl. model sha256 (`model_index_sha256`, `model_sha256`) and HF revision where known | which code+weights produced it |
| `actor`, `confirm_degraded`, `degraded`, `degraded_reasons`, `endpoint_error_px` | human decisions + quality state |
| `ts` | wall time (audit only; never an input) |

Replay contract: re-executing the recorded plan (same params/seed/providers)
from `input_blob` reproduces `output_blob` **byte-identically for
deterministic providers** (`core-*`, `classical-telea` — measured S10).
For learned providers, replay requires the same recorded model hash;
cross-version bit-exactness is explicitly not promised, and op records say
which weights produced the result so divergence is diagnosable rather than
mysterious.

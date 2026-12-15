# ADR-0006: Hybrid SQLite + CAS storage (project.db authoritative, manifest.json generated)

- Status: Accepted (target design for production v2; adoption point M0)
- Date: 2026-12-15

## Context

The PoC stores all project state in a single `manifest.json` plus SHA-256 CAS
blobs (`src/sement/store.py`). Weaknesses measured in code review:

- `manifest.json` is written by non-transactional whole-file replace; there is
  no multi-row atomicity (op + region updates + head move cannot commit
  together), so crash windows can leave a manifest describing an op whose
  region updates never landed.
- `_atomic_write_bytes` fsyncs the temp file but never the parent directory
  after `os.replace` — a power loss can lose the rename itself despite ACKed
  writes.
- Whole-file rewrite on every save is O(project) per op; pending previews live
  in a loose `pending.json` outside the manifest's (already weak) atomicity.
- Queries the product needs (chain walk, branch children, GC root set,
  pending-by-head) are all hand-rolled scans over JSON.

Requirements: single-file project copyability (zip/folder sync must never lose
committed state), crash-atomic multi-row commits, hash-chained op history,
and a human-readable export. Target hardware/filesystem: local Linux desktop.

## Decision

1. **Hybrid storage.** `project.db` (SQLite) is the **authoritative** store:
   `journal_mode=DELETE`, `synchronous=FULL`, `PRAGMA user_version=2`.
   Tables: `meta`, `blobs`, `characters`, `regions`, `relations`, `ops`,
   `pending`, `analyses` (`docs/production/architecture/project-format.md`).
2. **CAS unchanged.** Blobs stay as files under `blobs/<hh>/<rest>`
   (SHA-256-named, byte-compatible with v1). SQLite references them by hash;
   bytes never go inside the DB.
3. **Write order: blob-fsync → DB-txn.** CAS put = tmp write + file fsync +
   `os.replace` + **directory fsync** (the PoC fix). Only then does the DB
   transaction referencing the blob commit. A DB row therefore never points
   at a non-durable file; the reverse (durable blob, no row) is GC garbage.
4. **`manifest.json` becomes a generated snapshot**, regenerated from the DB
   after every committed mutation (same tmp+fsync+replace+dir-fsync).
   Stale-after-crash is OK: open verifies DB head vs snapshot and regenerates.
   DB always wins. Humans/tools keep a JSON view; hand-edits are discarded on
   next regen.
5. **Hash-chained ops.** `op_hash = SHA256(canonical_json({parent_hash, idx,
   type, catalogue_op, plan_hash, region_id, input_blob, output_blob,
   affected_blob, params, seed, actor, confirm_degraded, providers_used,
   degraded}))`; genesis from `SHA256("sement-v2-genesis:"+project_id)`.
   Head pointer in `meta` (`head_op_id`, `head_op_hash`).
6. **WAL rejected.** `journal_mode=WAL` leaves `-wal`/`-shm` sidecars; a
   folder copy or sync-tool snapshot that grabs only `project.db` silently
   loses the newest transactions. DELETE-mode rollback journal is a single
   transient sidecar that is absent when idle — a copied folder is always a
   consistent project.
7. **v1 importer** maps `manifest.json` schema_version 1 → v2 DB in one
   transaction (regions: manual→`accepted`, model→`proposal`; ops linear
   chain incl. redo tail as orphan rows; confidence copied verbatim with
   legacy-alias flag). Forward-only migrations via `user_version`.
8. **Adoption point M0**: hybrid ships with the first production release.
   Until M0 the PoC CAS+manifest format remains the working format (no
   half-migrated hybrid). GC/verify per `project-format.md` §6.

## Alternatives considered

- **CAS-only + manifest.json (status quo), kept indefinitely.** Simpler; the
  oracle reviewer dissented in favour of exactly this, judging it acceptable
  until real triggers appear (see Dissent). Rejected as the *target* because
  M0 must add transactional commit (preview/commit protocol), pending-in-DB,
  and branch-ready history anyway — bolting multi-file atomicity onto JSON
  re-implements a journal badly.
- **SQLite-only (blobs as BLOB columns).** One file, one txn domain — but
  multi-MB image blobs bloat backup/diff/vacuum cycles, lose OS-level dedup
  and external-tool access, and make `project.db` copies slow. CAS files are
  already v1-compatible; rejected.
- **WAL mode.** Better concurrency — irrelevant for a single-writer desktop
  tool, and the sidecar copy hazard is disqualifying (above).
- **Append-only JSONL op log + snapshot.** Crash-tolerant for ops, but region
  state, pending previews, and relations still need a queryable store;
  re-invents SQLite poorly. Rejected.

## Dissent (recorded)

The oracle review dissented from hybrid-as-target: CAS-only + manifest is
**acceptable until triggers fire** — a multi-project library, >10k ops per
project, or concurrent editors — and hybrid's complexity is unjustified
before then. The decision accepts the dissent's trigger list as the revisit
criteria (below) and records that if M0 scope shrinks to a single-project
PoC-plus, CAS-only remains a legitimate fallback. What the dissent does not
change: the directory-fsync fix and the reject-path blob-deletion fix are
needed under either store, and land regardless.

## Consequences

- `sqlite3` stdlib becomes a hard dependency of the storage layer (no new
  package). Storage code splits: CAS file layer (kept, hardened) + DB layer.
- Every mutation path must respect blob-fsync → DB-txn order; code review
  checklist item. `Engine.save()` as a whole-manifest write disappears.
- `manifest.json` readers (tests, tools) must be repointed at the DB or at
  the generated snapshot with staleness awareness.
- Zip export is trivially consistent (DELETE journal, quiesced copy).

## Evidence

- `src/sement/store.py`: `_atomic_write_bytes` (file fsync, no dir fsync);
  CAS layout `blobs/<hh>/<rest>` proven compatible (S10 determinism).
- `src/sement/engine.py`: `commit` saves manifest then drops pending as a
  separate write (crash window this ADR closes); `reject` blob-deletion
  hazard under CAS dedup.
- SQLite DELETE+FULL semantics and WAL sidecar behaviour are documented
  upstream; local verification owed at M0 implementation (copy-folder test).

## Revisit when

- Oracle triggers fire in reverse: if by M0 the product proves single-project
  with small op counts and no concurrent editors, CAS-only may be reinstated
  as target with the fsync fixes kept.
- Multi-project library, >10k ops/project, or concurrent editors: remaining
  hybrid gaps (indexing, lock granularity) get revisited with those pressures
  measured, not before.
- A second writer process (Tauri shell + engine split) needs cross-process
  locking policy beyond single-writer `BEGIN IMMEDIATE`.

# Project format — hybrid SQLite + CAS layout v2

Status: production design v2. Decision record: ADR-0006. Current code:
`src/sement/store.py` (CAS blobs + `manifest.json` only, `_atomic_write_bytes`
fsyncs the file but **not** its parent directory after `os.replace`),
`src/sement/schema.py` (v1 manifest). Both flaws are fixed by this design.

Runtime posture: Python 3.12 engine retained; Rust only Tauri shell + future
PyO3 accelerators on profile trigger with golden parity; no Rust core (see
`editing-pipeline.md` header). `sqlite3` is stdlib Python — no new dependency.

## 1. Directory layout v2

```text
<project>/
  project.db            # SQLite, AUTHORITATIVE state (journal_mode=DELETE, synchronous=FULL)
  manifest.json         # GENERATED snapshot of project.db (human/tool readable; never edited by hand)
  blobs/
    <hh>/               # first 2 hex chars of SHA-256
      <rest>            # remaining 62 hex chars — immutable, content-addressed
  .tmp-*                # transient write files (CAS put / manifest regen); swept on open
```

Rules:

- **No loose preview files, no `pending.json`.** Preview results, stage
  blobs, masks, images: all CAS blobs. Pending previews are rows in the
  `pending` table (§2), replacing the PoC's loose `pending.json` file.
- CAS layout is byte-compatible with v1 (`blobs/<hh>/<rest>`, SHA-256 of
  content), so the v1 importer (§5) reuses existing blob files in place.
- `manifest.json` is a derived snapshot, regenerated after every committed
  mutation. It may be stale after a crash (§4); readers that need truth read
  `project.db`. It exists because humans, diffs, and simple tools want JSON —
  the PoC's mistake was making it the only copy.

## 2. SQLite schema

`PRAGMA user_version = 2` is the schema version (§5). Journal discipline:
`journal_mode=DELETE` (rollback journal), `synchronous=FULL`,
`foreign_keys=ON`. **WAL is rejected**: `-wal`/`-shm` sidecars mean a copied
project folder can silently lose the newest transactions (copy hazards under
sync/backup tools that grab only `project.db`) — see ADR-0006.

```sql
CREATE TABLE meta (
    key            TEXT PRIMARY KEY,
    value          TEXT NOT NULL
);
-- keys: project_id, schema_version(=2 via user_version too), source_blob,
-- source_width, source_height, source_kind, rights_note,
-- clean_plate_blob (nullable), head_op_id (nullable = genesis),
-- head_op_hash, created_ts, app_version

CREATE TABLE blobs (
    hash           TEXT PRIMARY KEY,      -- = CAS filename
    size_bytes     INTEGER NOT NULL,
    created_ts     TEXT NOT NULL
);
-- registry of CAS blobs known to the DB; CAS files are the bytes,
-- this table is the GC root set's index (see §6)

CREATE TABLE characters (
    id             TEXT PRIMARY KEY,      -- uuid4 hex for new rows; v1 ids preserved on import
    label          TEXT NOT NULL,
    bbox           TEXT NOT NULL          -- JSON [x0,y0,x1,y1]
);

CREATE TABLE regions (
    id             TEXT PRIMARY KEY,      -- uuid4 hex (new) — engine-generated, §3
    character_id   TEXT REFERENCES characters(id),
    label          TEXT NOT NULL,
    custom         INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL CHECK (status IN
                     ('proposal','accepted','rejected','superseded')),
    scope          TEXT NOT NULL CHECK (scope IN ('character','scene')),
    mask_blob      TEXT NOT NULL REFERENCES blobs(hash),
    bbox           TEXT NOT NULL,         -- JSON
    depth_rank     INTEGER NOT NULL DEFAULT 0,
    visible        INTEGER NOT NULL DEFAULT 1,
    occluded_by    TEXT NOT NULL DEFAULT '[]',  -- JSON list of region ids
    confidence_detection   REAL,           -- NULL-able, kept SEPARATE (ADR-0007)
    confidence_label       REAL,           -- NULL for all v2 drafts; legacy values only from v1 import
    confidence_mask_iou_pred REAL,         -- diagnostic only, never gated on
    appearance     TEXT,                   -- JSON or NULL
    stale          INTEGER NOT NULL DEFAULT 0,   -- advisory cache; geometry_head_op is authoritative
    geometry_head_op INTEGER NOT NULL DEFAULT -1,-- op index of last op whose affected_expanded intersected this mask; -1 = source
    provenance_source TEXT NOT NULL,       -- manual|model|…
    provenance_provider_id TEXT NOT NULL,
    provenance_provider_version TEXT NOT NULL,
    provenance_params_hash TEXT NOT NULL,
    provenance_op_id TEXT
);
-- derived_from is NOT a column: the relations table is the single source (§3).
-- Region records expose derived_from by joining relations.

CREATE TABLE relations (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    type           TEXT NOT NULL CHECK (type IN ('PART_OF','OCCLUDES','DERIVED_FROM')),
    from_id        TEXT NOT NULL REFERENCES regions(id),
    to_id          TEXT NOT NULL REFERENCES regions(id),
    UNIQUE (type, from_id, to_id)
);
-- PART_OF: region -> character-scope parent region (or character pseudo-target stored as character id in to_id when no parent region exists)
-- DERIVED_FROM: corrected/superseding region -> its source region
-- OCCLUDES mirrors regions.occluded_by (kept in sync in the same txn; relations is authoritative on conflict)

CREATE TABLE ops (
    op_id          TEXT PRIMARY KEY,      -- uuid4 hex
    parent_id      TEXT REFERENCES ops(op_id),   -- NULL only for first op
    parent_hash    TEXT NOT NULL,
    op_hash        TEXT NOT NULL UNIQUE,
    idx            INTEGER NOT NULL,       -- linear display index along its branch position at commit time
    type           TEXT NOT NULL,          -- color|warp|fill
    catalogue_op   TEXT NOT NULL,
    plan_hash      TEXT NOT NULL,
    region_id      TEXT REFERENCES regions(id),
    input_blob     TEXT NOT NULL REFERENCES blobs(hash),
    output_blob    TEXT NOT NULL REFERENCES blobs(hash),
    affected_blob  TEXT REFERENCES blobs(hash),  -- affected_expanded
    stage_blobs    TEXT NOT NULL DEFAULT '{}',   -- JSON {set_name: blob}
    uncertainty_blob TEXT,                 -- DEPRECATED alias (= stage_blobs.holes), v1-reader compat
    params         TEXT NOT NULL DEFAULT '{}',   -- JSON, effective params
    seed           INTEGER,
    actor          TEXT NOT NULL DEFAULT 'user',
    confirm_degraded INTEGER NOT NULL DEFAULT 0,
    providers_used TEXT NOT NULL DEFAULT '[]',   -- JSON list
    stage_providers TEXT NOT NULL DEFAULT '{}',  -- JSON {stage: provider_id}
    degraded       INTEGER NOT NULL DEFAULT 0,
    degraded_reasons TEXT NOT NULL DEFAULT '[]', -- JSON codes
    endpoint_error_px REAL,
    metrics        TEXT NOT NULL DEFAULT '{}',   -- JSON (incl. affected_expanded breakdown, SD safety fields)
    ts             TEXT NOT NULL
);
CREATE INDEX ops_parent ON ops(parent_id);

CREATE TABLE pending (
    result_id      TEXT PRIMARY KEY,
    result_json    TEXT NOT NULL,          -- full Result record v2 (editing-pipeline §3.3)
    plan_hash      TEXT NOT NULL,
    head_op_hash   TEXT NOT NULL,
    created_ts     TEXT NOT NULL
);

CREATE TABLE analyses (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    provider_id    TEXT NOT NULL,
    labels         TEXT NOT NULL,          -- JSON list (requested prompts)
    threshold      REAL NOT NULL,
    region_ids     TEXT NOT NULL,          -- JSON list of region ids created (proposals)
    warnings       TEXT NOT NULL DEFAULT '[]',  -- incl. <0.35 detection warnings, single-figure note
    ts             TEXT NOT NULL
);
```

Notes:

- `meta.head_op_id` / `meta.head_op_hash` are the head pointer. `head_op`
  (integer) in the manifest snapshot is derived by walking the chain.
- All JSON-in-TEXT columns are written with canonical JSON (sorted keys) so
  hashes over them are stable.
- `blobs` table rows are inserted in the same transaction as the rows that
  reference them (§4 write order) — a blob file without a DB row is GC-eligible
  garbage, never a correctness problem.

### Hash chain

```text
genesis_hash = SHA256("sement-v2-genesis:" + project_id)
op_hash      = SHA256(canonical_json({
                 parent_hash, idx, type, catalogue_op, plan_hash, region_id,
                 input_blob, output_blob, affected_blob, params, seed, actor,
                 confirm_degraded, providers_used, degraded }))
row.parent_hash = parent op's op_hash (or genesis_hash for the first op)
```

Verification walks `parent_id` links from genesis to `meta.head_op_id`,
recomputes each `op_hash`, and checks the tip equals `meta.head_op_hash`.
Any mismatch ⇒ project is reported corrupt with the first broken `op_id`;
no silent repair.

## 3. Region v2 (binding semantics)

| Field | Rule |
|---|---|
| `id` | engine-generated `uuid4().hex`. Never `region-{n}` for new rows (PoC analyse bug: sequential ids collided and were suffix-patched). v1 ids are preserved verbatim on import. |
| `status` | `proposal` (analyse output, unusable as edit target) \| `accepted` (only legal edit target) \| `rejected` (user discarded proposal) \| `superseded` (replaced by a correction) |
| `scope` | `character` (part of a character) \| `scene` (background/plate-level region). Scene-scope regions are the legal targets for vacated-reveal reasoning and may carry the clean plate association |
| `derived_from` | exposed on the region record; persisted **only** as a `relations` row `(DERIVED_FROM, this_region, source_region)`. Relations table is the single source of truth — no second column to drift |
| `geometry_head_op` | index of the last committed op whose `affected_expanded` intersected this region's mask at commit time; `-1` = source geometry. Set at commit; read to decide staleness of appearance/geometry caches |
| `mask_blob` | immutable. Corrections create a **new** region (new uuid, new mask blob) with `derived_from` pointing at the old one; the old region's status becomes `superseded`. Finite exception: none. Masks are never edited in place |
| `confidence.*` | three separate nullable fields (ADR-0007). v2 drafts: `label = NULL` always. Manual: all NULL |

**Analyse appends proposals only.** `Engine.analyse` fix (PoC bug: `analyse`
replaces `self.manifest.regions = regions`, destroying accepted/manual
regions — previous regions survive only as JSON in the analyses record, not
as operable rows): v2 analyse inserts new `status='proposal'` rows, leaves
every existing row untouched, and records the run in `analyses`. Accepting a
proposal (`status: proposal → accepted`) is an explicit user action, its own
tiny transaction. Rejecting sets `status='rejected'` (row kept for audit/GC
roots; mask blob stays until GC).

**Accepted-only edit targets.** `build_plan` requires `status='accepted'`
(`E_INVALID_REGION` otherwise) and `region_id` (ADR-0010 Identify).

**Corrections supersede.** Fixing a wrong mask (the common case: 60.1%
wrong-box rate in validation-2) = new region + `DERIVED_FROM` relation +
status flips (`old → superseded`, `new → accepted` on user confirm), all in
one transaction. `provenance_op_id` may point at the analyse run.

## 4. Write order, atomicity, crash windows

Commit path (single-writer transaction scope in `history-and-transactions.md`):

```text
1. CAS put each new blob: write blobs/<hh>/.tmp-<uuid>, fsync(file),
   os.replace -> blobs/<hh>/<rest>, fsync(directory blobs/<hh>)
   (first blob in a new <hh>: fsync(blobs/) after mkdir)
2. BEGIN IMMEDIATE; insert blobs rows + op/region/relations rows;
   update meta.head_op_id/head_op_hash; COMMIT (journal_mode=DELETE, synchronous=FULL)
3. Regenerate manifest.json from DB: tmp file, fsync, replace, fsync(project dir)
```

Directory fsync after `os.replace` is the fix for the PoC defect:
`store._atomic_write_bytes` fsyncs the temp file but never the containing
directory, so a power loss can lose the rename itself and resurrect the old
manifest (or lose a just-committed blob file) despite "successful" writes.

| Crash point | State on reopen |
|---|---|
| during step 1 (blob tmp) | `.tmp-*` orphan in `blobs/<hh>/`; swept on open. No DB reference. |
| between step 1 and 2 | complete CAS blobs with no DB row → GC garbage (§6), project unchanged |
| during step 2 | rollback journal recovers; either fully committed or not at all |
| between step 2 and 3 | DB is ahead; `manifest.json` stale. Open procedure verifies (§6) and regenerates the snapshot. DB wins, always |
| during step 3 | old snapshot intact (atomic replace) or new one complete; DB unaffected |
| power loss any time | directory fsyncs in steps 1 and 3 mean acknowledged writes survive; unacknowledged work is absent, never half-present |

The invariant: **blob-fsync → DB-txn**. A DB row never references a blob file
that was not durably fsynced first.

## 5. Schema versioning, migrations, v1 importer

- Version lives in `PRAGMA user_version` (v2 = `2`) and mirrors
  `meta.schema_version`.
- Migrations are **forward-only**, numbered, in code
  (`migrate_v2_to_v3`, …), each in one transaction, each refusing to run on a
  DB newer than the binary. No downgrade path; downgrade = restore backup.
- Opening a v1 project runs the **v1 importer** (once, transactional):
  1. read `manifest.json` (`schema_version: 1`); CAS blobs already compatible — verify each referenced blob exists, register in `blobs` table;
  2. `characters` rows copied verbatim (v1 ids preserved);
  3. `regions`: `status = accepted` if `provenance.source == "manual"`, else
     `proposal` (conservative: v1 analyse outputs were never human-confirmed;
     masks are preserved, nothing is deleted); `scope = character` if
     `character_id` else `scene`; `derived_from = NULL` (no v1 relation data
     beyond `occluded_by`, which maps to `OCCLUDES` relations);
     `geometry_head_op` = last v1 op index whose `affected_blob` intersects
     the mask, else `-1`; confidence fields copied verbatim, including legacy
     `label == detection` aliasing (flagged in UI as legacy — ADR-0007);
  4. `ops`: linear chain in index order; `parent_id` linked sequentially,
     **including the redo tail** (v1 `head_op < len(ops)-1` rows become
     orphan-branch rows, preserved — importer must not truncate); hashes
     recomputed; `stage_blobs` derived (`{}`, plus `holes` from
     `uncertainty_blob` when present); `affected_blob` kept as-is (note: v1
     warp affected excludes vacated-only pixels — recorded, not rewritten);
  5. `meta`: `project_id` preserved; head set from v1 `head_op`; genesis
     hash computed; `clean_plate_blob = NULL` (v1 has no such concept);
  6. regenerate `manifest.json` snapshot from the new DB. Original v1
     `manifest.json` is left untouched until snapshot regen replaces it —
     the importer writes the v2 snapshot to `manifest.json` only after the
     DB transaction commits, and keeps no backup copy (the DB now holds
     everything the v1 manifest held).

## 6. Integrity verification and GC

**Verify** (on open, cheap enough to always run; full mode via
`sement verify`): `PRAGMA integrity_check`; hash-chain walk genesis→head
(§2); every referenced blob exists and hashes to its name (existence always;
content hash in full mode); `manifest.json` snapshot vs DB head — mismatch
regenerates the snapshot. Verify never mutates the DB.

**GC — mark-sweep, dry-run by default:**

- Roots: `meta.source_blob`, `meta.clean_plate_blob`, every `regions.mask_blob`
  (all statuses — rejected/superseded rows keep their masks until the rows
  themselves are pruned by an explicit action), every blob referenced by any
  `ops` row (including orphan-branch ops, which are live history until
  pruned — see `history-and-transactions.md`), every blob referenced by
  `pending` rows, `stage_blobs` of all the above.
- Mark: walk roots. Sweep candidates: CAS files not in the mark set, plus
  `.tmp-*` orphans.
- `sement gc` prints candidates with sizes and **deletes nothing**.
  `sement gc --apply` deletes swept blob files and their `blobs` rows in one
  DB transaction (files first, then rows — a crash between leaves rows
  pointing at missing files, which verify reports; reverse order could hide
  live-but-unindexed blobs).
- **Reject-path fix (binding):** the PoC `Engine.reject` deletes a preview's
  blobs when they are not in a manifest-computed referenced set. That is
  unsafe under CAS dedup: identical bytes shared with another pending result
  or a redo-tail op can be deleted from under a live reference (the PoC set
  covers committed ops but not other pending results). v2: **reject never
  deletes blobs.** It drops the `pending` row only. Reclamation is GC's job,
  with the full root set including pending rows.

## 7. Portability

- **Export:** `sement export project.zip` — zip of the project directory
  (`project.db`, `blobs/`, `manifest.json`). Because journal mode is DELETE
  and state is committed transactionally, a quiesced copy is always
  consistent; no `-wal` sidecar can be missed. On import of a zip: verify
  (§6), regenerate snapshot if needed.
- **Missing-provider usability:** opening/viewing/exporting a project never
  loads a provider. Registry status is metadata only. A project whose ops
  used `sd-inpaint` opens, renders its head image, exports PNG, and accepts
  base-bundle ops (`core-color`, `core-warp`, `classical-telea`, `manual`)
  on a machine with no generative extra installed. History shows the
  provider ids from the op records regardless of local availability.
- **Determinism:** core ops are deterministic; replaying a plan from its
  recorded params/seed through base providers reproduces `output_blob`
  (validation S10 sha256 match). Learned providers record model sha256 +
  seed; bit-exact replay is not promised across model versions.

## 8. Example `manifest.json` snapshot (design example)

Generated from `project.db`; labelled illustrative — field values invented,
shape binding. `regions[].derived_from` is materialised from `relations`.

```json
{
  "schema_version": 2,
  "project_id": "9f2c…(uuid4 hex)",
  "source": {"blob": "ab12…", "width": 512, "height": 512, "kind": "pixel_art", "rights_note": "", "clean_plate_blob": null},
  "characters": [{"id": "c001…", "label": "character", "bbox": [40, 30, 470, 490]}],
  "regions": [
    {"id": "7d3e…", "character_id": "c001…", "label": "arm_right", "custom": false,
     "status": "accepted", "scope": "character", "derived_from": null,
     "mask_blob": "e5f6…", "bbox": [300, 120, 470, 260], "depth_rank": 0, "visible": true,
     "occluded_by": [], "geometry_head_op": 2, "stale": false,
     "confidence": {"detection": 0.61, "label": null, "mask_iou_pred": 0.982},
     "appearance": {"mean_lab": [54.1, 2.0, -3.5], "dominant_lab": [], "lum_mean": 120.0, "lum_std": 18.0},
     "provenance": {"source": "manual", "provider_id": "manual", "provider_version": "1", "params_hash": "…", "op_id": null}}
  ],
  "relations": [{"type": "PART_OF", "from": "7d3e…", "to": "c001…"}],
  "analyses": [{"provider_id": "grounding-sam", "labels": ["arm_right"], "threshold": 0.25, "region_ids": ["b1a0…"], "warnings": [], "ts": "2026-12-15T00:00:00+00:00"}],
  "ops": [
    {"op_id": "aa01…", "index": 0, "parent_id": null, "parent_hash": "genesis…", "op_hash": "ff90…",
     "type": "color", "catalogue_op": "color.recolour", "plan_hash": "…", "region_id": "7d3e…",
     "input_blob": "ab12…", "output_blob": "cd34…", "affected_blob": "ef56…",
     "stage_blobs": {}, "uncertainty_blob": null,
     "params": {"target_hex": "#3366cc", "strength": 1.0, "feather_px": 2.0},
     "seed": null, "actor": "user", "confirm_degraded": false,
     "providers_used": ["core-color"], "stage_providers": {},
     "degraded": false, "degraded_reasons": [], "endpoint_error_px": null,
     "metrics": {"affected_expanded": {"source": 5120, "destination": 0, "holes": 0, "vacated": 0, "reconstruction": 0, "feather_ring": 210, "total": 5330}},
     "ts": "2026-12-15T00:01:00+00:00"}
  ],
  "head_op": 0,
  "head_op_id": "aa01…",
  "head_op_hash": "ff90…"
}
```

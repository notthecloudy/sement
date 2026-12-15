# Production architecture — domain model

Status: **target** (schema v2). Current code is schema v1
(`src/sement/schema.py`); v1→v2 mapping in
[region-and-structure-model.md §9](region-and-structure-model.md).
Decisions: ADR-0005 (region lifecycle), ADR-0004 (runtime).

## 1. Entities

| Entity | Definition | Persisted where |
|---|---|---|
| **Project** | One source image + characters + regions + ops history. `project_id` (legacy v1: 32-hex; new: UUID string — both accepted, never rewritten by migration), `schema_version=2`, `source`, `head_op` | `project.db` (authoritative) + `manifest.json` snapshot |
| **SourceImage** | Immutable original bytes: CAS `blob`, `width`, `height`, `kind` (`photo|pixel_art|illustration|render|…`), `rights_note`. Never mutated; edits produce new blobs via ops | CAS blob + Project row |
| **Character** | A figure in the image: `id`, `label`, `bbox [x0,y0,x1,y1)`. Scene content is **not** a fake Character (region `scope=scene`, `character_id=null`) | DB |
| **Region** | One immutable mask record (see region model for the full field table): engine-minted `id`, `label`, `custom`, `mask_blob`, `bbox`, `status`, `scope`, `character_id?`, `confidence`, `appearance?`, `provenance`, `stale` cache, `geometry_head_op`, derived caches | DB row + mask CAS blob |
| **Proposal** | **Not a separate table.** A Proposal is a Region with `status=proposal` (plus its provenance). APIs surface proposals as proposals; acceptance is a status transition on the same record — one source of truth, no dual-store drift | DB (same row) |
| **Selection** | Ephemeral, resolved at plan time: `{region_id}` xor `{character_id?, label}` resolved to a concrete accepted region ID list, captured into the Plan. Selections are not persisted except as frozen into a Plan/OpRecord | Memory → Plan |
| **Plan** | Immutable intent: `plan_id` (hash-derived today; retained), `op_type`, resolved `region_id`, `character_id/label` snapshot, `params`, `provider_id`, `seed`, `actor`, `head_op`, `input_blob`, `plan_hash`, affected-area pre-check (`affected_fraction`, `mask_pixels`) | Returned to caller; persisted into OpRecord at commit |
| **Result** (preview) | Execution output before commit: `preview_blob`, `candidate_blob`, `affected_blob`, `uncertainty_blob`, stage-set refs, `metrics` (incl. `outside_diff`), `degraded` + `degraded_reasons`, `actual_provider`, `actor`, pending until commit/reject. A degraded result commits only with persisted `confirm_degraded=true` (`E_DEGRADED_UNCONFIRMED` otherwise — M0 gate reversing PoC silent degraded commit) | CAS blobs + pending record (today `pending.json`; M0 moves pending into DB) |
| **Operation / OpRecord** | Committed history entry: `index`, `type`, `plan_hash`, `parent_id`, `prev_hash`, `op_hash`, `input_blob`, `output_blob`, `affected_blob`, `uncertainty_blob`, stage blobs (below), `params`, `seed`, `providers_used`, `degraded`, `metrics`, `actor`, `ts`. Append-only; undo/redo move `head_op`, they never delete ops (commit-after-undo truncates the redo tail — retained PoC semantics, recorded as a new branch point `parent_id` keeps the discarded tail's parentage honest in the chain input) | DB chain |
| **StageSet** | Typed pixel sets produced during a structural/preview execution: `hole` (destination pixels the warp could not fill), `vacated` (source footprint no longer covered), `footprint` (destination footprint), `uncertainty` (feather/alpha fringe). Stored as CAS blobs referenced from the OpRecord/Result stage fields. **Transient**: stage sets never become regions unless the user explicitly accepts a copy as a new region record (FR-SEL-4) | CAS blobs via OpRecord |
| **Provider** | Registry entry: `id`, `kind` (`segment|inpaint|color|warp`), `version`, `licence_spdx`, `vram_estimate_mb`, `status`, `reason` — exactly today's `ProviderInfo` (`providers/base.py:8-46`), retained verbatim | Code/registry, not project DB |
| **ModelAsset** | External weight file(s) for a provider: user-configured path, recorded SHA-256 + byte size, licence, source note. Lives **outside** the project; referenced by provider config/env only. Recorded hashes today: LaMa only (92,591,623 B); GDINO/SAM2/SD hashes are a recording task at the M2 licensing gate (provenance honesty, not invention) | User config / env (`SEMENT_*_MODEL`) |

## 2. Lifecycle states

### Region

```text
proposal ──accept──▶ accepted ──corrected/merged/split-over──▶ superseded
    │                    ▲
    └──reject──▶ rejected │ (terminal; retained for audit, never an op target)
                          │
manual import/create ─────┘ (enters directly as accepted)
```

- `proposal`: created by `analyse()` (FR-UND-1) or by an agent draft.
  Never an op target. Carries provenance + raw scores + analyse-time
  warnings (<0.35 detection ⇒ warning text only, no stored band).
- `accepted`: the only op-targetable state. `build_plan`/`execute`
  reject anything else with `E_INVALID_REGION`.
- `superseded`: replaced by a newer accepted record via `SUPERSEDES`.
  Retained forever (audit + undo of the correction decision); never a
  target; excluded from default label+character resolution.
- `rejected`: proposal the user declined. Retained (with rejection
  actor/ts in provenance extensions) so re-running `analyse` does not
  resurrect identical drafts silently; never a target.
- `stale` (orthogonal cache, not a status): `geometry_head_op` predates
  a committed op whose affected set intersects this mask. Computed and
  persisted (compatibility with v1's boolean). Stale accepted regions
  are refused at plan time (`E_STALE_PLAN`) until re-verified/re-masked
  (which creates a derived record — see region model §7).

### Plan / Result

```text
(intended) ─build_plan─▶ Plan ─execute/preview─▶ Result(pending)
Result(pending) ─commit─▶ OpRecord appended, head advances
Result(pending) ─reject─▶ discarded (+ unreferenced blobs GC-able)
Plan/Result at wrong head_op ─▶ E_STALE_PLAN (no execution, no commit)
```

### Project

`manifest-only` (v1/import fallback) → `hybrid` (M0 target) is a storage
state, not a user-visible lifecycle; the importer (FR-STO-6) performs it
and reports it.

## 3. Invariants

1. **Preservation.** For every committed op:
   `outside_diff(input, output, affected) == 0`. Checked engine-side on
   every execute; failure aborts before commit. (Demonstrated.)
2. **Source immutability.** The source blob and every region mask blob
   are write-once. No code path overwrites a CAS blob (content-addressed
   by construction) or edits a mask record's blob reference.
3. **Accepted-only targets.** Ops target `status=accepted` regions
   only. Proposal status — not any score — is the gate.
4. **No score gating of accepted regions.** `detection`/`label`/
   `mask_iou_pred` never block `build_plan` on an accepted region.
   (Supersedes PoC `CONFIDENCE_GATE=0.45` plan gate; see confidence
   policy §5.)
5. **Blob-before-ref.** Blob fsync (+ directory fsync after rename)
   precedes the DB transaction that references it. Crash ⇒ orphan
   blob, never dangling ref.
6. **Hash-chain integrity.** Each OpRecord's `op_hash` chains to its
   parent's hash; `verify` recomputes the chain. Head pointer is the
   only mutable history field (undo/redo).
7. **Supersession, never deletion.** Accepted → superseded only via a
   `SUPERSEDES` relation to its replacement; proposals → rejected only
   by explicit reject. Deleting history is GC of unreferenced *blobs*,
   never of records.
8. **Engine-minted identity.** Region/character/op IDs are minted by
   the engine (UUID for new records). Provider/user-supplied IDs are
   provenance data, never keys.
9. **Scope honesty.** `scope=scene` regions carry `character_id=null`;
   no synthetic character is created to satisfy a non-null constraint
   (there is no such constraint in v2).
10. **Snapshot derivability.** `manifest.json` can always be regenerated
    from `project.db` + CAS; if snapshot and DB disagree, DB wins and
    `verify` reports the divergence.

## 4. Identity & referencing rules

- **UUIDs** (new records): `uuid4` string form for region IDs. Legacy
  v1 IDs (`region-3`, `character-9f2…`, 32-hex `project_id`) are
  preserved verbatim by migration and remain valid keys — identity is
  the string, format is not enforced beyond non-empty uniqueness.
- **CAS hashes**: SHA-256 hex of blob bytes, path `blobs/<hh>/<rest>`
  (existing layout retained). A reference is valid iff the file exists
  and its hash recomputes on `verify`.
- **Lineage**: `derived_from: [region_id…]` on the record is the
  denormalised projection of its `DERIVED_FROM` relations;
  `SUPERSEDES` relations encode replacement. Relations are
  authoritative for graph queries; `derived_from` must equal the
  relation targets (written in the same transaction, checked by
  `verify`).
- **Op linkage**: `parent_id` = previous head's `op_hash` anchor
  (index retained for v1 compat); `source_head_op` in proposal
  provenance = head index the mask was segmented against;
  `source_image_hash` = CAS hash of that head image — a proposal whose
  `source_image_hash` ≠ current head hash is display-flagged
  ("segmented against an older image"), accepted-region staleness
  rules still decide targetability.
- **Actor**: `actor: user|agent` on Plan, Result and OpRecord (new in
  production; PoC records have no actor — migration stamps legacy ops
  `actor=user` with a `legacy` provenance note, since PoC had no agent
  commit path distinct from CLI/MCP-user… MCP PoC commits are stamped
  `agent` only where the tool call carried an agent identity; default
  migration value is documented per-record, never silently `user` for
  MCP-originated ops the PoC cannot attribute. Simplest honest rule:
  legacy ops get `actor=legacy_unknown` until attributed.)

## 5. Confidence policy (domain consistency)

Binding evidence: [confidence-calibration.md](../../validation-2/confidence-calibration.md).

- Fields stay separate forever: `detection`, `label`, `mask_iou_pred`.
  Never merged into one float; never presented as independent
  corroboration.
- **Legacy aliasing (documented, not repeated):** PoC grounding-sam
  wrote `Confidence(detection=score, label=score, …)`
  (`grounding_sam.py:446`). Legacy records keep both values; schema
  docs/API descriptions must state `label == detection` for those
  records. **New** grounding drafts write `label=None` (provider stops
  aliasing at the source, FR-PRV-4).
- `mask_iou_pred` is diagnostic-only (box–mask fit; median identical
  for correct/wrong rows, 0.981934). Forbidden in gating: enforced by
  a lint/test guard (M0) scanning plan/gate code paths.
- Accepted regions are not score-gated (invariant 4). Detection <0.35
  produces an analyse-time warning string only — no stored band. Note
  the deliberate divergence from the calibration lane's provisional
  "0.45 refuse-unless-confirmed floor": with an explicit human accept
  transition, a second score gate adds friction without evidence
  (the 0.45 line's eval precision was 0.481). The gate that exists is
  status. (Recorded disagreement — see overview evidence table.)
- Any future band requires `{stratum, n, precision, coverage,
  dataset_hash}` at much larger n, balanced across strata (score
  scales differ: COCO median detection ≈0.9 vs render3d ≈0.42).

## 6. Example project data (schema v2 — design example)

Illustrative only: hashes truncated/placeholder, IDs shown in new UUID
form. This is a design example, **not** a generated project file.

```json
{
  "schema_version": 2,
  "project_id": "3f8a2c1e-0000-4000-8000-000000000001",
  "source": {
    "blob": "9b71…(sha256 of source bytes)…c2",
    "width": 1280,
    "height": 1920,
    "kind": "illustration",
    "rights_note": "example only"
  },
  "characters": [
    { "id": "7c9e…(uuid)…01", "label": "character", "bbox": [210, 140, 1010, 1780] }
  ],
  "regions": [
    {
      "id": "a111…(uuid)…01",
      "character_id": "7c9e…(uuid)…01",
      "label": "hair",
      "custom": false,
      "status": "accepted",
      "scope": "character",
      "mask_blob": "44d0…(sha256)…91",
      "bbox": [250, 140, 640, 520],
      "depth_rank": 1,
      "derived_depth_note": "cache; recomputed from relations",
      "visible": true,
      "occluded_by": [],
      "derived_from": [],
      "geometry_head_op": -1,
      "stale": false,
      "confidence": { "detection": null, "label": null, "mask_iou_pred": null },
      "appearance": { "mean_lab": [62.1, 4.2, -8.9], "dominant_lab": [], "lum_mean": 88.4, "lum_std": 21.0 },
      "provenance": {
        "source": "manual",
        "provider_id": "manual",
        "provider_version": "1",
        "prompt": null,
        "source_head_op": -1,
        "source_image_hash": "9b71…(source)…c2",
        "params_hash": "…",
        "op_id": null
      }
    },
    {
      "id": "a222…(uuid)…02",
      "character_id": "7c9e…(uuid)…01",
      "label": "arm_left",
      "custom": false,
      "status": "proposal",
      "scope": "character",
      "mask_blob": "77be…(sha256)…03",
      "bbox": [180, 620, 420, 1180],
      "depth_rank": 0,
      "visible": true,
      "occluded_by": [],
      "derived_from": [],
      "geometry_head_op": 2,
      "stale": false,
      "confidence": { "detection": 0.31, "label": null, "mask_iou_pred": 0.982 },
      "appearance": null,
      "provenance": {
        "source": "model",
        "provider_id": "grounding-sam",
        "provider_version": "1",
        "prompt": "arm left.",
        "source_head_op": 2,
        "source_image_hash": "5aa1…(head at op 2)…77",
        "params_hash": "…",
        "op_id": null
      },
      "_note": "detection 0.31 < 0.35 ⇒ analyse-time warning text; label null (no aliasing); left/right evidence: arm_left correct 1/14 — user must eyeball this proposal"
    }
  ],
  "relations": [
    { "type": "PART_OF", "from": "a111…(uuid)…01", "to": "7c9e…(uuid)…01" }
  ],
  "ops": [
    {
      "index": 2,
      "type": "color",
      "plan_hash": "…",
      "parent_id": 1,
      "prev_hash": "…",
      "op_hash": "…",
      "input_blob": "…",
      "output_blob": "5aa1…(head at op 2)…77",
      "affected_blob": "…",
      "uncertainty_blob": null,
      "stage_blobs": { "hole": null, "vacated": null, "footprint": null },
      "params": { "target_hex": "#3366cc", "strength": 1.0, "feather_px": 2.0 },
      "seed": 0,
      "providers_used": ["core-color"],
      "actor": "user",
      "degraded": false,
      "metrics": { "outside_diff": { "max_absdiff": 0 } },
      "ts": "2026-12-15T00:00:00+00:00"
    }
  ],
  "head_op": 2
}
```

Reading the example: the hair region is manual/accepted (all confidence
fields null — manual has no scores). The `arm_left` proposal is
unaccepted, score 0.31 shown raw, `label=null`, provenance pinned to
the head image it was segmented against. Accepting it after correction
would mint a new accepted record `derived_from=[a222…]` and mark
`a222…` superseded.

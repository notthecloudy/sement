# ADR-0005: Region model v2 — flat records + relations, proposal lifecycle, immutable masks

- Status: Accepted (target design; implemented at M0)
- Date: 2026-12-15
- Supersedes: schema v1 region shape (`src/sement/schema.py:147-194`)
  as the production contract. v1 projects migrate via importer
  (region model §9); v1 remains readable forever.

## Context

Schema v1 regions carry no lifecycle: `analyse()` **replaces** the
whole region set (`engine.py:457`, previous set snapshotted into the
analysis record) — accepted user work can be silently destroyed by
re-running analysis. Structure is half-authored: `depth_rank` and
`occluded_by` are stored fields that `analyse()` writes as `0`/`[]`
unconditionally, relations cover only `PART_OF`/`OCCLUDES`
(`schema.py:174`), and there is no lineage, no scope, and no way to say
"this mask was segmented against head 2".

Evidence forced the lifecycle (all Validation-2, n=143 unless noted):
automatic localisation is **Experimental** — 39.9% correct overall,
15.6% on pixel art, `arm_left` 1/14 (left/right collapse); oracle
(GT-box) median IoU 0.936 vs pipeline 0.287 proves the mask *mechanism*
is sound and the *semantics* are the draft. Confidence cannot gate:
detection Brier 0.2416 ≥ base-rate 0.2397, AUC 0.635; SAM `pred_iou`
Brier 0.5696, AUC 0.545; the documented ≥0.75 auto tier errs 40%
(n=10, eval) and was never implemented in code — only
`CONFIDENCE_GATE = 0.45` (`engine.py:51`) exists, and precision above
0.45 on eval was 0.481. Manual workflow is **Demonstrated**; SD safety
default-on with `E_SAFETY_BLOCKED` is Demonstrated with limitations
(benign C2 false positive). Structural warp: every in-canvas case
limited (holes), LaMa vacated-fill worse than warp-only — stage sets
must be first-class transient data, not region properties.

## Decision

### 1. Keep the flat shape; relations become the single source

`regions[]` records + `relations[]` list stay. Relation types:
`PART_OF`, `OCCLUDES`, `DERIVED_FROM`, `SUPERSEDES`. `depth_rank` and
`occluded_by` become **derived caches** recomputed from relations
(never authored; persisted for snapshot compatibility).

### 2. Lifecycle on the record itself

New fields: `status` (`proposal|accepted|rejected|superseded`),
`scope` (`character|scene`, scene ⇒ `character_id=null` — no fake
character), `derived_from` (list; denormalised projection of
`DERIVED_FROM`), `geometry_head_op` (head index the mask was minted
against). `stale` remains, as a computed+persisted cache
(recompute rule: region-model §7).

- A **Proposal is a Region with `status=proposal`** — no separate
  proposals table (one source of truth; acceptance is a transition).
- `analyse()` **appends proposals only**; it never replaces or
  re-stats accepted regions. (Fixes `engine.py:457`.)
- Manual import/creation = `accepted` directly.
- Correction/merge/split-accept = new record; old record
  `superseded` via `SUPERSEDES`. Masks immutable per record — no
  in-place mask edits anywhere in the system.
- `build_plan`/`execute` reject non-accepted targets with
  `E_INVALID_REGION`; stale accepted targets with `E_STALE_PLAN`.
- Engine mints UUIDs for new records; provider-supplied IDs are
  provenance data only.
- Provider contract gains proposal provenance:
  `{provider_id, provider_version, prompt, source_head_op,
  source_image_hash}` (extends existing `Provenance`).
- Transient hole/vacated/footprint sets live in OpRecord stage blobs,
  never in regions, unless the user accepts a copy as a new region
  (region-model §§5, 7).

### 3. Confidence discipline (consistent with domain-model §5)

`detection`/`label`/`mask_iou_pred` stay separate fields. New grounding
drafts write `label=None` — the PoC alias `label=score`
(`grounding_sam.py:446`) is documented for legacy records and not
repeated. `mask_iou_pred` is diagnostic-only, forbidden in gating
(lint/test guard at M0). Accepted regions are **not** score-gated —
proposal status is the gate; detection <0.35 is an analyse-time warning
string only, no stored band. Any future band must carry
`{stratum, n, precision, coverage, dataset_hash}` from a stratified
calibration at much larger n.

## Alternatives considered

- **Nested tree serialisation** (regions inside parents inside
  characters). Rejected: masks overlap and nest ambiguously
  (accessory over clothing over arm; hair over face), parts can belong
  to several groupings, and lineage is a DAG (merge/split), not a tree.
  A tree would force false single-parent choices or duplicate masks.
- **Graph database / graph store dependency.** Rejected at this scale:
  projects are single-user files; `relations[]` + SQLite (M0 store)
  answers every query this model needs (ancestors, occluders, lineage)
  with stdlib only. Revisit only on the FR-STO-7 triggers
  (multi-project library, >10k ops, concurrent editors).
- **Separate proposals store/table.** Rejected: dual source of truth
  for mask records — the exact drift class (snapshot vs DB, proposal
  vs copy) this model exists to prevent. Status-on-record gives the
  lifecycle with one write path.
- **Mutable masks with undo-stack versions.** Rejected: the current
  `analyse()` replacement bug is this idea's failure mode. Immutable
  records + supersession make "what did I accept?" answerable forever,
  and CAS makes new versions nearly free (unchanged bytes deduplicate).
- **Score-gated acceptance** (revive `CONFIDENCE_GATE` as plan gate, or
  implement the documented 0.75 auto tier). Rejected on evidence:
  §Context numbers. The 0.45 line survives in PoC code only; v2 removes
  it from the accepted path (status is the gate).
- **Keep v1 `depth_rank`/`occluded_by` as authored fields.** Rejected:
  v1 wrote `0`/`[]` unconditionally in `analyse()` — authored-but-
  unwritten fields are lies in the snapshot. Derived caches recomputed
  from relations are checkable by `verify`.

## Consequences

- `analyse()` becomes safe to re-run: worst case is more proposals to
  reject, never lost accepted work. (Regression test required at M0:
  accepted set byte-identical across analyse.)
- Selection ambiguity grows honestly with proposals present — default
  resolution considers `accepted` only; proposal picking is by UUID
  in the UI/agent flow.
- Migration is one-way-door-free: v1→v2 importer preserves IDs/blobs;
  v2 snapshot keeps v1-compatible fields (`depth_rank`, `occluded_by`,
  `stale`) as caches so old readers degrade gracefully.
- Every structural claim is now auditable: lineage via
  `DERIVED_FROM`/`SUPERSEDES`, occlusion/depth recomputed, staleness
  recomputed from the op chain.
- Cost: writers must maintain caches transactionally, and `verify`
  grows teeth (cache drift, dangling lineage, chain breaks are all
  reportable). Accepted as the price of one source of truth.

## Evidence

- Localisation quality + oracle separation + left/right collapse:
  [segmentation-results.md](../validation-2/segmentation-results.md)
  (39.9% correct; pixel 15.6%; `arm_left` 1/14; oracle 0.936 vs 0.287).
- Calibration rejection of score gating:
  [confidence-calibration.md](../validation-2/confidence-calibration.md)
  (Brier/AUC above; ≥0.75 tier 40% eval error, docs-only).
- Structural holes / vacated-fill failure motivating StageSets:
  [structural-editing-results.md](../validation-2/structural-editing-results.md)
  (every in-canvas case `limited`; LaMa vacated MAE 6.80 vs 1.50).
- Preservation invariant held everywhere:
  [validation-2/report.md](../validation-2/report.md) decision gate;
  [final-report.md](../final-report.md) §§1–3.
- Current-code anchors: replacement `engine.py:457`; gate
  `engine.py:51,551-559`; alias `grounding_sam.py:446`; v1 relation
  literal `schema.py:174`; protocols `providers/base.py:50-60`.

## Revisit when

- A stratified calibration at much larger n supports a stored band
  (must carry `{stratum, n, precision, coverage, dataset_hash}`; and
  bands would still be `manual`/`preview-confirm` only until
  precision ≥0.90 at coverage ≥0.10 out-of-sample).
- Multi-character `analyse` lands (per-instance proposals may need a
  `instance_id` on provenance — additive, not a remodel).
- FR-STO-7 scale triggers fire (library / >10k ops / concurrent
  editors) — revisit relations-in-SQLite vs graph store then.
- Amodal/occluded-extent masks become a requirement (would add a
  `mask_kind: visible|amodal` field — designed as additive now,
  deliberately not built).

# Production architecture — region & structure model (schema v2)

Status: **target design** (ADR-0005). Current code: schema v1
(`src/sement/schema.py:147-194`). This doc is the normative field
contract for M0+.

## 1. Shape: flat records + relations (kept)

Regions stay a flat `regions[]` list; structure lives in a parallel
`relations[]` list. No nested tree serialisation, no graph database.
The four relation types are the **single source** for every structural
claim (`depth_rank` / `occluded_by` are derived caches over them):

| Relation | Direction | Meaning |
|---|---|---|
| `PART_OF` | child region → parent region **or** character | The child is a constituent part of the parent (nesting; parent may be a `Character` id) |
| `OCCLUDES` | occluder region → occluded region | The from-region's mask covers part of the to-region in the image (visual stacking) |
| `DERIVED_FROM` | new record → source record(s) | This record's mask/label was produced by transforming the source(s) (correct/merge/split/invert/copy) |
| `SUPERSEDES` | replacement record → replaced record | The from-record replaces the to-record as the live geometry for that lineage; to-record must be `status=superseded` |

Consistency rules (enforced at write, re-checked by `verify`):

- `PART_OF` graph is acyclic; a region may have several parents only
  via explicit multi-parent relations (allowed: a hand mask can be part
  of both `arm` and a sleeve region) — cycles are `E_INVALID_REGION`.
- `SUPERSEDES` is functional per replaced record: at most one live
  replacement chain head per lineage at a time.
- `DERIVED_FROM` targets must exist (any status); `SUPERSEDES` target
  transitions to `superseded` in the same transaction.
- `derived_from[]` on the record **equals** its `DERIVED_FROM` targets
  (denormalised projection; relations authoritative — domain-model §4).

## 2. Region record — full schema-v2 field table

| Field | Type | Req | Semantics |
|---|---|---|---|
| `id` | str (UUID new; legacy preserved) | ✔ | Engine-minted identity. Provider IDs ignored. Immutable |
| `character_id` | str \| null | ✔ | Owning character; `null` iff `scope=scene` |
| `label` | str | ✔ | Semantic label verbatim (`hair`, `arm_left`, custom free text). Left/right suffixes are labels, not interpretations — engine never swaps or mirrors them |
| `custom` | bool | ✔ | `label` ∉ seed set (`is_custom_label`, `schema.py:94-96`). Stored for compatibility; recomputable |
| `status` | `proposal\|accepted\|rejected\|superseded` | ✔ | Lifecycle (domain-model §2). Default for new manual records: `accepted`; for analyse drafts: `proposal` |
| `scope` | `character\|scene` | ✔ | `scene` = background/props/no fake character. `character_id` must be null iff scene |
| `mask_blob` | str (CAS SHA-256) | ✔ | Immutable mask bytes (single-channel PNG semantics as today). Never edited in place |
| `bbox` | `[x0,y0,x1,y1]` ints, `x1/y1` exclusive | ✔ | Tight box of mask (engine computes `max+1` convention, as today) |
| `confidence.detection` | float \| null | – | Detector score for the prompted label, raw. Manual: null |
| `confidence.label` | float \| null | – | **New drafts: null.** Legacy grounding-sam records: `== detection` by construction (`grounding_sam.py:446`) — documented alias, never new behaviour |
| `confidence.mask_iou_pred` | float \| null | – | SAM box–mask fit. Diagnostic-only; forbidden in gating (lint/test guard) |
| `appearance` | object \| null | – | Advisory Lab statistics (`mean_lab`, `dominant_lab`, `lum_mean/std`); null for proposals until computed. Never gates an op |
| `provenance.source` | str | ✔ | `manual\|model\|derived` |
| `provenance.provider_id` | str | ✔ | e.g. `manual`, `grounding-sam` |
| `provenance.provider_version` | str | ✔ | Provider build identifier |
| `provenance.prompt` | str \| null | – | Exact prompt sent (incl. trailing period — F13 fix is provider behaviour, recorded here) |
| `provenance.source_head_op` | int | ✔ | Head index the mask was produced against (−1 = source image) |
| `provenance.source_image_hash` | str | ✔ | CAS hash of that head image |
| `provenance.params_hash` | str | ✔ | Hash of provider params/box/score inputs (existing field, retained) |
| `provenance.op_id` | str \| null | – | Legacy optional link; new records use relations instead |
| `derived_from` | list[str] | ✔ | See §1 consistency rule. `[]` for originals |
| `geometry_head_op` | int | ✔ | Head index at which this mask geometry was valid when minted/captured (−1 = against source, pre-op). Basis of staleness (§7) |
| `stale` | bool | ✔ | **Computed+persisted cache**: true iff any op after `geometry_head_op` has an affected set intersecting this mask. Recomputed at commit and on load; persisted in snapshot for v1-compatible readers |
| `depth_rank` | int | ✔ | **Derived cache**: longest `PART_OF` chain to a root (region or character), 0 = root/no relations. Never authored |
| `occluded_by` | list[str] | ✔ | **Derived cache**: `[r.id for r if OCCLUDES r→this]`. Never authored |
| `visible` | bool | ✔ | UI/display flag only; invisible regions are still op-targetable if accepted and not stale |

Character record (unchanged from v1): `id`, `label`, `bbox`.
Landmark record: unchanged from v1 (`id`, `character_id?`, `name`,
`x`, `y`, `visible`, `confidence?`) — landmarks are annotations, not
structure; no v2 change.

## 3. Three identities (do not conflate)

| Identity | Carried by | Answers |
|---|---|---|
| **Visual identity** | mask pixels (`mask_blob`) + affected sets | "Which pixels?" — the only thing compositing guarantees about |
| **Semantic identity** | `(character_id?, label, scope)` | "Which part is this claimed to be?" — fallible for ML proposals (39.9% correct; left/right swaps are semantic errors with perfect visual masks) |
| **Geometric identity** | `(mask_blob, geometry_head_op, stale)` | "Is this mask still aligned to the current head image?" |

A proposal can be visually coherent, geometrically current, and
semantically wrong (the dominant Validation-2 failure: 69/86 wrong
rows would segment correctly given the right box — oracle IoU 0.936 vs
pipeline 0.287). Hence accept/correct is a *semantic* judgement by the
user; the engine guarantees the visual/geometric mechanics only.

## 4. Nesting & overlap

- **Nesting via `PART_OF`** is semantic grouping, not mask arithmetic:
  a child mask need not be pixel-contained in its parent (an occluded
  arm's visible mask sits beside the torso mask). Containment is never
  assumed by ops.
- **Overlap is normal.** Accepted masks may overlap (occlusion,
  accessories over clothing, hair over face). No disjointness invariant
  is enforced or needed: an op targets one region record; its affected
  set (mask + feather, or warp footprint ∪ mask) decides compositing.
  Overlapping *other* regions intersecting the affected set is exactly
  what staleness propagation (§7) is for.
- **Overlap resolution order** for label+character selection: if
  resolution returns >1 accepted candidates it is `E_AMBIGUOUS` —
  the caller picks a UUID. The engine never picks "topmost" silently;
  `OCCLUDES` depth is display/selection assistance in the UI layer
  only, and UI hints never change which record a plan names.

## 5. Merge / split / combine / invert as operations

All four create **new records**; none mutates a mask. Common shape:
new UUID, mask computed engine-side (or rasterised client-side and
ingested as bytes), `derived_from` = inputs, `DERIVED_FROM` relations
written atomically, provenance `source=derived` naming the operation.

| Operation | Produces | Input statuses after |
|---|---|---|
| **Merge** (A,B → C) | One accepted record, mask = A∪B, label = user-chosen (default A's), `derived_from=[A,B]` | A,B `superseded` via `SUPERSEDES C→A`, `C→B` (merge means replacement) |
| **Split** (A → B,C,…) | One record per part (stroke partition or connected components), each `derived_from=[A]` | A `superseded` via `SUPERSEDES` from **each** part? No — single-chain rule (§1): parts record `DERIVED_FROM A`; the split action writes exactly one `SUPERSEDES`?? See note below |
| **Combine** (A,B as working set) | **No new record by default**: a Selection union used by one plan. "Save combine as region" explicitly creates a derived record like merge but inputs stay accepted | Unchanged, unless saved-as-region then behaves as merge-without-supersede (inputs retained, flagged in provenance) |
| **Invert** (A → Ā) | Accepted record, mask = complement of A within its domain (character bbox if `scope=character`, else canvas), label user-chosen (default `A.label + "_inverted"`, hence `custom=true`) | A stays accepted by default (invert is additive); supersede only if applied as a *correction* of A |

Split note (resolving the single-chain rule): `SUPERSEDES` functional
per *replaced* record means "at most one live replacement," which
split violates by design (it has N live children). Resolution: split
children write `DERIVED_FROM`, and supersession of A is recorded once
by the first child (`SUPERSEDES child₁→A`); siblings carry
`DERIVED_FROM A` + provenance `split_group`. Alternatively the
functional constraint is scoped to correction/merge chains. Engine
validation implements exactly one rule — **chosen: supersession is
only written by correction and merge; split writes `DERIVED_FROM`
only, and A's transition to `superseded` is a separate explicit user
action in the same transaction** ("replace original with parts?"
checkbox, default yes for split-as-correction, no for
split-as-decomposition). The transaction records whichever the user
chose; `verify` checks status/relation consistency either way.

Actor rule: merge/split/invert/combine-as-region executed by an agent
follow the same confirm policy as commits (FR-NL-3) — they change the
accepted set.

## 6. Proposal lifecycle (normative)

1. `analyse()` appends `status=proposal` records only (FR-UND-1).
   Accepted and superseded records are untouched — including their
   bytes, statuses and relations. (Current `engine.py:457` replacement
   is the defect this removes.)
2. Proposal provenance pins `source_head_op` + `source_image_hash`.
   Analysing again appends a fresh proposal set; identical re-drafts
   are new records (IDs are engine-minted; deduplication is a UI
   concern — "already rejected this draft?" matches by
   `params_hash`, surfaced as a hint, never auto-matching).
3. Accept: `proposal → accepted`, one transaction, actor stamped.
   The mask the user previewed is the mask accepted (same blob).
4. Correct: new accepted record (corrected mask bytes),
   `derived_from=[proposal]`, `SUPERSEDES new→proposal`, proposal →
   `superseded`. Correcting an *accepted* region follows the same
   pattern (old accepted → `superseded`).
5. Reject: `proposal → rejected`, actor + ts recorded. Terminal.
6. Manual import/creation: `accepted` directly, `confidence` all null,
   provenance `source=manual`. (Existing `import_masks` semantics,
   retained; today's import already appends without touching existing
   regions — `engine.py:316`.)

## 7. Lineage after transforms: `geometry_head_op` + stale recompute

- At mint time: `geometry_head_op = head_op` the mask was made against
  (analyse-on-head ⇒ current head; manual-on-head ⇒ current head;
  derived ⇒ head at derivation). `stale=false` at mint.
- On every commit of a non-colour op whose affected set intersects a
  region's mask: that region's persisted `stale` cache becomes `true`
  (today's behaviour, `engine.py:851-867`, retained and formalised).
  Colour-only ops do not move geometry: `geometry_head_op` unchanged,
  `stale` unchanged. (Today's colour branch force-resets `stale=false`
  at `engine.py:842` — v2 forbids that reset: a colour commit cannot
  resurrect stale geometry.)
- On load and on `verify`: `stale` is recomputed from the op chain
  (any op with `index > geometry_head_op` and affected ∩ mask ≠ ∅) and
  the persisted cache corrected if drifted; drift is reported, not
  silent.
- Stale ≠ invalid: a stale accepted region stays accepted (history is
  honest) but `build_plan`/`execute` refuse it with `E_STALE_PLAN`.
  Recovery path: re-mask/re-derive (new record, §6.4) or explicitly
  re-verify geometry against head (sets `geometry_head_op=head_op`,
  `stale=false`, actor+ts stamped — a user assertion, recorded as such).
- Stage sets (hole/vacated/footprint/uncertainty) from a warp are
  OpRecord blobs (§domain StageSet). They inform recomputation and
  preview display; they never write into region records. Accepting a
  stage set as a region is §5's saved-combine path with
  `derived_from=[target region]`.

## 8. Unknown anatomy

- **Custom labels** are first-class (§2 `custom`): free-text labels
  outside the seed set, promptable, selectable. `is_custom_label` is
  advisory metadata, never a validation failure.
- **Scene scope**: background/props/environment regions
  (`scope=scene`, `character_id=null`) participate in `PART_OF`/
  `OCCLUDES`/`DERIVED_FROM` exactly like character regions (a vacated
  background patch can be an accepted scene region — derived from a
  StageSet by explicit user action, §7).
- **Unusual anatomy** (extra limbs, wings, tails — 25.0% correct in
  eval vs 47.4% without): no schema special-casing. Labels are free
  text, cardinality is unbounded (N regions may share a label under
  one character; UUID disambiguates). The burden is honest proposals +
  manual correction, which the lifecycle above provides; the numbers
  say auto-localisation here is Experimental and must be presented so.

## 9. Migration from v1

Importer (FR-STO-6) transforms the whole project in one transaction
sequence: v1 manifest → hybrid `project.db` + snapshot. Blob hashes and
all legacy IDs preserved verbatim.

| v1 field | v2 mapping |
|---|---|
| `schema_version: 1` | `2` (DB `user_version` bumped atomically) |
| `project_id` (32-hex) | Preserved as-is |
| `source.*` | Unchanged |
| `characters[].id/label/bbox` | Unchanged |
| `regions[].id` (`region-N`) | Preserved verbatim; new records use UUIDs |
| `regions[].character_id` | Preserved; null ⇒ `scope=scene`, non-null ⇒ `scope=character` |
| `regions[].label/custom/mask_blob/bbox/visible` | Unchanged |
| `regions[].status` *(absent)* | `accepted` for all v1 regions (v1 had one live set; analyse-replaced sets were the de-facto accepted set). Migration report flags model-sourced ones as `legacy-accepted-unreviewed` in provenance notes — compatibility, not endorsement |
| `regions[].scope` *(absent)* | Derived from `character_id` as above |
| `regions[].derived_from` *(absent)* | `[]` |
| `regions[].geometry_head_op` *(absent)* | `head_op` if `stale=false`, else `-1` (pre-op/unknown alignment; `stale` recomputed per §7 may then refine) |
| `regions[].stale` | Kept as initial cache, then recomputed (§7) |
| `regions[].depth_rank` *(authored, mostly 0)* | Demoted to derived cache: recomputed from `PART_OF` relations; with no relations, `0`. Original values discarded (they encode no trustworthy structure — analyse wrote `0` unconditionally) |
| `regions[].occluded_by` *(authored, mostly [] )* | Demoted to derived cache: recomputed from `OCCLUDES` (reversed). v1 `OCCLUDES` relations, where present, drive it |
| `regions[].confidence.*` | Preserved verbatim incl. legacy `label==detection` alias (documented in domain-model §5). No new aliasing |
| `regions[].appearance` | Unchanged |
| `regions[].provenance.*` | Preserved (`source/provider_id/provider_version/params_hash/op_id`); `prompt=null`, `source_head_op`= region's `geometry_head_op` initial value, `source_image_hash`= head/source blob at migration (best available pin; flagged `migrated` in params note) |
| `relations[]` `PART_OF`/`OCCLUDES` | Preserved; `DERIVED_FROM`/`SUPERSEDES` start empty |
| `analyses[]` records | Preserved as analysis history rows (incl. embedded `replaced_regions` snapshots — blobs already in CAS) |
| `ops[]` (`OpRecord` v1) | Preserved fields; `parent_id`= previous index (−1 for first), `prev_hash`/`op_hash` computed over the chain at migration (genesis `prev_hash`= SHA256 of project_id), `stage_blobs` from `uncertainty_blob` (hole ≡ uncertainty until per-stage sets exist), `actor=legacy_unknown` |
| `head_op` | Preserved |

Round-trip guarantee: migrated project opens in the v2 engine, exports
the identical head image (blob hash unchanged), and `verify` passes.
Manifest-only fallback projects rejected by the v2 writer re-enter via
this importer, never by silent in-place schema edits.

## 10. Worked micro-examples

- **Left/right swap correction.** Proposal `arm_left` (mask actually on
  the right arm; prompt `"arm left."`, detection 0.88 — scores do not
  protect against this, median-correct == median-wrong for pred_iou and
  the [0.75,0.90) detection bin was 28.6% accurate). User corrects:
  new accepted record, label `arm_left`, true left-arm mask,
  `derived_from=[proposal]`, `SUPERSEDES new→proposal`.
- **Occluder chain.** Hair `OCCLUDES` face; face `OCCLUDES` neck.
  Derived caches: hair `occluded_by=[]`, face `occluded_by=[hair]`,
  neck `occluded_by=[face]`; `depth_rank` from `PART_OF` only (roots
  0) — occlusion never feeds depth.
- **Warp aftermath.** Extend `arm_right` (accepted, `geometry_head_op=2`)
  commits op 3; `arm_right` geometry moves with the warp:
  `geometry_head_op` stays 2 by the §7 rule (mint-time pin) and
  `stale=true` (op 3 affected ∩ mask ≠ ∅) until the user re-derives/
  re-verifies — the *new* arm geometry is a derived record minted from
  the op's footprint stage set if the user wants the moved arm
  targetable again. (This deliberate friction is the honesty mechanism:
  the engine will not pretend the old mask still fits.)

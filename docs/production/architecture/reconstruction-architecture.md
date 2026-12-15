# Reconstruction architecture — staged structural editing subsystem

Status: production design v2. Decision record: ADR-0010. Evidence:
`docs/validation-2/structural-editing-results.md` (S1–S10), `report.md`
decision gate, `generative-safety.md`. Current code being replaced:
`src/sement/ops/warp.py` (fused holes+Telea), `Engine.execute_plan` in
`src/sement/engine.py` (single-shot warp, affected = `footprint | mask`).

Runtime posture: Python 3.12 engine; Rust only Tauri shell + future PyO3
accelerators on profile trigger with golden parity. No Rust core (see
`editing-pipeline.md` header for the verified reasons).

## 1. Why staged (the measured problem)

The current warp fuses three different problems into one function:

- geometry (axial stretch) — **works**: endpoint errors 0.8–5.5px in-canvas
  across extend/shorten/move (S1–S6, S8, S9);
- hole filling inside the destination footprint — Telea-filled inline,
  flagged `degraded` in every completed case;
- vacated-region handling — **does not exist**: vacated pixels are whatever
  the warp sampling leaves behind. Shorten only looked fine because Telea
  over a synthetic flat background happens to revert to plate (S3 vacated
  MAE 1.50). Move exposed it: S9 vacated MAE 27.49 with a visible ghost of
  the original arm.

And the obvious generic fix is measurably wrong: LaMa as a generic second
stage made shorten strictly worse (S4 vacated MAE 6.80 vs warp-only 1.50)
and did nothing for holes (S2 8.46 vs S1 8.30). Vacated-region reconstruction
is a background-reveal problem, not texture continuation. Hence separate
stages, separate providers per set-kind, separate validation.

## 2. Pipeline stages

```text
Identify -> ExpandAffected -> Transform -> Reconstruct(per set-kind) -> Composite -> Validate
```

### 2.1 Identify

- Input: `region_id` — **required**, must reference an `accepted` region
  (`E_INVALID_REGION` otherwise). `character_id`/`label` selectors from the
  PoC are resolved to a `region_id` inside `build_plan` and never carried
  into the pipeline.
- Source mask = the region's immutable mask blob, decoded at head geometry.
- Also resolved here: `kind` (`photo|pixel_art|illustration_flat|render3d|…`)
  from `source.kind`, and the project's optional clean plate
  (`source.clean_plate_blob`, new in v2; may be null).

### 2.2 ExpandAffected

Computes four **disjoint** pixel sets (bool masks at source geometry):

| Set | Definition | Notes |
|---|---|---|
| `source` | accepted region mask | pixels that move/change |
| `destination` | TransformProvider footprint (warped source mask) | from `destination_footprint` math today; v2 returned by the provider |
| `holes` | `destination` pixels whose sampled source coordinate lies outside `source` | destination area with no real source pixel (stretch gaps, rotation wedges). Computed exactly as today: remap coords rounded, sampled-inside test |
| `vacated` | `source` pixels not covered by `destination` | for extend (scale>1) normally empty; for shorten/move the dominant set |

Disjointness is enforced by construction: `holes ⊆ destination`,
`vacated ∩ destination = ∅`, `holes ∩ source = ∅` except where sampling
overlaps (holes are defined against sampled-inside, so a hole pixel may
geometrically sit over source pixels — the *reconstruction* set is still
`destination`-only).

`affected_expanded_raw = source | destination | holes | vacated | (reconstruction output sets)`.
Reconstruction providers may only write inside their assigned set, so the
reconstruction sets are subsets of `holes ∪ vacated` and add no new pixels —
but they are unioned anyway before feathering, so any provider contract
violation widens the preservation boundary instead of silently corrupting
outside pixels. Then:

```text
affected_expanded, alpha = feather_mask(affected_expanded_raw, feather_px_effective)
```

`feather_mask`/`composite`/`outside_diff` semantics unchanged from
`composite.py` (alpha>1e-3 defines `affected`).

### 2.3 Transform

`TransformProvider` (new protocol, `provider-architecture.md` §3) returns:

```python
TransformResult(
    candidate,        # full-frame image with warp sampling applied, holes NOT yet filled
    footprint,        # destination mask
    holes,            # computed per §2.2
    vacated,          # computed per §2.2 (engine may compute; provider echo accepted if identical)
    achieved_tip,     # [x, y] actually reached; warp derives from remap inverse at tip
    metrics,          # scale, axis, anchor, tip, target_tip, … (today's warp metrics minus degraded/hole_fill)
)
```

Current and only v2 transform: axial warp — rotation + axial scale about
`anchor`, perpendicular coordinate preserved, scale
`|target_tip−anchor|/|tip−anchor|` ∈ **[0.7, 1.6]** (`E_INVALID_SCALE`
outside). **No bending.** A bent limb moved by tip target is rigidly
rotated/scaled about the anchor; elbow angle preserved. Bending is a future
provider, not a parameter (catalogue `warp.bend`, experimental, no provider).

Sampling interpolation: `INTER_NEAREST` iff `kind == pixel_art`, else
`INTER_LINEAR` (today's rule, kept).

**Off-canvas rule:** if `target_tip` is outside `[0,width) × [0,height)`,
the pipeline raises **`E_OFF_CANVAS` in ExpandAffected, before Transform**.
No clamping, no silent clip. Evidence: S7 (pixel extend, target x=558.2 on a
512-wide canvas) — achieved tip stuck at x=511, endpoint error 47.3px,
verdict unsupported. The validated behaviour is refusal, not a degraded
result. (The PoC warp itself does not check this; v2 adds it as a
pre-transform gate.)

### 2.4 Reconstruct (per set-kind)

Each non-empty set among `holes`, `vacated` gets its own reconstruction call
with its own provider choice. `source`/`destination` pixels already correct
in the transform candidate are never re-filled.

Provider selection rules (binding):

| Set-kind | Condition | Provider | Rationale / evidence |
|---|---|---|---|
| `vacated` | clean plate supplied | copy plate pixels (engine-internal, deterministic) | plate is ground truth background; MAE ≡ 0 where plate is correct |
| `vacated` | no plate | `classical-telea` (Telea over pre-transform image) | S3 MAE 1.50. **LaMa REJECTED for vacated**: S4 6.80 (hallucinates into plain background), S9 ghost 27.49 (continues limb texture across the vacated boundary) |
| `vacated` | overlapping other accepted regions | exclude destination-covered pixels first (disjointness, §2.2); pixels also covered by *other* accepted regions are excluded from the vacated reconstruction mask and keep candidate pixels — recon never overwrites another accepted region's territory | prevents erasing a torso/head revealed under a moving limb; those pixels stay inside `affected_expanded` for accounting |
| `holes` (body of destination) | any kind | warp/classical sampling: `classical-telea` over the *transform candidate* context | S1/S5/S6/S8 holes exist in every case; classical fill is the demonstrated baseline (hole MAE vs plate is **not** a quality score — see structural doc caveat — so selection is by "fills without inventing semantics", not MAE) |
| `holes` | user explicitly chose a learned fill for a `fill` op | `lama-onnx` allowed for `fill.erase`/`fill.reconstruct` ops only, never injected into a `warp` op automatically | S2 showed no gain (8.46 vs 8.30); allowed where the user asks, never default in warp |
| any set | `kind == pixel_art` | **nearest/classical only** (`INTER_NEAREST` sampling + Telea). SD forbidden, LaMa forbidden | pixel fidelity; existing plan-time SD refusal kept |
| any set | SD | `sd-inpaint` allowed **only** as an explicit `fill.*` preview the user requested; never as warp-internal reconstruction; never `pixel_art` | generative fill can invent semantics inside a moved limb and carries safety-checker blocks (§5); preview-only keeps a human between SD and commit |

LaMa's rejected-for-vacated status is a **provider-by-set-kind exclusion in
the registry**, not a UI warning: `lama-onnx.supported_set_kinds =
["erase", "fill", "holes"]`, excluding `"vacated"`. A pipeline that asks
LaMa for vacated reconstruction fails planning with `E_PROVIDER_MISSING`
(reason names the exclusion). Erase/hole use of LaMa remains plausible per
Phase 1 evidence and is not banned.

Reconstruction interface: `ReconstructionProvider` =
`InpaintProvider` called with an explicit `set_kind`
(`"holes"|"vacated"|"erase"|"fill"`) in params (§ provider-architecture).
Providers return `(candidate, filled_mask, metrics)`; the engine verifies
`filled_mask ⊆ assigned set` and unions the difference into
`affected_expanded_raw` (and counts it — §3) rather than trusting silently.

### 2.5 Composite

```text
composited = composite(head_image, reconstructed_candidate, affected_expanded, alpha)
check      = outside_diff(head_image, composited, affected_expanded)
gate: check.max_absdiff == 0, else E_VALIDATION_FAILED (no Result is produced)
```

This hard gate already exists in `execute_plan`; v2 changes only the boundary
it is checked against: `affected_expanded` (union incl. vacated and
reconstruction sets), widening the PoC's `footprint | mask`.

### 2.6 Validate

| Check | Rule | Outcome |
|---|---|---|
| Endpoint (warp ops) | `endpoint_error_px = |achieved_tip − target_tip|`; **≤15px pass, 15–40px degraded, >40px fail** (`E_VALIDATION_FAILED`, no committable result) | thresholds stated pre-run in validation-2; S7-class failures (>40) are fails, S1-class (≤5.5) pass |
| Endpoint (color/fill) | n/a | `validation.endpoint = "n/a"` |
| Preservation | `outside_diff` on `affected_expanded` == 0 | hard gate §2.5 |
| Completeness | every non-empty set in {holes, vacated} has a `reconstructed_*` stage blob | missing stage = failure, never silent skip |
| Degraded accounting | `degraded = endpoint>15 OR any stage metrics.degraded OR classical fill used on a set that needed reconstruction` | reasons enumerated (§4) |
| Off-canvas | already refused pre-transform | unreachable here |

Degraded commit requires `confirm_degraded=true` persisted on the op
(`E_DEGRADED_UNCONFIRMED` otherwise — `editing-pipeline.md` §2).

## 3. Requested vs expanded affected tracking

Both are recorded on every Result/OpRecord (stage blobs in CAS):

- **requested**: `requested_affected_pixels` / `…_fraction` — the accepted
  region mask only (PoC `mask_pixels`/`affected_fraction`, renamed; values
  identical). This is the user-visible "you asked to change X% of the image".
- **expanded**: `metrics.affected_expanded = {source, destination, holes,
  vacated, reconstruction, feather_ring, total}` pixel counts, where
  `feather_ring = |affected_expanded| − |affected_expanded_raw|` and
  `reconstruction = |(reconstructed_holes ∪ reconstructed_vacated) ∖ (holes ∪ vacated)|`
  (normally 0; non-zero exposes a provider writing outside its set).

Stage blobs stored per Result: `source`, `destination`, `holes`, `vacated`,
`reconstructed_holes`, `reconstructed_vacated` (only non-empty sets).
PoC `uncertainty_blob` is retained as a deprecated alias of `holes` for v1
readers; new writes use `stage_blobs["holes"]`.

Requested-vs-expanded divergence is a first-class preview signal: a shorten
whose expanded total is 3× requested is telling the user the background
reveal dominates the edit.

## 4. Boundary blending / feather rules per category

`feather_px_effective` is resolved at plan time and frozen in params:

| `kind` | Interpolation | Default `feather_px` | Forcing |
|---|---|---|---|
| `pixel_art` | `INTER_NEAREST` everywhere (warp, footprint, resize-back) | **0 (forced)** | user-supplied feather is overridden to 0; override recorded in `metrics["feather_px_forced"]`. Any alpha ramp invents non-palette pixels |
| `photo`, `render3d`, `illustration_flat`, other | `INTER_LINEAR` | per op: color 2.0, warp 3.0, fill 2.0 (`DEFAULT_FEATHER`, unchanged) | user value honoured within [0, 16] |

Feather applies **once**, over the final union, never per-stage (per-stage
feathering would double-blend overlaps and break the outside-diff accounting
of which pixels may change).

## 5. SD safety integration

SD appears in this subsystem only through explicit `fill.*` previews
(§2.4). Integration points, all from the shipped Validation-2 policy
(`generative-safety.md`):

- Resolution order: constructor `safety_checker=` > env
  `SEMENT_SD_SAFETY_CHECKER` (`on|off`, invalid value raises before inference)
  > **default ON**.
- Flagged output (`nsfw_content_detected` any true) →
  `SafetyCheckerBlockedError`, code **`E_SAFETY_BLOCKED`**. Raised before any
  candidate exists: no Result, no pending row, no commit possible. The
  diffusers blackened frame is never returned.
- Unflagged all-black output (crop mean < 0.5) → plain provider failure
  (`RuntimeError` today; surfaced as `E_PROVIDER_FAILED`), kept separable from
  `E_SAFETY_BLOCKED` by type/code — pixel inspection cannot distinguish them,
  flags can.
- Metrics on every SD run: `safety_checker` (enabled/disabled), `nsfw_detected`
  (bool, or null when disabled), and `safety_checker_warning` present iff the
  user opted out. Opt-out is a recorded user decision persisted in op metrics,
  never a silent config state.

## 6. Failure policy

| Situation | Behaviour |
|---|---|
| Any stage raises (identify, expand, transform, reconstruct, composite gate) | **No pending result is created, no DB/manifest mutation occurs.** Stage blobs already written stay in CAS as orphans for GC. Error propagates with its code. |
| Transform returns `achieved_tip` far off (>40px) | Validate-stage fail: preview may be shown flagged fail for inspection, but it is **not committable** — `commit` raises `E_VALIDATION_FAILED` |
| Endpoint 15–40px, or classical-filled sets, or provider `degraded` metrics | Result is `degraded=True` with `degraded_reasons` (codes: `endpoint_15_40`, `holes_classical_fill`, `vacated_classical_fill`, `provider_degraded`). Commit requires persisted `confirm_degraded=true`. |
| Reconstruction provider returns degraded metrics but completed | same degraded path; reason preserved per stage |
| SD blocked | `E_SAFETY_BLOCKED`; user paths: retry, rephrase, or explicit opt-out (recorded). Never auto-retry with checker off. |
| Reconstruction provider missing for a required set-kind | plan/execute fails `E_PROVIDER_MISSING` naming the set-kind; no partial pipeline run, no fallback substitution without user choosing another op/provider |

Reasons are codes, not prose; UI renders them. `degraded_reasons` non-empty
iff `degraded` — an invariant checked by the validation subsystem
(`confidence-and-validation.md`).

## 7. What is explicitly not claimed

- Move/bend/pose quality: move is experimental (n=1, S9); bend/pose have no
  provider.
- Real-image structural quality: Validation 2 structural evidence is rendered/
  drawn artwork with exact GT masks. The photo case was skipped
  (`skipped_no_gt_mask`); Phase 1 E3 seam study is still owed. Docs/UI must
  not present warp quality on photos as measured.
- LaMa hole fill quality: measured as no-gain (S2). Classical is the warp
  default because it is predictable, not because it is proven good.

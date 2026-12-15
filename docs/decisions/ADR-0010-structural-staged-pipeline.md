# ADR-0010: Structural edits run a staged pipeline (identify → expand → transform → reconstruct-per-set → composite → validate)

- Status: Accepted
- Date: 2026-12-15

## Context

Structural editing today is one fused function: `ops/warp.py:warp_stretch`
warps, Telea-fills its own holes from the pre-warp image, and returns the
holes as an "uncertainty" mask; `Engine.execute_plan` composites over
`footprint | mask`. The vacated region (pixels the limb leaves behind on
shorten/move) has no handling at all — it is whatever warp sampling leaves.

Validation 2 measured the consequences (`structural-editing-results.md`,
axial warp on exact GT masks, S1–S10):

- Geometry is fine: endpoint errors 0.8–5.5px in-canvas (extend S1/S5/S6/S8,
  shorten S3/S4, move S9 3.7px). Every completed case is nevertheless
  `limited`, because holes flag `degraded` and vacated handling is implicit.
- **LaMa as a generic second stage is measurably harmful for vacated
  regions**: shorten vacated MAE 6.80 with LaMa vs 1.50 warp-only/Telea
  (S4 vs S3); move vacated MAE 27.49 with a visible ghost of the original
  arm (S9). For holes LaMa was a wash (S2 8.46 vs S1 8.30). Vacated fill is a
  background-reveal problem, not texture continuation — a learned filler
  hallucinates limb texture into it.
- Off-canvas targets fail geometrically (S7: target x=558.2 on 512-wide
  canvas, endpoint err 47.3px) — the correct behaviour is explicit refusal,
  not silent clipping (PoC warp clips silently).
- The warp itself is rotation + axial scale about the anchor (scale ∈
  [0.7,1.6], perpendicular coordinate preserved) — **no bending**, and move
  works only inside that envelope (S9).
- Preservation held everywhere (outside-diff 0 on all completed cases) —
  but against too narrow a boundary: PoC `affected = footprint | mask`
  excludes vacated-only pixels, so the gate never actually vouched for the
  vacated handling.

## Decision

Structural ops (`warp` catalogue: extend/shorten/move) run six stages;
each stage is validated separately and any stage failure produces **no
committable result and no state mutation**:

1. **Identify** — `region_id` of an `accepted` region is required
   (`E_INVALID_REGION` otherwise). Selectors resolve at plan time only.
2. **ExpandAffected** — compute disjoint sets `source`, `destination`
   (provider footprint), `holes` (destination pixels sampled from outside
   source), `vacated` (`source ∖ destination`). Union incl. reconstruction
   sets → `affected_expanded = feather(union)`. Off-canvas `target_tip`
   refused here with `E_OFF_CANVAS` (no clamp) — before any transform spend.
3. **Transform** — `TransformProvider` returns candidate + footprint + holes
   + vacated + `achieved_tip` + metrics. Current implementation: axial warp,
   rotation+axial-scale about anchor, scale ∈ [0.7,1.6], no bending,
   `INTER_NEAREST` iff `pixel_art`. Holes are **returned unfused** — the
   Telea fill inside today's `warp_stretch` is removed.
4. **Reconstruct per set-kind** (never one generic fill):
   - `vacated`: supplied clean plate if present, else `classical-telea`.
     **LaMa rejected for vacated** (registry-level `supported_set_kinds`
     exclusion, evidence S4/S9 above). Destination-covered pixels excluded
     first (disjointness); pixels covered by other accepted regions are not
     overwritten by vacated reconstruction.
   - `holes` (destination body): warp/classical sampling — `classical-telea`
     as the explicit reconstruction stage.
   - `pixel_art`: nearest/classical only, `feather_px` forced 0. SD
     forbidden (plan-time refusal kept).
   - SD: preview-only via explicit `fill.*` ops; never warp-internal, never
     `pixel_art`. Safety policy per ADR-0009/generative-safety (default ON,
     `E_SAFETY_BLOCKED`, never committable).
5. **Composite** — hard gate: `outside_diff(head, composited,
   affected_expanded).max_absdiff == 0`, else no result. Boundary is
   `affected_expanded`, widening the PoC's `footprint | mask`.
6. **Validate** — endpoint ≤15px pass / 15–40px degraded / >40px
   `E_VALIDATION_FAILED` (not committable). Degraded (endpoint>15, any stage
   degraded, or classical-filled sets) commits only with persisted
   `confirm_degraded=true` — removing the PoC's silent degraded commit.

Per-stage sets, stage blobs, requested-vs-expanded counts, and degraded
reasons are recorded on Result/OpRecord
(`reconstruction-architecture.md` §3/§6).

## Alternatives considered

- **Status quo fused warp.** Geometry works; vacated handling absent and
  every case reads `limited` for fused-in reasons. Rejected: the fusion is
  precisely what hides the vacated problem.
- **Generic learned second stage (LaMa over holes+vacated).** Directly
  tested and rejected on measurement (S2 wash, S4 worse, S9 ghost).
- **SD for vacated/holes inside warp.** No evidence it beats classical on
  vacated reveal; adds safety-block surface and generative invention inside
  a geometry op. Kept preview-only for explicit `fill.*` where the user
  owns the choice. Rejected as warp-internal default.
- **Clamp off-canvas targets to the edge.** S7 shows the failure is
  geometric (unreachable endpoint); clamping would manufacture a wrong-but-
  committable result. Rejected in favour of `E_OFF_CANVAS` refusal.
- **Bending in the transform contract now.** No measured implementation;
  `warp.bend` stays experimental-no-provider. Rejected until a provider
  exists to measure.

## Consequences

- `warp_stretch` splits: transform (maps/footprint/holes) vs reconstruction
  (classical-telea call on the holes set). `hole_fill` param and its
  `degraded` coupling leave the warp metrics.
- Every warp preview now carries stage blobs and expanded-affected counts —
  more CAS writes per preview (acceptable; GC reclaims rejects).
- Extend/shorten remain "demonstrated with limitations"; move stays
  experimental (n=1). Nothing in this ADR upgrades those verdicts — it makes
  the limitations visible and gateable instead of fused and silent.
- Clean plates become a first-class project asset (`source.clean_plate_blob`);
  supplying one is the only way vacated reconstruction becomes exact.
- Photo structural quality remains unmeasured (PHOTO skipped, no GT mask);
  staging does not change that evidence gap.

## Evidence

- S1–S10 table, warp-math finding, LaMa stage-2 negative result, S10
  determinism (sha256 match), metric caveat (hole MAE ≠ quality):
  `docs/validation-2/structural-editing-results.md`.
- Decision gate (extend/shorten limited, move experimental, LaMa vacated not
  demonstrated, preservation demonstrated):
  `docs/validation-2/report.md`.
- SD safety behaviour (C2 false-positive black frame, flag-based blocking):
  `docs/validation-2/generative-safety.md`.
- Current fused implementation: `src/sement/ops/warp.py:118-124`
  (Telea holes + uncertainty), `src/sement/engine.py` execute/commit
  (affected=`footprint|mask`; silent degraded accept).

## Revisit when

- A reconstruction provider beats classical-telea on vacated MAE at S3/S4/S9-
  style benchmarks (with plate where available) → registry set-kind policy
  re-derived from that measurement.
- A bending transform provider exists and is measured → `warp.bend` leaves
  experimental.
- Real-image structural evidence lands (Phase 1 E3 seam study / photo GT
  masks) → endpoint/degraded thresholds re-checked against it.
- Endpoint thresholds (15/40px) show mis-calibration at larger canvas sizes
  (px thresholds are absolute today; scale-relative thresholds may be needed).

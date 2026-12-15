# ADR-0007: No auto-proceed on detection score; confidence fields stay separate and ungated

- Status: Accepted
- Date: 2026-12-15

## Context

The PoC gates planning on `CONFIDENCE_GATE = 0.45` (`engine.py:51`), checking
both `confidence.detection` and `confidence.label`. Two defects, now measured
(`docs/validation-2/confidence-calibration.md`, n=143, correctness = IoU≥0.5):

1. **The gate signal is aliased.** `grounding_sam.py:446` constructs
   `Confidence(detection=score, label=score, mask_iou_pred=iou)` — `label`
   is not independent evidence; checking both fields is checking one number
   twice.
2. **The score is not calibrated.** Detection Brier 0.2416 vs base-rate
   0.2397 (worse than the constant); AUC 0.635; accuracy non-monotonic in
   score ([0.75,0.90): 0.286 n=7; [0.45,0.60): 0.510 n=49). No dev threshold
   reaches precision ≥0.90 at coverage ≥0.10 (`chosen_high: null`).
3. **SAM `pred_iou` is not a correctness signal.** Median correct == median
   wrong == 0.981934; hypothesis REJECTED. It measures box–mask fit.
4. The previously documented ≥0.75 auto-proceed tier was **docs-only, never
   coded** — and on eval it would auto-proceed with **40% error (n=10)**.
5. Score scales differ per stratum (COCO median ≈0.89, render3d ≈0.42), so a
   single global threshold conflates stratum with correctness.

## Decision

1. **No auto-proceed tier exists.** Nothing proceeds, commits, or skips human
   confirmation based on `detection`, `label`, or `mask_iou_pred`, at any
   threshold. The workflow is confirmation-driven: analyse → human accepts
   region → preview → human commits.
2. **Fields stay separate; aliasing removed.** New drafts:
   `Confidence(detection=score, label=None, mask_iou_pred=iou)`
   (grounding-sam); manual drafts all-NULL (already true). The API/schema docs
   state this explicitly; v1-imported records keep legacy values flagged
   `legacy_aliased`.
3. **`mask_iou_pred` is diagnostic-only, forbidden in gating**, enforced by a
   planned lint/grep test over the planner path
   (`confidence-and-validation.md` §2.1).
4. **`CONFIDENCE_GATE` and `confirm_low_confidence` gating are deleted.**
   Accepted regions are ungated by score. `E_LOW_CONFIDENCE` is retained as a
   schema code, unused by the planner.
5. **`<0.35` detection = analyse-time warning text only** (fragile dev
   derivation, n_below=7 — a nudge to expect manual correction, never a
   refuse). Wording contract in `confidence-and-validation.md` §2.
6. **No `band` field in v2.** Future bands must carry
   `{band, stratum, n, precision, coverage, dataset_hash, threshold}` inline
   and may only be `manual`/`preview-confirm` until the §Revisit bar is met.
7. Validation of *results* is deterministic (preservation, dims, alpha,
   completeness, endpoint, provider failure, degraded accounting) and hard;
   any future AI quality assessment is advisory-only and can never override
   those gates.

## Alternatives considered

- **Keep the 0.45 gate as a "refuse-unless-confirmed" floor.** Considered in
  validation-2's recommendation and rejected here: a floor at an uncalibrated
  value still teaches users it means something, and the accepted-region
  workflow already provides the human checkpoint with better information (the
  actual mask). The floor's only remaining effect would be friction on
  exactly the strata (render/pixel) where scores run low regardless of
  correctness.
- **Implement the ≥0.75 auto tier as documented.** Rejected on evidence:
  40% eval error at n=10.
- **Merge into a single `confidence` float.** Rejected: destroys the
  diagnostic separation (detector score vs SAM fit) and repeats the
  double-counting error in a new shape.
- **Add band metadata now with n attached.** Rejected: n=143 with 15 rows
  ≥0.75 cannot support any band; a band field invites gating use before the
  evidence exists.
- **Gate on `mask_iou_pred` instead.** Rejected: hypothesis rejected at
  n=143 (identical medians).

## Consequences

- `build_plan` loses its confidence branch; `PlanRequest.confirm_low_confidence`
  is removed in v2 (callers passing it get a clear migration error, not
  silent ignore — decision point for implementation).
- Regions gain the `proposal → accepted` human step as the *only* confidence
  mechanism; analyse UX must present proposals for acceptance (with the
  <0.35 warning where applicable).
- MCP/tool descriptions must carry the field-semantics text (§2 rule 4);
  clients previously able to read `label` as corroboration will now read
  null — a deliberate breaking change, flagged in release notes.
- Stratified re-calibration becomes a data project (see Revisit), not a
  constants tweak.

## Evidence

- `docs/validation-2/confidence-calibration.md`: Brier/ECE/AUC table,
  reliability bins, dev/eval threshold search (`chosen_high: null`),
  documented-tier eval (high_auto 0.600 accuracy, n=10), pred_iou
  hypothesis test (identical medians 0.981934).
- `docs/validation-2/segmentation-results.md`: 39.9% correct overall;
  per-stratum score scales; oracle control isolating GDINO semantics.
- `src/sement/providers/grounding_sam.py:446` (alias construction);
  `src/sement/engine.py:51,551-559` (gate).

## Revisit when

- A calibration set **order-of-magnitude larger** than n=143, balanced across
  strata (photo/render3d/flat/pixel), entry-level predeclared split,
  demonstrates out-of-sample precision ≥0.90 at coverage ≥0.10 for some
  threshold — per stratum. Only then may a band (with evidence inline) be
  proposed; an `auto` band additionally requires that bar met out-of-sample.
- A different detection signal (not GDINO score, not SAM pred_iou) shows
  calibration at that bar.

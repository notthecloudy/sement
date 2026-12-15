# Confidence model and validation subsystem

Status: production design v2. Decision record: ADR-0007. Evidence:
`docs/validation-2/confidence-calibration.md` (n=143; the numbers below),
`structural-editing-results.md` (endpoint thresholds), `generative-safety.md`.
Current code being corrected: `engine.py` `CONFIDENCE_GATE = 0.45`,
`providers/grounding_sam.py:446` `Confidence(detection=score, label=score, …)`.

Runtime posture: Python 3.12 engine; Rust only Tauri shell + future PyO3
accelerators on profile trigger. No Rust core.

## 1. What the evidence says (binding constraints)

- Detection score does **not** predict correctness: Brier **0.2416** vs
  base-rate 0.2397 (worse than a constant), AUC 0.635, accuracy non-monotonic
  across bins ([0.75,0.90) bin: 0.286 at n=7 — worse than [0.45,0.60): 0.510).
- **No threshold** on dev reaches precision ≥0.90 at coverage ≥0.10
  (`chosen_high: null`). Best at coverage ≥0.10 is t=0.45: precision 0.481.
- The previously documented `≥0.75` auto-proceed tier (docs-only, never coded)
  would auto-proceed on eval with **40% error (n=10)**. That tier is withdrawn
  permanently on this evidence.
- SAM `pred_iou` hypothesis **rejected**: median correct == median wrong ==
  0.981934; 139/143 rows sit in [0.9,1] at base-rate accuracy. It measures
  box–mask fit, never part correctness.
- Per-stratum score scales differ wildly (COCO median ≈0.89 vs render3d
  ≈0.42) — a single global threshold conflates stratum with correctness.

Conclusion: **there is no auto-proceed tier on detection score, at any
threshold.** The workflow is confirmation-driven: analyse → human accepts a
region → preview → human commits. Confidence fields are diagnostic metadata,
never gates.

## 2. Confidence model (region records)

`Confidence` keeps its three separate nullable fields — never merged into one
float (merging invites exactly the double-counting measured in validation-2):

| Field | Meaning | v2 production rule |
|---|---|---|
| `confidence.detection` | Grounding-DINO score for the prompted part | recorded as-is; **never gates anything** |
| `confidence.label` | (was: alias of detection) | **NULL for all new drafts** — the aliasing `label=score` at `grounding_sam.py:446` is removed. Legacy v1-imported values are preserved but flagged `legacy_aliased=true` in UI/API so clients do not double-count. Manual regions: NULL (already true today) |
| `confidence.mask_iou_pred` | SAM predicted IoU — box–mask fit | **diagnostic-only; forbidden in gating.** Enforced by a lint/grep test (planned, §2.1) |

Rules:

1. **Accepted regions are ungated by score.** Once a human accepts a region,
   no confidence value can block planning. The PoC `CONFIDENCE_GATE = 0.45`
   check in `build_plan` (which inspected both `detection` and the aliased
   `label`) is **deleted**, along with `confirm_low_confidence` /
   `LowConfidenceError` gating use. (`E_LOW_CONFIDENCE` code retained in the
   schema for API compat, unused by the planner.)
2. **`<0.35` detection = analyse-time warning text only.** When analyse
   creates a proposal with `detection < 0.35`, the analysis record's
   `warnings` gains an entry of the form:
   `low_detection_score: label '<label>' detection=<score> (< 0.35); detector likely wrong — expect to draw or correct this mask yourself`.
   (Dev-derived 0.35 was fragile — n_below=7 — so it is a nudge, never a
   refuse.) No region is created-or-not, accepted-or-not, or planned-or-not
   based on it.
3. **No `band` field exists in v2.** A band would imply calibration n=143
   cannot support. Future band schema (only after a much larger stratified
   calibration set, §5) must carry its evidence inline:
   `{band: "manual"|"preview-confirm", stratum, n, precision, coverage, dataset_hash, threshold}`.
   No `auto` band until an out-of-sample eval demonstrates
   precision ≥0.90 at coverage ≥0.10 — the criterion no threshold met here.
4. **Schema-level honesty:** API/tool descriptions must state: for v2
   grounding-sam regions `label` is null and `detection` is an uncalibrated
   detector score; for v1-imported regions `label == detection` (legacy
   alias). Never present two fields as corroborating signals.

### 2.1 Lint/grep test (planned)

`tests/test_no_confidence_gating.py` (to be added with the v2 planner):
grep the engine/planner/composite path for `mask_iou_pred` and
`confidence.detection` / `confidence.label` reads outside an allowlist
(analyse-warning construction, record serialisation, display formatting).
Any hit in gating position fails the suite. This makes ADR-0007 mechanically
enforceable instead of aspirational — the aliasing bug survived precisely
because nothing forbade it.

## 3. Validation subsystem

Two classes of judgement, strictly separated:

- **Deterministic checks** — computed from pixels/sets/params. These are
  **hard gates**: failure blocks commit. Implemented in the engine, no model
  involved.
- **AI quality assessment** — advisory only. A future optional scorer may
  attach `metrics.ai_advisory` (score + rationale) to a preview. It can never
  flip a deterministic pass/fail, never override a gate, and its absence
  changes nothing. No such provider ships in v2; the slot is reserved so a
  future scorer plugs in without redesigning the gate path.

### 3.1 Deterministic gates

Each gate runs at the stage shown; failure ⇒ no committable Result
(`E_VALIDATION_FAILED` unless a more specific code applies).

| Gate | Stage | Rule | Code on failure |
|---|---|---|---|
| `G_OFF_CANVAS` | ExpandAffected (pre-transform) | `target_tip ∈ [0,W)×[0,H)` for warp ops | `E_OFF_CANVAS` (refusal, no clamp — S7 evidence) |
| `G_SCALE` | Transform | axial scale ∈ [0.7, 1.6] | `E_INVALID_SCALE` |
| `G_COMPLETENESS` | Reconstruct | every non-empty set in {holes, vacated} has a reconstruction result + stage blob; filled mask ⊆ assigned set | `E_VALIDATION_FAILED` |
| `G_PRESERVATION` | Composite | `outside_diff(head, composited, affected_expanded).max_absdiff == 0` | `E_VALIDATION_FAILED` |
| `G_DIMS` | Transform/Reconstruct | candidate shape == input shape (h, w, channels) | `E_VALIDATION_FAILED` |
| `G_ALPHA` | Composite | alpha ∈ [0,1] everywhere; `affected == (alpha > 1e-3)` consistent with `feather_mask` output | `E_VALIDATION_FAILED` |
| `G_ENDPOINT` | Validate | warp: ≤15px pass; 15–40px degraded (`endpoint_15_40` reason); >40px fail | `E_VALIDATION_FAILED` (>40 only) |
| `G_DEGRADED_ACCOUNTING` | Validate | `degraded == bool(degraded_reasons)`; every stage `metrics.degraded` and every classical-filled reconstructed set contributes a reason | `E_VALIDATION_FAILED` (internal inconsistency) |
| `G_SAFETY` | Reconstruct (SD) | flagged generation raises `E_SAFETY_BLOCKED` inside the provider before any candidate exists — the gate is structural, not a post-check on pixels | `E_SAFETY_BLOCKED` |
| `G_PROVIDER` | any provider stage | provider exception ⇒ stage failure, no Result (mapping §4) | per §4 |

Degraded semantics (completing ADR-0010): a Result is degraded iff
`endpoint_error_px > 15` **or** any stage reported degraded **or** any
reconstruction set was classically filled. Degraded results are committable
only with persisted `confirm_degraded=true`
(`editing-pipeline.md` — the PoC's silent-accept is removed).

### 3.2 Preservation check API

```python
def validate_preservation(base: np.ndarray, composited: np.ndarray,
                          affected_expanded: np.ndarray | None) -> dict | None:
    """Return outside_diff dict, or None when the check is UNAVAILABLE."""
```

- Returns the `outside_diff` dict (`{pixels, max_absdiff, mean_absdiff}`)
  when `affected_expanded` is present.
- Returns **`None` when unavailable** — i.e. legacy v1 ops whose recorded
  affected set predates `affected_expanded` semantics, or any caller without
  a trustworthy boundary. **None means "not checked", never "passed".**
  Callers must surface it as `validation.preservation = null` (unchecked);
  gate logic treats null as *not-a-pass* for new ops (new ops always carry
  `affected_expanded`, so null can only arise on imported/legacy paths).
- There is deliberately no code path that fabricates `{max_absdiff: 0}` for
  an unavailable check.

### 3.3 Validation record on Result/OpRecord

```json
"validation": {
  "preservation": {"pixels": 900000, "max_absdiff": 0, "mean_absdiff": 0.0},
  "endpoint": "pass",
  "endpoint_error_px": 2.1,
  "gates_run": ["G_OFF_CANVAS","G_SCALE","G_COMPLETENESS","G_PRESERVATION","G_DIMS","G_ALPHA","G_ENDPOINT","G_DEGRADED_ACCOUNTING"]
}
```

`preservation: null` for legacy-imported ops (see §3.2). `endpoint: "n/a"`
for color/fill.

## 4. Provider-failure taxonomy → user-visible states

| Condition | Code | Result exists? | User sees | Allowed next step |
|---|---|---|---|---|
| weights missing | `E_PROVIDER_MISSING` | no | "provider unavailable: weights not acquired — `sement providers acquire <id>`" | acquire, or pick another provider/op |
| deps/device unavailable | `E_PROVIDER_MISSING` | no | reason verbatim (e.g. "CUDA unavailable") | fix env, or base-bundle fallback |
| licence blocked | `E_PROVIDER_MISSING` | no | licence reason (never "just download it") | accept licence at acquire, or other provider |
| provider crashed/failed mid-call | `E_PROVIDER_FAILED` | no | "provider failed; session was reset" | retry (fresh session), other provider |
| SD safety flagged | `E_SAFETY_BLOCKED` | **no — never committable** | "generation refused by the safety checker" | retry, rephrase prompt, or explicit recorded opt-out |
| SD unflagged black frame | `E_PROVIDER_FAILED` | no | "generator returned a black frame (provider failure — not a safety block)" | retry/other provider; distinct from block |
| endpoint >40px | `E_VALIDATION_FAILED` | preview shown, **not committable** | "target unreachable (err Npx)" | adjust target_tip |
| endpoint 15–40px / classical fills | — (degraded result) | yes, flagged | "degraded: <reasons>" | commit only via explicit confirm (persisted), or reject |
| off-canvas target | `E_OFF_CANVAS` | no | "target tip is outside the canvas" | move target inside |
| scale out of range | `E_INVALID_SCALE` | no | "scale N outside [0.7, 1.6]" | adjust target_tip |
| stale head/region | `E_STALE_PLAN` / `E_INVALID_REGION` | pending may exist | "plan is stale — rebuild preview" | re-preview |

`blocked` (safety) and `failed` (provider/validation) are never conflated in
copy, codes, or metrics. A blocked SD generation is not an empty result and
must never render as one.

## 5. Revisit criteria for confidence

Bands/thresholds may be proposed only with: a calibration set
order-of-magnitude larger than n=143, balanced across strata
(photo/render3d/flat/pixel), entry-level dev/eval split predeclared, and an
out-of-sample demonstration of precision ≥0.90 at coverage ≥0.10 for any
band that would skip human confirmation. Until then: fields separate,
`label=NULL`, warnings-only below 0.35, no band, no gate.

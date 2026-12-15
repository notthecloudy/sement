# Editing pipeline — operation lifecycle, plan/result/op records, capability catalogue

Status: production design (schema v2). Evidence base: `docs/validation-2/`
(report, structural-editing-results, confidence-calibration, generative-safety,
segmentation-results) and current code `src/sement/engine.py`,
`src/sement/ops/warp.py`, `src/sement/ops/color.py`, `src/sement/composite.py`.

Runtime posture (all production lanes): Python 3.12 engine retained. Rust only
for the Tauri shell and future PyO3 accelerator crates behind the same op
functions, when the ADR-0004 quantified trigger fires (a single op ≥50–100ms
and ≥3× faster in Rust, or profiled ops collectively >30% of end-to-end
runtime after the session-cache fix), with golden byte-parity tests or it does
not merge. No Rust core: verified 2026-12-15 there is no maintained Rust
SAM2/Grounding-DINO stack and no Rust SD-inpaint stack fit for this product
(candle SD inpaint is example-grade; burn has no SD; tract is txt2img-only).
See ADR-0004 (narrows ADR-0003 §3).

## 1. Governing rules

1. Reusable capability ops, not an instruction catalogue. Callers compose
   `color`, `warp`, `fill` ops with typed params. No op knows natural language.
2. Every edit runs the staged lifecycle: **plan → execute/preview → validate →
   commit or reject**. There is no direct-to-commit path.
3. Edit targets are `accepted` regions only. Proposals never reach `build_plan`
   (see `project-format.md` region v2). Violation: `E_INVALID_REGION`.
4. No stage failure produces a pending result or mutates project state.
5. Degraded results commit only with explicit `confirm_degraded=true`, persisted
   on the op record. The PoC behaviour (commit silently accepts `degraded`)
   is removed.
6. Structural ops (`warp`) run the staged pipeline of ADR-0010. Detail:
   `reconstruction-architecture.md`.

## 2. Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Planned: build_plan(request)
    Planned --> Executing: preview(result) / execute_plan(plan)
    Executing --> Failed: any stage raises
    Executing --> Validated: composite + validate passes
    Validated --> DegradedReady: endpoint 15-40px or stage degraded flags
    Validated --> ReadyToCommit: endpoint <=15px (warp) / n/a (color, fill), not degraded
    DegradedReady --> ReadyToCommit: confirm_degraded=true at commit
    DegradedReady --> [*]: commit without confirm_degraded => E_DEGRADED_UNCONFIRMED
    ReadyToCommit --> Committed: commit(result) under writer lock, head rechecked
    Executing --> [*]: reject(result): pending row dropped, blobs left for GC
    Validated --> [*]: reject(result)
    DegradedReady --> [*]: reject(result)
    Failed --> [*]: no pending row, no DB mutation
    Committed --> [*]
```

`preview == build_plan + execute_plan` and persists a *pending* result only
(Python API `Engine.preview`, `save_pending`). Pending results live in the
`pending` table in `project.db` (schema v2), never in a loose `pending.json`.
Preview blobs are CAS blobs like every other blob (see `project-format.md`).

### Stale-plan rules

A plan or stored result is usable only while **all** hold:

| # | Rule | Check | Error |
|---|---|---|---|
| 1 | Head unchanged: `plan.head_op_hash == project.head_op_hash` (hash-chain tip) | `build_plan` expected head, `execute_plan`, `commit` all recheck | `E_STALE_PLAN` |
| 2 | Target region still exists and `status == accepted` | region lookup at execute and commit | `E_INVALID_REGION` |
| 3 | Target region geometry current (`stale == false` for its mask) | at execute | `E_STALE_PLAN` |
| 4 | Provider still `available` in registry | at execute (registry may have changed since plan) | `E_PROVIDER_MISSING` |
| 5 | Degraded commit explicitly confirmed | at commit when `result.degraded` | `E_DEGRADED_UNCONFIRMED` |

`plan_hash` binds op, region, params, provider, seed, `head_op`,
`head_op_hash`, and `input_blob`. Any head movement invalidates every
outstanding plan — including undo/redo head moves, because `head_op_hash`
changes. There is no time-based expiry; head identity is the expiry.

PoC note: today staleness is the integer `head_op` only. v2 adds
`head_op_hash` because after orphan-until-GC branching (see
`history-and-transactions.md`) two different ops can share an index on
different branches.

## 3. Records v2

### 3.1 PlanRequest (input)

```python
@dataclass
class PlanRequest:
    op: str                      # "color" | "warp" | "fill" (catalogue name also accepted, see §4)
    region_id: str               # REQUIRED for production path; character_id/label selector is a preview-time convenience only, resolved to region_id inside build_plan and frozen on the Plan
    character_id: str | None = None
    label: str | None = None
    params: dict = field(default_factory=dict)   # validated against op param schema
    provider_id: str | None = None               # default per op (DEFAULT_PROVIDER)
    seed: int | None = None
    actor: str = "user"          # "user" | "mcp" | "nl-translator" | "system"
    confirm_degraded: bool = False
```

Removed in v2: `confirm_low_confidence`. It gated on an uncalibrated detection
score (Brier 0.2416 vs base-rate 0.2397; see ADR-0007). Accepted regions are
ungated by score; proposals must be accepted by a human first. The `<0.35`
detection signal survives only as analyse-time warning text
(`confidence-and-validation.md`).

### 3.2 Plan

```python
@dataclass
class Plan:
    plan_id: str                 # plan_hash[:16], unchanged from PoC
    plan_hash: str               # SHA256 of canonical JSON below
    op_type: str                 # "color" | "warp" | "fill"
    catalogue_op: str            # e.g. "warp.extend" (display/UX name, §4)
    region_id: str               # resolved, accepted
    character_id: str | None
    label: str | None
    params: dict                 # effective params AFTER defaults and category forcing (e.g. pixel_art feather_px=0)
    provider_id: str             # requested provider (actual recorded on Result)
    seed: int | None
    actor: str
    confirm_degraded: bool
    head_op: int                 # linear index of head at plan time (display)
    head_op_hash: str            # hash-chain tip at plan time (authoritative staleness key)
    input_blob: str              # head image blob
    region_mask_blob: str        # mask of region_id at plan time (masks immutable, so this is also the execute-time mask)
    requested_affected_pixels: int
    requested_affected_fraction: float   # PoC fields affected_fraction/mask_pixels retained under these names
```

`plan_hash = SHA256(canonical_json({op_type, catalogue_op, region_id,
region_mask_blob, params, provider_id, actor, confirm_degraded, seed,
head_op, head_op_hash, input_blob}))` — PoC formula extended with
`head_op_hash`, `region_mask_blob`, `catalogue_op`, `actor`,
`confirm_degraded`. Canonical JSON: sorted keys, as `_canonical_json` today.

### 3.3 Result (preview output)

```python
@dataclass
class Result:
    result_id: str               # uuid4 hex
    plan_id: str
    plan_hash: str
    op_type: str
    catalogue_op: str
    region_id: str
    params: dict                 # effective params echoed from Plan
    seed: int | None
    actor: str
    confirm_degraded: bool       # echoed; commit re-checks
    head_op: int
    head_op_hash: str
    input_blob: str
    preview_blob: str            # composited full image (CAS)
    candidate_blob: str          # pre-composite candidate (CAS)
    affected_expanded_blob: str  # feather(union of all stage sets); THE preservation boundary
    stage_blobs: dict[str, str]  # {"source":…, "destination":…, "holes":…, "vacated":…, "reconstructed_holes":…, "reconstructed_vacated":…} — only non-empty sets present
    holes_blob: str | None       # = stage_blobs.get("holes"); replaces PoC uncertainty_blob semantics for warp
    uncertainty_blob: str | None # DEPRECATED alias of holes_blob (v1 import/read compat only)
    metrics: dict                # provider metrics + validation summary (see below)
    degraded: bool
    degraded_reasons: list[str]  # non-empty iff degraded; codes in confidence-and-validation.md
    endpoint_error_px: float | None   # warp only; None for color/fill
    achieved_tip: list[float] | None  # warp only
    validation: dict             # {"outside_diff": {pixels, max_absdiff, mean_absdiff}, "endpoint": "pass"|"degraded"|"fail"|"n/a", "preservation": "pass"|null}
    actual_provider: str
    providers_used: list[str]    # may contain >1 id for staged warp (transform + reconstruction providers)
```

`metrics` additions in v2 (all ops): `affected_expanded` breakdown —
`{source, destination, holes, vacated, reconstruction, feather_ring, total}`
pixel counts; `requested_affected_pixels`; per-stage provider ids under
`metrics["stage_providers"]`. `outside_diff` is computed against
`affected_expanded` (PoC computed it against the feathered raw affected set;
for `warp` the PoC affected set was `footprint | mask`, which excludes
vacated-only pixels — a widening this design closes, see
`reconstruction-architecture.md` §3).

### 3.4 OpRecord v2 (committed)

Persisted fields (`project-format.md` §3 for the SQL mapping):
`op_id` (uuid4 hex), `index`, `parent_id` (op_id or null), `parent_hash`,
`op_hash`, `type`/`op_type`, `catalogue_op`, `plan_hash`, `region_id`,
`input_blob`, `output_blob` (= `preview_blob`), `affected_blob`
(= `affected_expanded_blob`), `stage_blobs`, `uncertainty_blob` (deprecated
alias, written only for v1-shaped readers), `params`, `seed`, `actor`,
`confirm_degraded`, `providers_used`, `stage_providers`, `degraded`,
`degraded_reasons`, `endpoint_error_px`, `metrics`, `ts`.

Hash chain: `op_hash = SHA256(canonical_json({parent_hash, index, op_type,
catalogue_op, plan_hash, region_id, input_blob, output_blob, affected_blob,
params, seed, actor, confirm_degraded, providers_used, degraded}))`;
genesis `parent_hash` for the first op is
`SHA256("sement-v2-genesis:" + project_id)`.

## 4. Capability op catalogue

Namespaced catalogue names map onto the three engine `op_type`s. Status
vocabulary is the validation-2 decision gate: **demonstrated**,
**demonstrated with limitations**, **experimental**, **not demonstrated**.
Status is shown in every surface (CLI, MCP, UI) — an experimental op is never
presented as a plain op.

| Catalogue op | engine op_type | Status | Default provider | Other allowed providers | Typed params (required *) |
|---|---|---|---|---|---|
| `color.recolour` | color | Demonstrated | `core-color` | — | `target_hex*`, `strength` (default 1.0), `feather_px` (default 2.0) |
| `warp.extend` | warp | Demonstrated with limitations | `core-warp` (TransformProvider) | none in v2 | `anchor*`, `tip*`, `target_tip*`, `feather_px` (default 3.0) |
| `warp.shorten` | warp | Demonstrated with limitations | `core-warp` | none in v2 | same as extend; `target_tip*` gives scale <1 |
| `warp.move` | warp | **Experimental** | `core-warp` | none in v2 | same; rotation+axial-scale about `anchor` only, **no bending**; scale must be in [0.7, 1.6] |
| `warp.bend` | warp | **Experimental — no provider** | — | — | `bend_point*`, `target_tip*`. No TransformProvider implements bending; `build_plan` refuses with `E_PROVIDER_MISSING`. Listed so UX copy never implies support. |
| `pose.adjust` | warp | **Experimental — no provider** | — | — | skeleton params. No provider; refused as above. |
| `fill.erase` | fill | Demonstrated with limitations | `classical-telea` | `lama-onnx` | `feather_px` (default 2.0), `radius` (Telea, default 5) |
| `fill.reconstruct` | fill | Demonstrated with limitations | `classical-telea` | `lama-onnx`, `sd-inpaint` (never `pixel_art`) | `prompt` (required iff provider is `sd-inpaint`), `negative_prompt`, `steps`, `guidance`, `feather_px`, `radius` |
| `fill.sd_inpaint` | fill | Demonstrated with limitations | — (`sd-inpaint` explicit only) | — | as `fill.reconstruct` with `provider_id="sd-inpaint"` |

Notes:

- `warp.move` is the same machinery as extend/shorten with a rotated target
  axis (measured once, S9: endpoint err 3.7px, scale 1.171, vacated MAE 27.49,
  ghost visible). "Move" never implies bending or reposing.
- Reconstruction of warp holes/vacated sets is **stage-internal**, not a user
  op: the user picks transform params; the pipeline picks reconstruction
  providers per set-kind (`reconstruction-architecture.md`). `fill.erase` /
  `fill.reconstruct` are the user-facing ops on an accepted region mask.
- `sd-inpaint` on `pixel_art` is refused at plan time (existing PoC check,
  kept) and again inside the provider.
- Param validation is per-op schema at `build_plan`; unknown params are
  rejected, not silently folded (PoC folds top-level convenience keys into
  params — v2 keeps the convenience keys but records the effective params).

## 5. Structural staging (summary)

Full design: `reconstruction-architecture.md`, ADR-0010. The pipeline:

1. **Identify** — `region_id` of an `accepted` region is required. Selector
   conveniences (`character_id`/`label`) resolve at plan time only.
2. **ExpandAffected** — compute disjoint sets: source, destination, holes,
   vacated. `affected_expanded = feather(union incl. reconstruction sets)`.
3. **Transform** — `TransformProvider` returns candidate + footprint +
   `achieved_tip` + metrics. Current warp: rotation + axial scale about
   anchor, scale ∈ [0.7, 1.6], no bending. Off-canvas `target_tip` refused
   pre-transform with `E_OFF_CANVAS` (no clamping).
4. **Reconstruct** — per set-kind (`vacated` / `holes`), never one generic fill.
5. **Composite** — hard gate: `outside_diff` on `affected_expanded` must be 0.
6. **Validate** — endpoint ≤15px pass / 15–40px degraded / >40px fail.
   Degraded commits need persisted `confirm_degraded=true`.

Current-code flaws this removes, stated explicitly:

- `ops/warp.py` fuses hole-filling into the warp (Telea over the pre-warp
  image, holes returned only as the uncertainty mask). v2: warp returns raw
  `holes` set; reconstruction is a separate stage with its own provider and
  metrics.
- `Engine.commit` silently accepts `degraded=True` results. v2: commit raises
  `E_DEGRADED_UNCONFIRMED` unless `confirm_degraded=true` was on the plan and
  is persisted on the op.

## 6. Natural language → plan (optional layer)

NL is an optional, provider-independent translator in front of the same
pipeline. The engine is fully useful without any LLM: typed ops above are the
product surface.

```text
user text
  -> NLPlanTranslator.translate(text, project_context)   # optional component; may be absent
  -> {"request": PlanRequest-shaped dict, "ambiguities": [...], "assumptions": [...]}
  -> build_plan(request)                                  # identical gates, identical catalogue
  -> preview -> user sees preview + assumptions/ambiguities -> commit
```

Rules:

1. The translator produces a **structured plan request only**. It never calls
   `execute_plan` or `commit`, never accepts a region proposal, and never sets
   `confirm_degraded=true` on the user's behalf. Auto-commit from text is
   forbidden.
2. Ambiguity is surfaced, not resolved silently: unresolved region selector →
   `E_AMBIGUOUS` with candidate regions; missing param (e.g. no target colour)
   → listed in `ambiguities`, plan refused until supplied. Every assumption
   the translator made (default feather, chosen provider, resolved label) is
   returned in `assumptions` and shown with the preview.
3. The translator is provider-pluggable (`translate(text, context) ->
  TranslationResult`) so a local model, a future hosted model, or no model at
   all can sit behind it. Absence of a translator disables the NL entry point
   only; CLI/MCP typed ops are unaffected.
4. `actor="nl-translator"` is recorded on Plan/Result/OpRecord whenever a
   request originated from translation, so history shows provenance.

## 7. Errors from this layer

| Code | Raised by | Meaning |
|---|---|---|
| `E_STALE_PLAN` | build/execute/commit | head moved, or region stale |
| `E_INVALID_REGION` | build/execute | region missing, not `accepted`, empty, or >95% of frame |
| `E_NO_TARGET` / `E_AMBIGUOUS` | selector resolution | no match / multiple matches |
| `E_OFF_CANVAS` | ExpandAffected (pre-transform) | `target_tip` outside canvas; no clamp |
| `E_INVALID_SCALE` | Transform stage | axial scale outside [0.7, 1.6] |
| `E_PROVIDER_MISSING` | build/execute recheck | provider unknown/unavailable/`license_blocked` |
| `E_DEGRADED_UNCONFIRMED` | commit | degraded result without `confirm_degraded=true` |
| `E_VALIDATION_FAILED` | Validate stage | deterministic gate failed (`confidence-and-validation.md`) |
| `E_SAFETY_BLOCKED` | reconstruction (SD) | safety checker flagged; never committable |

# Provider architecture — protocols, registry, session management, asset lifecycle

Status: production design v2. Decision record: ADR-0009. Current code:
`src/sement/providers/{base,grounding_sam,sd_inpaint,lama,manual,classical}.py`,
`src/sement/registry.py`. Providers today load-and-delete per call (SD pipeline
deleted in `finally`, LaMa session per call, GDINO+SAM loaded and released
inside every `segment()` call). v2 replaces that with cached sessions behind
one manager, without changing provider maths.

Runtime posture: Python 3.12 engine retained; Rust only Tauri shell + future
PyO3 accelerators on profile trigger with golden parity; no Rust core (no
maintained Rust SAM2/GDINO; candle SD example-grade only; burn no SD; tract
txt2img only — verified 2026-12-15).

## 1. Capability taxonomy

Provider `kind` values (registry `kind` field):

| kind | Role | v2 members | Bundle tier |
|---|---|---|---|
| `segment` | image + prompts → region drafts | `manual` (supplied masks), `grounding-sam` (composite: GDINO sub-session + SAM sub-session) | manual: base. grounding-sam: generative extra (weights user-acquired) |
| `transform` | geometry: image + mask + typed params → candidate+footprint+holes+vacated+achieved_tip | `core-warp` (promoted to a real provider object behind the new protocol) | base |
| `inpaint` (ReconstructionProvider) | fill a mask/set → candidate | `classical-telea`, `lama-onnx`, `sd-inpaint` | classical: base. lama: base weights (Apache-2.0, user-acquired ONNX). sd: generative extra, user-acquired, OpenRAIL |
| `color` | deterministic colour op | `core-color` | base |

Base bundle = `manual`, `classical-telea`, `core-color`, `core-warp`,
`lama-onnx` (weights permitting). Generative extras are opt-in installs:
`grounding-sam`, `sd-inpaint`. A missing extra degrades the registry entry to
`missing_weights`/`unavailable` — it never blocks opening a project or running
base ops (§4, `project-format.md` portability).

## 2. Registry metadata schema (R7 fields)

Extends today's `ProviderInfo` (`id, kind, version, licence_spdx,
vram_estimate_mb, status, reason`). New fields are mandatory for weight-bearing
providers, null/defaulted for weightless ones:

| Field | Type | Meaning |
|---|---|---|
| `id` | str | canonical id (`lama-onnx`, `sd-inpaint`, `grounding-sam`, `manual`, `classical-telea`, `core-color`, `core-warp`) |
| `kind` | str | §1 taxonomy |
| `version` | str | provider implementation version |
| `licence_spdx` | str | SPDX id of **weights** (project code is Apache-2.0 separately — ADR-0001). Existing misspelled `licence_spdx` attribute kept; `license_spdx` alias kept |
| `vram_estimate_mb` | int | conservative peak for budget arithmetic (§5); 0 = CPU-only |
| `status` | enum | `available \| missing_weights \| unavailable \| license_blocked \| error` |
| `reason` | str\|null | human-readable status detail; surfaced verbatim in errors |
| `env_var` | str\|null | primary env override (`SEMENT_GDINO_MODEL`, `SEMENT_SAM2_MODEL`, `SEMENT_SD_INPAINT_MODEL`, `SEMENT_LAMA_MODEL`) |
| `source_url` | str\|null | canonical upstream location of the pinned asset(s) |
| `revision` | str\|null | pinned revision/commit of the asset (HF pins §6) |
| `expected_sha256` | str\|null | SHA-256 the acquired asset must match (per-file for multi-file snapshots: map filename→sha256) |
| `size_bytes` | int\|null | expected asset size for download verification |
| `local_path` | str\|null | resolved local snapshot path (from arg/env/default), null when unset |
| `bundle_tier` | enum | `base \| generative` |
| `supported_set_kinds` | list[str] | reconstruction providers only: subset of `["holes","vacated","erase","fill"]` (§ reconstruction-architecture §2.4). `lama-onnx` excludes `"vacated"` |
| `sub_sessions` | list[str] | composite providers: session keys managed separately (`grounding-sam` → `["gdino-tiny","sam2.1-small"]`) |

Status rules:

- `available`: weights present **and** hash/size verification passes **and**
  runtime deps importable.
- `missing_weights`: no local asset, or asset fails hash/size check (reason
  distinguishes "unset" vs "mismatch — re-acquire").
- `unavailable`: deps missing, or required device absent (SD without CUDA).
- `license_blocked`: asset could be fetched but its licence forbids the
  distribution/use in this build (e.g. an OpenRAIL asset in a build that has
  not recorded licence acceptance, or a non-commercial asset). Distinct code
  path from `missing_weights` so users are never told to "just download it".
- `error`: probe itself failed (corrupt config, import crash). Registry
  probing must never raise into callers — today the probes already swallow
  import/CUDA exceptions; v2 keeps that contract.

`capabilities()` stays pure and local: no downloads, no model loads, no
network. It may stat/hash local files.

## 3. Protocol contracts

Signatures are pythonic; all providers expose `info: ProviderInfo`. Every
call accepts keyword `cancel: Callable[[], bool] | None` (cooperative
cancellation, checked between internal stages) and merges `params` dicts as
today. Return tuples stay `(candidate, second, metrics)` for compat, with
semantics fixed per protocol.

```python
class SegmentProvider(Protocol):
    info: ProviderInfo
    def segment(self, image: np.ndarray, prompts: list[str],
                threshold: float = 0.25, *,
                cancel: Callable[[], bool] | None = None) -> list[SegmentDraft]: ...
```

`SegmentDraft` unchanged (`label, mask, mask_bytes, bbox, confidence,
character_id, region_id, provenance`), except confidence production:
**`Confidence(detection=score, label=None, mask_iou_pred=iou)`** for
`grounding-sam` from v2 (label aliasing removed — ADR-0007). Manual drafts:
all three `None` (already true). `mask_iou_pred` is diagnostic-only, forbidden
in gating.

New protocol:

```python
@dataclass
class TransformParams:
    anchor: list[float]
    tip: list[float]
    target_tip: list[float]
    kind: str                      # source kind; pixel_art forces nearest
    # feather_px is an ENGINE/composite concern, deliberately absent here

@dataclass
class TransformResult:
    candidate: np.ndarray          # warp sampling applied; holes NOT filled
    footprint: np.ndarray          # destination mask (bool)
    holes: np.ndarray              # destination pixels with sampled source outside source mask
    vacated: np.ndarray            # source pixels not in footprint
    achieved_tip: list[float] | None
    metrics: dict                  # scale, axis, target_axis, tip_displacement — no "degraded", no "hole_fill" (reconstruction owns those now)

class TransformProvider(Protocol):
    info: ProviderInfo
    def transform(self, image: np.ndarray, mask: np.ndarray,
                  params: TransformParams, *,
                  cancel: Callable[[], bool] | None = None) -> TransformResult: ...
```

`core-warp` implements this by splitting today's `warp_stretch`: map building
+ remap + footprint/holes computation stay; the Telea hole fill and the
`degraded`/`hole_fill` metrics leave (they become the `classical-telea`
reconstruction call on the `holes` set).

```python
class InpaintProvider(Protocol):   # a.k.a. ReconstructionProvider when called per set-kind
    info: ProviderInfo
    def inpaint(self, image: np.ndarray, mask: np.ndarray,
                params: dict | None = None, *,
                cancel: Callable[[], bool] | None = None
                ) -> tuple[np.ndarray, np.ndarray | None, dict]: ...
```

Contract changes from today:

1. `params["set_kind"]` is required when the engine drives reconstruction
   (`"holes"|"vacated"|"erase"|"fill"`); providers reject set-kinds not in
   `info.supported_set_kinds` with `E_PROVIDER_MISSING`.
2. Second return value is the **filled mask** (pixels actually written),
   not `None`/uncertainty. Engine unions it into `affected_expanded` and
   verifies subset-of-assigned-set (§ reconstruction-architecture §2.4).
3. `classical-telea` keeps returning `metrics["degraded"]=True` (truthful:
   Telea is a degraded fill), which feeds the result-level degraded reasons.

Session contract (all weight-bearing providers): `load()`/`unload()` or
constructor-injected session, plus `reset()` that drops a poisoned session.
`ProviderSessionManager` (§4) owns instances; providers must also remain
usable standalone (today's injection seams for tests stay).

## 4. ProviderSessionManager (in-process, single-flight)

```mermaid
stateDiagram-v2
    [*] --> Absent: registry lookup
    Absent --> Loading: acquire(provider_id)
    Loading --> Resident: load ok
    Loading --> Absent: load fails (status -> error/missing_weights surfaced)
    Resident --> InUse: single-flight lock acquired
    InUse --> Resident: call ok (LRU timestamp refreshed)
    InUse --> Evicted: call raises => entry dropped, reset() attempted
    Resident --> Evicted: LRU eviction for VRAM budget / unload()
    Evicted --> Loading: next acquire
    Evicted --> [*]: shutdown
```

Design:

- **Single-flight per provider**: one lock per session key
  (`grounding-sam/gdino-tiny`, `grounding-sam/sam2.1-small`, `sd-inpaint`,
  `lama-onnx`). Concurrent calls for the same key serialise; different keys
  may overlap only if the VRAM budget allows (§5). CPU providers use the same
  path (LaMa session cached instead of per-call creation — today
  `lama.py` creates a fresh `InferenceSession` per `inpaint`).
- **Cached singletons**: `acquire(key)` returns the resident instance or
  loads once. `grounding-sam` keeps its two-stage internal order (GDINO for
  all prompts → release-or-evict → SAM per box) but SAM now stays cached
  across `segment()` calls; GDINO is the first eviction candidate while SAM
  is resident.
- **LRU eviction by budget**: ordered by last-use; on acquire, evict
  least-recently-used resident sessions (calling their `unload()`/`reset()`
  + `torch.cuda.empty_cache()` where applicable) until
  `sum(vram_estimate_mb of resident + new) <= vram_budget_mb`.
- **Exception evicts**: any exception escaping a provider call drops that
  session entry (best-effort `reset()`), so a poisoned CUDA context is never
  reused. Next acquire reloads fresh.
- **Timeouts between stages**: stage deadlines (config
  `provider_stage_timeout_s`, defaults: segment 180, transform n/a,
  reconstruction 120, sd 300) checked at stage boundaries via the `cancel`
  callback plumbing. Honest limitation: in-process timeouts are cooperative —
  a hung CUDA kernel cannot be interrupted from Python. Timeout ⇒ evict +
  `E_PROVIDER_FAILED`. **Workers are deferred** (below).
- **Cooperative cancel**: `cancel()` consulted per GDINO prompt, per SAM box,
  per reconstruction set. Cancelled ⇒ `E_PROVIDER_FAILED` with reason
  `cancelled`, session evicted if mid-inference.

### Deferred workers (trigger-based)

Providers stay in-process until a trigger fires: **a provider segfault, hang,
or OOM that corrupts the host process despite eviction**. Then *only that
provider* moves out-of-process behind the identical protocol (same registry
entry, same session-manager interface, subprocess/worker transport swapped
inside). No speculative worker framework in v2.

## 5. VRAM budget arithmetic (6GB target)

Budget: `vram_budget_mb` default **5120** of 6144MB total (leaves ~1GB for
display/compositor/driver). Estimates are loader-peak (conservative), from
measurements: GDINO ~1.05GB peak measured (1055MB, E1 spike + validation-2),
SAM ~0.29GB (293MB), SD 1.26GB inference-only / **2.16GB load+infer peak**
measured.

| Session key | `vram_estimate_mb` | Basis |
|---|---:|---|
| `gdino-tiny` | 1100 | measured peak 1055 + margin (today's `VRAM_ESTIMATE_MB`) |
| `sam2.1-small` | 320 | measured 293 + margin |
| `sd-inpaint` | 2160 | load+inference peak (not the 1300 inference-only figure still in code — v2 raises the estimate to the measured loader peak) |
| `lama-onnx` | 0 | CPUExecutionProvider (RAM, not VRAM) |
| `manual`, `classical-telea`, `core-color`, `core-warp` | 0 | CPU/deterministic |

Coexistence rules that fall out of the arithmetic:

- `gdino-tiny + sam2.1-small` = 1420 ≤ 5120: both resident is affordable, but
  policy still evicts GDINO first while SAM is resident (LRU + stage order),
  because segment() never needs both simultaneously and freeing GDINO first
  maximises headroom for a following SD call.
- `sd-inpaint` (2160) + `sam2.1-small` (320) = 2480: fits. `sd-inpaint` +
  all three = 3580: fits. So on the 6GB target the budget rarely binds — it
  binds on smaller cards and at larger input resolutions, which is exactly
  when eviction must be automatic rather than user-managed.
- Sequential-stage rule kept from ADR-0002: within one `segment()` call GDINO
  finishes all prompts before SAM loads (unchanged maths order).

If `sum(resident) + new > budget` even after evicting everything else, load
fails with `E_PROVIDER_FAILED` reason `vram_budget` naming the numbers —
never an OOM crash as the first signal.

## 6. Model asset lifecycle

```text
acquire (explicit CLI: sement providers acquire <id> [--accept-license])
  -> download to staging dir (NEVER at inference; providers never download)
  -> verify size_bytes + expected_sha256 (per file for snapshots)
  -> move into place at env-resolved local_path
  -> register (registry probe now reports available)
  -> load (first acquire() by ProviderSessionManager)
  -> evict / reset (LRU, exception, unload)
```

Rules:

1. **Downloads are explicit and hash-verified, NEVER at inference.** Provider
   constructors, `provider_info()` probes, and `load()` perform zero network
   access (today's contract, kept). `acquire` is the only network path and it
   refuses to overwrite an existing verified asset.
2. HF revision pins (research lane, recorded in registry `revision` at
   implementation time with full hashes; prefixes here):
   `sd-inpaint` `stable-diffusion-v1-5/stable-diffusion-inpainting` @
   `8a4288a7…`; `sam2.1-small` `facebook/sam2.1-hiera-small` @ `ee5bba1d…`;
   `gdino-tiny` `IDEA-Research/grounding-dino-tiny` @ `a2bb814d…`.
   Unpinned "latest" snapshots are not acceptable assets.
3. Licence gate: OpenRAIL assets (`sd-inpaint`) require explicit acceptance
   recorded at acquire time (`--accept-license`); without it the registry
   reports `license_blocked`, not `available`. Non-commercial assets are
   never acquirable into a release build (ADR-0001 exclusions stand).
4. Hash mismatch ⇒ asset quarantined (renamed `.bad-<sha>`), status
   `missing_weights` with reason naming expected vs actual sha256. No silent
   fallback to an unverified copy.

## 7. SD safety (provider-level, shipped policy)

Kept exactly as implemented in Validation 2 (`sd_inpaint.py`): resolution
constructor > env `SEMENT_SD_SAFETY_CHECKER` > **default ON**; flagged ⇒
`E_SAFETY_BLOCKED` before any candidate exists; unflagged all-black ⇒
provider failure; metrics `safety_checker`, `nsfw_detected`,
`safety_checker_warning` on every run. The session manager must never cache a
pipeline with the checker swapped out across calls: today's
`_sement_saved_safety_checker` stash/restore survives into the cached-session
design, and eviction-on-exception covers a pipeline left in a bad state.

## 8. Failure taxonomy

| Registry status | Engine error code | User-visible meaning | Committable? |
|---|---|---|---|
| `missing_weights` | `E_PROVIDER_MISSING` | "weights not acquired; run `sement providers acquire <id>`" | n/a (no result) |
| `unavailable` | `E_PROVIDER_MISSING` | dependency/device missing; reason names it | n/a |
| `license_blocked` | `E_PROVIDER_MISSING` | licence acceptance required / asset not distributable here | n/a |
| `error` | `E_PROVIDER_MISSING` at plan, `E_PROVIDER_FAILED` at execute | probe/load failed; reason preserved | n/a |
| (available, call raises) | `E_PROVIDER_FAILED` | provider ran and failed; session evicted | no result |
| SD flagged | `E_SAFETY_BLOCKED` | generation refused by safety checker; retry/rephrase/opt-out | **never** |
| SD unflagged black | `E_PROVIDER_FAILED` | broken generation, distinct from a block | no result |
| set-kind unsupported | `E_PROVIDER_MISSING` | provider cannot do this set-kind (e.g. LaMa + vacated) | n/a |
| VRAM budget exceeded | `E_PROVIDER_FAILED` | numbers in reason; evict/close other apps | no result |
| cancelled / stage timeout | `E_PROVIDER_FAILED` | reason `cancelled`/`stage_timeout` | no result |

Full user-state mapping: `confidence-and-validation.md` §4.

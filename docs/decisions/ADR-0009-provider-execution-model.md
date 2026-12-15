# ADR-0009: In-process ProviderSessionManager (cached singletons, single-flight, LRU VRAM eviction); workers deferred by trigger

- Status: Accepted
- Date: 2026-12-15

## Context

Today every weight-bearing provider loads and deletes per call:

- `sd_inpaint.py`: pipeline loaded per `inpaint()` call, `del pipe` +
  `empty_cache()` in `finally` (1.26GB inference peak, 2.16GB load+infer peak
  on RTX 3050 6GB — reloading that per preview dominates latency).
- `lama.py`: fresh ONNX `InferenceSession` per call.
- `grounding_sam.py`: GDINO loaded, run over all prompts, released; SAM2
  loaded per `segment()` call and released (`_release` + `gc.collect()` +
  `empty_cache()` in both `finally` blocks). Measured per-image segment wall
  5.07s programmatic median *including* per-call loads; load probes GDINO
  3.42s / SAM 0.29s.

Per-call load/delete is safe but wasteful, and nothing coordinates residency:
two providers can contend for VRAM with no budget view. The question is the
execution model for production: in-process cached sessions, per-call
subprocesses, or permanent worker processes.

Measurements for budget arithmetic (6GB target, 5120MB usable budget):
GDINO ~1.05GB peak (1055MB), SAM ~0.29GB (293MB), SD 1.26GB inference-only /
2.16GB load+infer peak.

## Decision

1. **In-process `ProviderSessionManager`.** Providers run in the engine
   process. The manager owns session instances keyed by
   `(provider_id, sub_session)` — `grounding-sam` splits into `gdino-tiny`
   and `sam2.1-small` keys (it is a composite; its two stages have separate
   residency needs).
2. **Cached singletons.** `acquire(key)` loads once, reuses across calls.
   SAM stays resident across `segment()` calls; GDINO is evicted first while
   SAM is resident (LRU + stage order; the existing GDINO-before-SAM
   sequencing inside a call is unchanged). SD pipeline and LaMa ONNX session
   are cached likewise.
3. **Single-flight per key.** One lock per session key; concurrent acquires
   for the same key serialise. Distinct keys overlap only within budget.
4. **LRU eviction by `vram_estimate_mb` budget** (`vram_budget_mb` default
   5120 of 6144MB). On acquire, evict least-recently-used sessions
   (`unload()`/`reset()` + CUDA cache emptying) until the sum fits. Estimates
   use measured loader peaks: gdino-tiny 1100, sam2.1-small 320, sd-inpaint
   **2160** (raised from the code's 1300 inference-only figure), CPU providers
   0. Unfittable ⇒ `E_PROVIDER_FAILED` reason `vram_budget` with numbers,
   never a bare OOM.
5. **Exception evicts.** Any exception escaping a provider call drops that
   session entry (best-effort `reset()`), so poisoned CUDA state is never
   reused; next acquire reloads.
6. **Timeouts between stages + cooperative cancel.** Stage deadlines checked
   at boundaries via the `cancel` callback (per GDINO prompt, per SAM box,
   per reconstruction set). In-process timeouts cannot interrupt a hung CUDA
   kernel — timeout means evict + `E_PROVIDER_FAILED`, honestly labelled.
7. **Workers deferred — trigger-based.** A provider moves out-of-process
   **only** when it segfaults, hangs, or OOMs in a way that corrupts the host
   *despite eviction*. It then moves alone, behind the identical
   registry/protocol/session-manager interface. No worker framework is built
   speculatively.
8. **Asset lifecycle unchanged in spirit:** registry metadata (R7 fields:
   `env_var`, `source_url`, `revision`, `expected_sha256`, `size_bytes`,
   local path), downloads explicit + hash-verified via
   `sement providers acquire`, **never at inference**; HF revision pins
   sd-inpaint `8a4288a7…`, sam2.1-small `ee5bba1d…`, gdino-tiny `a2bb814d…`
   (full hashes recorded in registry at implementation). Status taxonomy:
   `available|missing_weights|unavailable|license_blocked|error`.

## Alternatives considered

- **Status quo (load/delete per call).** Safe, simplest — but SD reload per
  preview is the dominant latency cost and GDINO's 3.42s load repeats per
  analyse. Kept only as the test-injection seam. Rejected as the production
  model.
- **Subprocess per call.** Crash-isolates providers and frees VRAM between
  calls — but pays full load cost every call (same as status quo) plus IPC
  image marshalling, for isolation we have not yet needed. Rejected now;
  per-provider worker is the trigger-based version of this.
- **Permanent worker pool now.** Best isolation/latency trade-off in theory;
  in practice it buys process management, IPC protocol, and lifecycle bugs
  before any measured need. Deferred behind the corruption trigger.
- **One-resident-model-at-a-time hard rule (ADR-0002 PoC form).** On a 6GB
  card the measured peaks sum to ~3.6GB worst-case (all three GPU sessions),
  so a budget-driven LRU subsumes the hard rule with better utilisation;
  the hard rule remains the fallback behaviour when the budget is set low.

## Consequences

- Providers need a real `unload()`/`reset()` contract (today: ad-hoc
  `_release` helpers); cached-session bugs (stale CUDA context, checker
  swapped out on SD pipeline) become possible — mitigated by
  exception-eviction and the SD checker's stash/restore surviving into the
  cached design.
- Stage timeouts are cooperative; a genuinely hung kernel needs the worker
  trigger. This is accepted residual risk, documented not hidden.
- `grounding-sam` stops being one session: registry gains `sub_sessions`
  metadata; eviction can drop GDINO while keeping SAM (the common case).
- VRAM estimates become load-bearing (they drive eviction): wrong estimates
  cause either thrash or OOM. Estimates are therefore measured peaks +
  margin, reviewed whenever a model revision changes.

## Evidence

- `docs/validation-2/segmentation-results.md` §Timing: GDINO load 3.417s,
  SAM 0.292s, per-image walls incl. per-call load, ~1079MB median peak.
- `src/sement/providers/sd_inpaint.py`: per-call load/delete, 1.26GiB
  inference peak comment (E2 spike); research-lane 2.16GB load+infer peak.
- `src/sement/providers/lama.py`: per-call session creation.
- `src/sement/providers/grounding_sam.py`: sequential GDINO→release→SAM,
  `_release`/`empty_cache` in finally blocks.
- ADR-0002 addendum: GDINO 1055MB, SAM 293MB stage peaks.

## Revisit when

- A provider segfaults/hangs/OOM-corrupts the host despite eviction → that
  provider (only) moves out-of-process behind the same protocol.
- Measured peaks change (new model revision, larger inputs) → estimates and
  budget re-derived.
- Multi-user/multi-process hosting (Tauri shell owning the engine differently)
  forces cross-process session coordination.

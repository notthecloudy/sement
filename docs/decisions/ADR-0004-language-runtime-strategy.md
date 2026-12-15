# ADR-0004: Python 3.12 engine retained; Rust as Tauri shell supervisor and triggered PyO3 accelerator only

- Status: **Accepted (conditional in part)** — §§1–2 unconditional;
  §3 (Tauri shell) takes effect only if the §4 spike gate passes,
  else Electron at the shell layer only (frontend/engine unchanged).
  Supersedes the Rust-trigger wording of ADR-0003 §3; ADR-0003's
  Python 3.12-via-uv decision stands.
- Date: 2026-12-15

## Context

The PoC engine is Python 3.12 (uv-pinned), deterministic, with
providers behind a registry and a proven preservation invariant
([final-report.md](../final-report.md),
[validation-2/report.md](../validation-2/report.md)). Question for
production: rewrite the core in Rust, keep Python, or split roles?
Also: how does a desktop GUI (which does not exist yet) talk to the
engine without forking edit semantics into a second implementation?

## Decision

### 1. Engine language: Python 3.12, retained long-term

The engine core (schema/store, plan/preview/commit, compositing, ops,
provider orchestration) stays Python 3.12 via uv. No Rust core rewrite.
Rationale: the ML stack that actually exists for this workload —
Grounding DINO tiny → SAM 2.1 small, LaMa ONNX, SD1.5-inpaint via
diffusers — is Python-native (torch 2.6.0 + torchvision 0.21.0 +
transformers + diffusers, pinned as one tested unit); the deterministic
core's semantics are already implemented and tested in Python; a rewrite
would re-derive the preservation invariant under a new language for no
measured benefit.

### 2. Rust appears in exactly two roles, both trigger-gated

**(a) Tauri desktop shell supervisor** (§3) — process lifecycle only:
spawn/health/cancel/restart the Python sidecar, window/webview
management, capability allow-list. No edit logic in Rust.

**(b) PyO3 accelerator** for a single hot op, only when **all** of the
following hold for that op:

- it costs ≥50–100 ms per call in the Python implementation, **and**
- a Rust implementation is ≥3× faster on the same inputs/hardware, **or**
  profiled ops collectively exceed 30% of end-to-end runtime **after**
  the M0 session-cache fix (per-call model reloads removed);

and only with **golden byte-parity tests**: the Rust kernel's output
blobs must be byte-identical to the Python kernel's on a fixed fixture
corpus (the preservation invariant makes parity checkable exactly —
outside-affected diff must be 0 and affected bytes must match).

This **narrows ADR-0003 §3**: the old triggers ("pixel ops >30% after
numpy optimisation, single-binary requirement, large-res mask
bottleneck") are replaced by the quantified trigger above;
single-binary distribution is now served by the PyInstaller sidecar,
not by a Rust core.

### 3. Desktop stack (conditional on §4)

- **Tauri 2.x** — pin the latest stable 2.x at implementation time;
  **not** 3.0 alpha. Shell + Rust supervisor only.
- **TypeScript frontend**: WebGL2 tiled canvas — 512 px tiles, image
  pyramid + LRU tile cache, mask strokes rasterised client-side,
  stroke commit on pointer-up only. Targets 16 MP pan/zoom and pen
  pressure/coalesced events.
- **PyInstaller Python sidecar**: the engine, packaged; speaks stdio
  newline JSON-RPC. Pixels travel as files/CAS refs — never base64 per
  stroke, never full frames in the text pipe.
- **Base bundle**: manual / classical-telea / colour / warp / LaMa.
  **Generative tier** (sd-inpaint): optional user-triggered download,
  hash-pinned, outside the inference path. Bundled LaMa weights, if
  shipped, are a separate Apache-2.0-noticed, hash-pinned asset per
  ADR-0001 — the runtime never downloads weights (ADR-0001/0003 offline
  rule unchanged).
- **Electron fallback**: if the spike fails, Electron replaces the
  shell layer only. Frontend (TypeScript), sidecar protocol and engine
  are unchanged; only the Rust supervisor role is re-implemented as
  Electron main-process supervision.

### 4. Spike gate (before §3 becomes unconditional)

A time-boxed spike must demonstrate, on the record:

1. WebGL2 tiled canvas: smooth pan/zoom of a 16 MP image via 512 px
   tiles + pyramid/LRU (frame budget fixed before running).
2. Pen pressure + coalesced events delivered through each target
   webview: **WKWebView** (macOS), **WebKitGTK** (Linux), **WebView2**
   (Windows).
3. Sidecar preview round-trip: stroke commit (pointer-up) → engine
   preview → tile updates, within the pre-fixed latency budget.
4. Keyboard-only equivalents for accept/reject/commit (NFR-7).

Pass on all target platforms ⇒ §3 unconditional. Fail ⇒ Electron
shell-only fallback (§3), same frontend/engine. The spike measures
the shell choice only; it cannot change §§1–2.

### 5. MCP stays Python

MCP remains the separate Python stdio entrypoint (`mcp==2.3.0`, MIT)
speaking to the same Engine API under the same project lock.
Licence note for any future non-Python SDK: the TS/C#/Rust MCP SDKs
are in MIT→Apache-2.0 transition; if one is ever vendored, the release
SBOM must carry per-contribution licence notices. No such SDK is used
today.

## Alternatives considered

- **Rust core rewrite.** Rejected on current evidence: no maintained
  Rust stack covers this workload at parity — *candle* has an
  SD-inpaint **example-grade** implementation (no production
  scheduler/safety story) and **no SAM2, no GroundingDINO**; *burn*
  has **no SD**; *tract* covers txt2img-class inference only
  (no SAM2/GDINO inpainting path). A rewrite today means reimplementing
  detector + segmenter + two fill tiers + the deterministic core, then
  re-proving the preservation invariant — with the ML quality bottleneck
  (GDINO semantics, 39.9% correct) untouched by language choice.
- **Rust-first via PyO3 everywhere / single-binary Rust+Python hybrid
  core.** Rejected: same parity gap, plus two runtimes in the edit path
  doubles the determinism surface. The triggered single-op accelerator
  (§2b) captures the measured-hotspot case without it.
- **Python-only desktop (no Tauri): Gradio/server GUI kept forever.**
  Rejected as the end state (kept as interim per Phase-1 docs): no
  native pen/pressure path, no offline desktop story, 16 MP tiled
  editing unproven in-browser-served form. Gradio remains a possible
  M1-thin-client stepping stone; it does not decide the engine language.
- **Tauri 3.0 alpha / latest-at-any-cost.** Rejected: pin stable 2.x;
  alpha surface churn in the shell layer is risk with no workload
  benefit (the supervisor does no compute).

## Consequences

- One language carries all edit semantics; the preservation invariant
  stays checkable in one codebase (83-test PoC suite + Validation-2
  fixtures remain the regression base).
- Desktop risk is isolated to the shell/spike; worst case costs a
  shell swap, not an engine rewrite. Shell-level detail (spike
  budgets, webview packaging) is elaborated in ADR-0008; on any
  conflict over the shell choice itself, the §4 gate outcome governs.
- Packaging surface grows (PyInstaller sidecar + Tauri bundle +
  optional generative tier) — acceptance cost at M2 (first binary candidate), with SBOM at the licensing gate.
- The PyO3 door stays open but quantified: ≥50–100 ms **and** ≥3× (or
  >30% post-session-cache), byte-parity or it does not merge.

## Evidence

- PoC stack and measured peaks: [final-report.md](../final-report.md)
  §§3, 5 (SD E2 PASS 19.07 s / 1259.6 MB; pin torch+torchvision+
  transformers as one unit).
- Bottleneck is detector semantics, not compute language:
  [segmentation-results.md](../validation-2/segmentation-results.md)
  (oracle IoU 0.936 vs pipeline 0.287).
- Timing baseline for §2b profiling: GDINO load 3.417 s / SAM2 0.292 s
  per-call loads today (F12) — session caching (M0) precedes any
  accelerator decision.
- Rust ecosystem state (candle/burn/tract summary above): synthesis
  research for this ADR set, 2026-12-15; revisit triggers below are
  written so this claim expires loudly rather than silently.

## Revisit when

1. **Both** of the following hold (either alone is insufficient):
   a maintained Rust SD-inpaint implementation reaches parity
   (production scheduler + safety-filter behaviour), **and** a
   maintained Rust SAM2 + GroundingDINO stack exists with CI.
   (Neither exists today: candle SD-inpaint is example-grade with no
   SAM2/GDINO; burn has no SD; tract is txt2img-only.)
3. The §2b PyO3 trigger fires for a specific op (then: accelerator
   only, byte-parity gated).
4. The §4 spike fails (then: Electron shell only), or Tauri 2.x
   reaches end-of-life (then: re-pin or re-spike the shell).
5. Python 3.12 wheel support regresses (ADR-0003 fallback: 3.13;
   3.14 only with a full GPU smoke test).

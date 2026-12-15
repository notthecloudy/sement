# Technology evaluation — candidates, licences, verdicts

Evaluation basis: Phase-1 research + Validation 2 measurements ([validation-2/report.md](../../validation-2/report.md) is the evidence gate). "Demonstrated" below means measured in this repo; framework/runtime candidates not yet prototyped are marked accordingly — the desktop spike gate ([desktop-application.md](desktop-application.md) §7, ADR-0008) is where shell claims become demonstrated. Licence ids are SPDX where applicable; final register in [licensing-and-dependencies.md](licensing-and-dependencies.md).

## 1. Desktop frameworks

| Candidate | Licence posture | Pen/canvas | Packaging weight | Verdict |
|---|---|---|---|---|
| **Tauri 2.x** | MIT-or-Apache-2.0 — project takes the **Apache-2.0 leg** | WebView (WKWebView/WebKitGTK/WebView2) + WebGL2 canvas; pen via Pointer Events — **spike-gated** | Small shell; WebView2 offline installer ~127 MB on Windows (decision in ADR-0008) | **Adopted, conditional on spike** |
| Electron | MIT | Chromium everywhere: best WebGL2/pen consistency | >100 MB claimed Chromium per app; monthly Chromium treadmill | **Rejected as primary; designed fallback** (frontend + sidecar unchanged if spike fails) |
| Qt / PySide | LGPL-3.0-only mostly, **plus GPL-only module traps** | Best native pen of the field | Native binary | **Rejected** — LGPLv3 compliance overhead + GPL module minefield vs Apache-2.0 distribution; in-process crash/GIL coupling with Python engine |
| Flutter | BSD-3-Clause | Custom engine canvas; pen support uneven across desktop targets | Moderate | **Rejected** — canvas/pen story weaker than WebGL2-on-webview for tiled compositing; second UI toolkit to staff |
| egui (Rust immediate-mode) | Apache-2.0 / MIT | Immediate-mode widgets; tiled GPU canvas is DIY | Small | **Rejected** — canvas compositing + accessibility/keyboard story would be hand-built; no webview to reuse the TS frontend under fallback |
| Slint | Custom royalty-free / GPL / commercial | Native-widget canvas | Small | **Rejected** — custom licence pollutes the Apache-2.0 distribution story (ADR-0001) |
| iced (Rust/Elm-style) | MIT | Widget tree; custom canvas needed | Small | **Rejected** — same DIY-canvas cost as egui without the webview fallback path |
| Avalonia | MIT (mostly; some commercial parts) | .NET canvas | Moderate-large runtime | **Rejected** — second runtime in the bundle; canvas story no better than webview path |

Decisive factors, in order: (1) licence compatibility with Apache-2.0 distribution, (2) 16 MP tiled-canvas + pen performance (spike-proven per webview, not benchmark-claimed), (3) bundle size / offline install, (4) ability to keep one frontend across shell fallback. On (4), Tauri-primary/Electron-fallback wins outright: the TypeScript canvas and the JSON-RPC sidecar protocol are shell-independent.

**Pin discipline:** Tauri **2.x pinned stable** — not 3.0 alpha. The shell crate version is locked like any other dependency; major bumps are tested units.

## 2. ML runtimes

| Candidate | State | Verdict |
|---|---|---|
| PyTorch + transformers + diffusers (current PoC stack) | Demonstrated: GDINO/SAM/SD providers run; `torch==2.6.0` + `torchvision==0.21.0` hard pair (transformers Sam2 requirement) | **Retained** behind provider registry; optional downloadable extra in desktop bundle |
| ONNX Runtime | Demonstrated: LaMa CPU path (Apache-2.0 weights, 92.6 MB) | **Retained** for LaMa and any future ONNX providers |
| candle (Rust ML) | SD-inpaint example exists, example-grade; no SAM2/GDINO support found; MIT-or-Apache-2.0 | **Rejected for v1** — would strand the demonstrated GDINO→SAM chain; revisit only if SAM2/GDINO ports land and measure |
| burn (Rust ML) | No SD inpainting path found | **Rejected** |
| tract (Rust ONNX) | txt2img-only scope found; no inpaint chain | **Rejected** |
| ONNX Runtime (Rust bindings) | RC-grade bindings found | **Rejected for v1** — Python side already carries ort; Rust bindings add risk without removing the sidecar |

Engine-language conclusion per ADR-0004 (narrows ADR-0003 §3): Python-first engine; Rust appears only as (a) the desktop supervisor shell and (b) a future PyO3 accelerator behind existing op functions if the quantified trigger fires (single op ≥50–100ms and ≥3× faster in Rust, or profiled ops collectively >30% of end-to-end runtime after the session-cache fix; golden byte-parity required). No Rust engine rewrite is scheduled.

## 3. Image I/O

| Candidate | Verdict |
|---|---|
| **Pillow (current)** | **Retained.** Palette-PNG handling is correct where needed; decode/encode demonstrated across the PoC (incl. synthetic-benchmark repeat hashes). |
| Rust `image` crate | **Rejected as primary I/O.** Lossy-WebP-only output path found is wrong for a lossless, hash-verified editing pipeline (PNG byte-identity of unaffected regions is an invariant — see preservation evidence). |

## 4. Segmentation / fill stack (re-evaluated against Validation 2)

| Component | Evidence | Consequence |
|---|---|---|
| GDINO-tiny → SAM2.1-small behind registry | Limited: oracle IoU 0.936 vs pipeline 0.287; 39.9% correct boxes; pixel 15.6%, `arm_left` 1/14 | Kept as **proposal generator only** (M3 gated on beating 39.9% materially — see roadmap); manual-first is the product |
| SAM `pred_iou` as confidence | Rejected by measurement (median 0.981934 correct == wrong) | Never displayed as correctness |
| LaMa erase/hole fill | Limited: ≈no gain on extend (MAE 8.30→8.46); vacated fill worse (1.50→6.80) | Base-bundle fill for erase/holes; **not** trusted for vacated reconstruction |
| SD1.5 inpaint | Limited: Phase-1 E2 PASS (19.07 s, 1260 MB inference peak); safety checker blocks benign C2 100%→black frame, flag-based blocking now demonstrated | Optional extra; default-on safety policy with `E_SAFETY_BLOCKED`, never returns black frame |
| Classical Telea | Demonstrated mechanics; `degraded=True` always | Base bundle; degraded honesty preserved |

## 5. Packaging runtimes

- **PyInstaller sidecar** for the Python engine (desktop). Torch is *not* in the base sidecar — heavy ML stacks are downloadable extras (§6 desktop), keeping the base install small and licence-clean.
- **uv** remains the dev/runtime manager in-repo (ADR-0003); end-user installs do not require uv.

## 6. What would change these verdicts (revisit triggers)

- Spike gate fails on a target webview ⇒ Electron fallback (ADR-0008), not a re-evaluation of the whole field.
- A permissive licence-clean detector materially beats 39.9% localisation (per-stratum gates in roadmap M3) ⇒ provider swap behind registry, no shell impact.
- candle/burn/tract land SAM2 + GDINO + SD-inpaint at parity with measured latency/VRAM ⇒ re-open runtime question; the sidecar boundary makes this a provider change, not an architecture change.

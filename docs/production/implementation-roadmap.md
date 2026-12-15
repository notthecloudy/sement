# Implementation roadmap (M1–M6, gated by E1/E2/E3)

Order: masks → pixels → structure (`research-gaps.md`). A milestone ships only when its exit criteria (evidence) exist, not on schedule. E1/E2 spikes are measured (see [evaluation/results.md](../evaluation/results.md), [final-report.md](../final-report.md)); the GT-mask IoU M-gate and E3 warp sign-off remain outstanding.

| Milestone | Scope | Gate | Exit criteria |
|---|---|---|---|
| **M1 — deterministic core** | schema/store/composite/colour/warp/Telea/manual masks + CLI (landed) | — | tests green; demos a/b/c pass on synthetic fixtures; outside-diff hard gate proven (`test_preservation_export`) |
| **M2 — formal warp sign-off** | E3 spike on 3 perfect-mask images | E3 | seams/holes eyeball verdict recorded; warp scope confirmed or re-scoped to within-silhouette |
| **M3 — ML segmentation** | GDINO-tiny→SAM2.1-small provider behind registry, sequential load | **E1** | per-style IoU + VRAM/latency measured on 16–24 samples; anime median major-region IoU ≥0.50 or pivot documented; confidence calibration bins published |
| **M4 — learned fill** | LaMa ONNX provider; SD1.5 diffusion provider (user-downloaded, hash-pinned) if E2 passes | **E2** | fill quality/time/VRAM per style recorded; pixel-art diffusion refusal enforced; degraded honesty preserved |
| **M5 — MCP server** | thin adapter: capabilities/inspect/import/analyse/previews/commit/undo/redo/export, workspace confinement | M3/M4 APIs stable | tool contract tests vs Engine; SDK version pinned; CLI parity |
| **M6 — GUI + production hardening** | Gradio thin client (mask preview/correction) → Tauri shell if justified; blob GC; pending concurrency fix | M3–M5 + benchmarks | benchmark hard gates pass on real licence-clean samples; [COUNSEL] items resolved before binary release |

Rust/PyO3, branching history, amodal masks: only on measured triggers (see rewrite-recommendations), never scheduled speculatively.

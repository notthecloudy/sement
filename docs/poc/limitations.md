# Limitations (current, code-verified)

- **ML providers landed but quality-bounded.** `grounding-sam`, `lama-onnx`, `sd-inpaint` are real registry providers (env-resolved weights, never downloaded by runtime; legacy `sd2-inpaint` stub removed in `be2f992`). Zero-shot part failures are measured (clothing→hair box on flat synthetics, arm→whole-figure, pixel/3D small-part collapse — failure-analysis F1–F4); no ground-truth IoU exists yet.
- **No GUI.** CLI + MCP clients only (+ preview PNGs). Gradio/Tauri are the recorded production direction (engine consumers, not built). MCP server **is** implemented (15 tools, stdio, `mcp==2.3.0`).
- **Warp has no re-layering.** Warped limb does not re-occlude/reveal neighbouring regions correctly; holes are Telea-filled + flagged, neighbouring masks go stale. Scale limited to [0.7,1.6]; only `hole_fill=classical` path exists.
- **Pixel-art untested on real assets.** Nearest-neighbour warp path exists (`kind=pixel_art`), but only synthetic fixtures exercised; SAM/ML pixel-art behaviour measured on one synthetic (small parts collapse, F3). **`sd-inpaint` refuses pixel-art** sources (engine + provider) — generative fill would destroy the grid; use classical/LaMa paths.
- **Single-character `analyse`.** All analysed regions attach to the first character (warned in output); multi-character images are not split (F9).
- **Confidence uncalibrated.** Single 0.45 gate; detection score aliases as label confidence; SAM `predicted_iou` (0.88–1.00 even on wrong boxes) is box-fit, not correctness — nothing gates on it (F5, F10). Manual regions carry all-null confidence; wrong-region-but-high-score regions pass the gate.
- **SD safety checker disabled.** `sd-inpaint` sets diffusers `safety_checker=None` after an NSFW false positive blacked out a crop (inside diff 215.6 with checker on). Deliberate deviation; generated content is unfiltered by the provider (F7).
- **Per-call model reload latency.** Providers load per call (~1–2 s LaMa session overhead; SD load 2320 ms; grounding-sam CLI analyse 12 s incl. loads). No session cache yet; SD load+inference peak 2156 MB vs 1260 MB inference-only (F12).
- **No blob GC.** Discarded previews cleaned best-effort; truncated redo-tail and superseded op blobs accumulate in CAS forever.
- **No branching undo.** Linear history; commit-after-undo destroys redo tail.
- **Export = PNG only.** No zip/project archive export in code.
- **`pending.json` fragility.** Corrupt file silently treated as empty; no per-result integrity check beyond head_op.
- **Single-op plans only.** No chained multi-op plans, no plugin loading, visible masks only (no amodal).

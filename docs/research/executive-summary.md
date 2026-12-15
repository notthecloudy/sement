# Research executive summary

Synthesis of the five pre-existing research docs (segmentation, character understanding, image editing/reconstruction, licensing, gaps) + bibliography. Decisions: ADR-0001..0003.

## Adopted stack

| Layer | Choice | Licence | Status |
|---|---|---|---|
| Project code | Apache-2.0, Python 3.12 via uv | Apache-2.0 | landed: numpy, Pillow, opencv-headless, pydantic |
| Segmentation | Grounding DINO tiny (transformers) → SAM 2.1 hiera-small fp16, box-prompted | Apache-2.0 / Apache-2.0 | landed (`grounding-sam`, env-resolved); E1 measured — GT IoU study still owed |
| Segmentation baseline | Manual mask import (PNG + labels JSON) | n/a | landed, always available |
| Colour | Engine-internal Lab delta-shift (`core-color`) | Apache-2.0 (own code) | landed |
| Warp | Engine-internal axial `cv2.remap` (`core-warp`), classical hole fill | Apache-2.0 | landed |
| Learned erase | LaMa via OpenCV ONNX distribution | Apache-2.0 | landed (`lama-onnx`, env-resolved) |
| Diffusion fill | SD 1.5 inpainting, 512² crops, fp16, user-downloaded | OpenRAIL-M weights | landed (`sd-inpaint`, E2 PASS; legacy `sd2-inpaint` stub removed `be2f992`) |
| Classical fill | OpenCV Telea (`classical-telea`) | Apache-2.0 | landed, always `degraded=True` |
| GUI (planned) | Gradio thin client now, Tauri later | Apache-2.0 / MIT-or-Apache | not landed |
| MCP | Python MCP SDK server over engine API | MIT (SDK) | landed (`sement-mcp`, 15 tools, stdio, `mcp==2.3.0`); see mcp-design |

Core architecture decisions: flat regions + `PART_OF`/`OCCLUDES` relations (no tree, no fixed anatomy); visible masks only (no amodal); per-field confidence (no composite score); least-destructive op ladder; engine compositing guarantees preservation (providers can't).

## Rejected candidates (licence reasons unless stated)

| Rejected | Reason |
|---|---|
| FLUX.1 [dev] family (Fill/Kontext/…) | Non-commercial licence v1.1.1 + ~23.8 GB bf16 — blocks open-source redistribution claim |
| SDXL-inpainting | Licence text unverified/gated (HTTP 401) + oversized for 6 GB |
| PowerPaint weights | No licence (v1) / card can't relicense SD base (v2-1) — provenance unresolved |
| Qwen-Image-Edit, Step1X-Edit | Licence-clean but size: ~40 GB / 18 GB peak VRAM — infeasible on RTX 3050 6 GB |
| FastSAM | AGPL-3.0 LICENSE file vs README Apache claim conflict; Drive-only weights |
| EdgeSAM, SegFormer, InsightFace weights | Non-commercial |
| RobustVideoMatting | GPL-3.0 code + weights |
| GDINO 1.5/1.6 | Hosted API only, no local weights — fails offline-first |
| SCHP / AnimeIns as adopted parsers | SCHP weights licence unstated, photo-only; AnimeIns no LICENSE file, research-only note vs MIT card conflict. Comparison experiments only |
| Community checkpoints w/o in-repo licence, anime finetunes | Provenance swamp — none bundled |
| Rust-first core | No mature Rust stack for these models; deferred to triggers (ADR-0003) |
| Python 3.14 (system) | torchvision excludes 3.14.1; diffusers/transformers matrix lags (ADR-0003) |

## Top unknowns (all gated, none papered over)

1. **Zero-shot segmentation quality per style** (anime/pixel-art/creatures) — E1 kill/pivot if median major-region IoU < 0.50 on anime. Product-premise risk.
2. **Generative fill on 6 GB** — SD1.5 inpaint OOM/time/coherence on RTX 3050 — E2 kill → classical/LaMa only.
3. **Warp seams/disocclusion** even with perfect masks — E3 kill → re-scope to within-silhouette stretch.
4. Real VRAM/latency for GDINO-tiny + SAM2.1-small sequential; SAM 1024² resize harm on pixel art; face/pose failure rates on anime; confidence calibration (0.45 gate uncalibrated in code).
5. [COUNSEL] items in licensing doc must resolve before any binary release.

Full evidence: [segmentation-and-parsing.md](segmentation-and-parsing.md), [licensing-and-provenance.md](licensing-and-provenance.md), [research-gaps.md](research-gaps.md).

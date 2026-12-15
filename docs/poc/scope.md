# PoC scope

## Demos (defined here; runnable today on manual masks)

| Demo | Flow | Proves |
|---|---|---|
| **a — recolour** | init → import shirt mask → `recolour --target` preview → commit → export; outside pixels byte-identical, lum preserved | Lab delta-shift, preservation gate, plan/preview/commit |
| **b — warp** | init limb image → import arm mask → `warp --anchor/--tip/--target-tip` → preview shows uncertainty holes → commit → undo/redo | axial stretch, hole honesty, history pointer |
| **c — fill/erase honesty** | init → import mask → `fill` → result flagged `degraded=True` (classical Telea), outside unaffected | honest degraded reporting; no fake semantic generation |

All three run via CLI + synthetic images today (`tests/conftest.py` fixtures mirror a/b). ML-driven variants (auto masks for a/b, diffusion fill for c) are the pending-E1/E2 upgrades, same lifecycle.

## Gates

| Gate | Question | Kill/pivot | Status |
|---|---|---|---|
| **E1 segmentation** | GDINO-tiny→SAM2.1-small IoU/VRAM/latency per style (photo/anime/render/pixel_art), 12–30 imgs/style | median major-region IoU <0.50 on anime → pivot provider or scope to manual-first | **not run — pending** |
| **E2 generative fill** | SD1.5 inpaint 512² on RTX 3050: OOM? >60s? coherent? | any yes → classical/LaMa only, diffusion stays `missing_weights`/degraded | **not run — pending** |
| **E3 warp** | Axial stretch seams/holes acceptable with perfect masks (3 images)? | unacceptable → re-scope to within-silhouette stretch or drop structural demo | **partially de-risked**: warp landed with hole flagging + tests; formal E3 run/sign-off not recorded |

Order matters: masks (E1) → pixels (E2) → structure (E3). No ML provider work beyond registry placeholders until its gate passes. Details: `docs/research/research-gaps.md`.

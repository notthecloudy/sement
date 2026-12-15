# PoC scope

## Demos (outcomes at `be2f992`; see [results.md](results.md))

| Demo | Flow | Proves | Outcome |
|---|---|---|---|
| **a — recolour** | init → import shirt mask (or `analyse`) → `recolour --target` preview → commit → export; outside pixels byte-identical, lum preserved | Lab delta-shift, preservation gate, plan/preview/commit | **done**: manual + grounding-sam masks, CLI + MCP; photo parts correct, flat/pixel/render part-boxes unreliable |
| **b — warp** | init limb image → import arm mask → `warp --anchor/--tip/--target-tip` → preview shows uncertainty holes → commit → undo/redo | axial stretch, hole honesty, history pointer | **partial**: done on synthetic/manual masks with hole flagging; real-image perfect-mask spike NOT run |
| **c — fill/erase honesty** | init → import mask → `fill` (classical / LaMa / SD tiers) → degraded honesty per tier, outside unaffected | honest degraded reporting; no fake semantic generation | **done in 3 tiers**: Telea `degraded=true`; LaMa `degraded=false` verified; SD generative with E2 artifacts + checker-disabled deviation |

All three run via CLI (+ MCP tools) today. ML variants ride the same lifecycle; see [../evaluation/results.md](../evaluation/results.md) and [../evaluation/failure-analysis.md](../evaluation/failure-analysis.md).

## Gates

| Gate | Question | Kill/pivot | Status |
|---|---|---|---|
| **E1 segmentation** | GDINO-tiny→SAM2.1-small IoU/VRAM/latency per style (photo/anime/render/pixel_art), 12–30 imgs/style | median major-region IoU <0.50 on anime → pivot provider or scope to manual-first | **done (spike), kill criterion NOT evaluable**: 6 images/30 prompts, no GT masks — eyeball proxy on flat synthetics 4/8 wrong-region = real risk signal; GT IoU study still owed (M-gate). VRAM GDINO 1055MB / SAM 293MB |
| **E2 generative fill** | SD1.5 inpaint 512² on RTX 3050: OOM? >60s? coherent? | any yes → classical/LaMa only, diffusion stays `missing_weights`/degraded | **PASS**: 19.07s inference (<60s), 1259.6MB inference peak, coherent-with-artifacts output. `sd-inpaint` landed (OpenRAIL-M, user-download-only; safety checker disabled — F7) |
| **E3 warp** | Axial stretch seams/holes acceptable with perfect masks (3 images)? | unacceptable → re-scope to within-silhouette stretch or drop structural demo | **partial**: synthetic warp cases pass (benchmark harness, hole flagging landed); perfect-mask real-image spike NOT run — honest open item |

Order was: masks (E1) → pixels (E2) → structure (E3). Details: `docs/research/research-gaps.md`, `docs/evaluation/results.md`.

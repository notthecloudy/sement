# Hardware and performance

## Measured environment (2026-12-15, `docs/project/environment-audit.md`)

| Component | Measured |
|---|---|
| CPU | Intel Core i7-6700 @ 3.40 GHz, 8 threads |
| RAM | 31 GiB total (~23 GiB available at audit) |
| GPU | NVIDIA GeForce RTX 3050, 6144 MiB VRAM, driver 620.85.02 |
| Storage | 105 GiB free on home volume |
| OS | Arch Linux, kernel 7.3.7-2-cachyos |
| System Python | 3.14.10 — not used; uv 0.13.15, pinned 3.12 venv |

Implication: 6 GiB VRAM is a hard constraint. Models that cannot fit sequentially at useful resolution are excluded on size alone (FLUX-dev, Qwen, Step1X — see executive-summary).

## Sequential load rule

One GPU model resident at a time, ever: detector unloads before segmenter loads; segmenter unloads before inpainter loads. No co-residency on 6 GiB. Registry `vram_estimate_mb` now carries measured values: grounding-sam 1100, sd-inpaint 1300; CPU providers 0 (no GPU residency). Providers load per call — no session cache (SD load 2320 ms; LaMa ~1–2 s session overhead/call; CLI analyse 12 s incl. loads).

## Measured results (2026-12-15; full tables in `docs/evaluation/results.md`)

| Experiment | Measured | Kill threshold / verdict |
|---|---|---|
| E1 segmentation | GDINO-tiny peak **1055 MB**, ~0.33 s/prompt; SAM2.1-small peak **293 MB**, ~0.09–0.15 s/prompt (sequential, RTX 3050). Photos: major parts correct both images. No GT masks → median-IoU kill criterion **not evaluable**; flat-synthetic eyeball proxy 4/8 wrong-region | median major-region IoU < 0.50 on anime → pivot (unevaluable; GT study owed) |
| E2 generative fill | SD1.5-inpaint fp16 sequential offload: **19.07 s** inference, **1259.6 MB** inference peak (load peak 609 MB); coherent-with-artifacts. `load_s 242.6` includes download — do not quote as load time | **PASS** vs 60 s kill line |
| SD in-product smoke | load 2320 ms, inference 18374 ms, peak **2156 MB** over load+inference (`.to("cuda")` before offload; E2 inference-only was 1260 MB) | within 6 GiB, but load-peak inflation is a known cost (F12) |
| LaMa (CPU) | inference 3614 ms on 256×256; 6.3 s incl. session load + hash; outside max diff 0 | — |
| E3 warp | synthetic warp cases pass with hole flagging; perfect-mask real-image spike **not run** | still open |
| Benchmark harness | 12 synthetic cases 12/12, outside-diff zero, wall 0.006–0.095 s (CPU) | mechanics only, not semantic quality |

Deterministic ops (colour/warp/Telea) run on CPU with no GPU; timings above are the benchmark harness's synthetic wall times — do not extrapolate to 1280px photos.

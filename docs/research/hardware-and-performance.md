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

One GPU model resident at a time, ever: detector unloads before segmenter loads; segmenter unloads before inpainter loads. No co-residency on 6 GiB. Each provider declares `vram_estimate_mb` in the registry — currently 0 for landed deterministic providers and both `missing_weights` placeholders (no estimate claimed until measured in E1/E2; placeholders use 0, which means "not measured", not "free").

## Pending measurements (labelled, not estimates presented as facts)

| Experiment | pending-E1/E2 measurement | Kill threshold |
|---|---|---|
| E1 segmentation | GDINO-tiny + SAM2.1-small @1024² fp16 sequential: VRAM, latency/image, per-style IoU; pixel-art behaviour under 1024² resize | median major-region IoU < 0.50 on anime → pivot |
| E2 generative fill | SD1.5 inpaint 512² crops: VRAM, s/image, coherence | OOM w/o heavy offload, >60 s/image, incoherent → classical/LaMa only |
| E3 warp | seams/holes on 3 images, perfect masks | unacceptable seams → re-scope warp demo |

No benchmark runs exist yet: `docs/evaluation/results.md` deliberately not created. Landed deterministic ops (colour/warp/Telea) have unit tests (`tests/`) but no published timings — do not quote performance for them beyond "runs on CPU, no GPU needed".

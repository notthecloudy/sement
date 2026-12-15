# Research gaps and kill experiments

Access date: 2026-12-15. A gap is recorded, never papered over with a claim.

## Ranked risks

1. **Segmentation on anime/parts may fail.** GroundingDINO+SAM2 per-part prompting is unproven on anime, pixel art, creatures. Product-premise risk.
2. **Install/VRAM on Arch + 6GB.** Pinned torch CUDA + SD-inpaint may OOM or exceed time budgets.
3. **Credential/licence provenance** for any anime finetune, AnimeIns, or gated weight.
4. **Warp seams/disocclusion** may look broken even with perfect masks.
5. **CPU latency** (i7-6700) for detection — annoying, not fatal; manual-box fallback exists.

## Kill experiments (order matters: masks → pixels → structure)

### E1 — Segmentation spike (gates all ML provider work)
12–30 images per style (photo/anime/3D-render/pixel-art; legally clean, provenance-recorded,
kept outside the repo distribution). Default prompts, manual reference masks, IoU eyeball +
score log. **Kill/pivot:** median major-region IoU < 0.50 on anime → change provider approach
or scope PoC to manual-mask-first editing. Also measures real RTX 3050 VRAM/latency for
GDINO-tiny + SAM2.1-small @1024² fp16 sequential, and pixel-art behaviour under 1024² resize.

### E2 — Generative fill spike (parallel, interface-independent)
SD 1.5 inpainting, 512² crops, 3 prompts (hairstyle-class), RTX 3050. **Kill:** OOM without
heavy offload, >60s/image, or incoherent output → PoC ships classical/LaMa fill only;
generative provider stays behind the registry interface marked unavailable/degraded.
Licence posture: OpenRAIL-M weights user-downloaded only (ADR-0001).

### E3 — Warp spike (after mask format, manual masks only)
Axial limb stretch on 3 images with perfect masks. **Kill:** seams/holes unacceptable even
with perfect masks → re-scope structural demo to within-silhouette stretch or drop it.

## Open research questions (no adequate primary-source answer found)

- Anime part parsing (hair/clothes/face split) with permissive licence: **none exists** — synthesised from pose boxes + SAM prompts instead.
- Animal/creature part parsing: no PoC-ready permissive weights found (SAP/PASCAL-Part are benchmarks).
- Anime-trained face/pose landmarks with permissive licence: none found; MediaPipe/DWPose failure rate on anime unmeasured.
- SAM2.1 pixel-art behaviour at 1024² resize: unmeasured.
- Identity/style automated metrics valid across photo/anime/creature: none adopted; structural + human measures used.
- Open-ended natural-language → edit-plan interpretation offline: deferred; PoC uses typed operations (MCP/CLI structured args).
- Amodal completion / quantified occlusion fraction: deferred; visible-mask + depth-rank only.

## Outcomes (2026-12-15, measured — see evaluation/results.md)

- **E1 — run, kill criterion NOT evaluable.** 6 images / 30 prompts, no GT masks: photos correct on hair/face/clothing/person both; flat synthetics clothing→hair-box 0/2 and arm→whole-figure 0/2 (eyeball proxy 4/8 wrong-region); pixel-art and Blender-render small parts collapse to whole-head/whole-character masks. GDINO peaks 1055 MB (~0.33 s/prompt), SAM2.1-small 293 MB (~0.09–0.15 s/prompt). Critical fix: trailing-period prompts (`"person."` 0.925 vs `"person"` 0.044); provider appends `.`. SAM predicted_iou 0.88–1.00 everywhere — box-fit, not correctness.
- **E2 — PASS.** SD1.5-inpaint fp16 + sequential offload: 19.07 s inference (<60 s kill line), 1259.6 MB inference peak; output coherent with artifacts (hallucinated headband, ragged hairline, garbled text). `load_s 242.6` includes download — not a load time. In-product SD smoke: load 2320 ms, inference 18374 ms, peak 2156 MB over load+inference; safety checker disabled after NSFW false positive (deliberate deviation).
- **E3 — partial.** Synthetic warp cases pass with hole flagging (benchmark harness); perfect-mask real-image spike NOT run.

## Remaining gaps (post-PoC)

- **GT anime IoU study (M-gate):** reference masks + median major-region IoU per style; the only way to evaluate the E1 kill criterion honestly. Include **oracle-box control** (correct box → SAM) to split detector vs segmenter blame for F2-style collapses.
- **Prompt/phrase sweep:** label variants ("upper clothing" vs "shirt" vs "top"…), trailing-period confirmation per detector version, threshold sweep vs 0.25 default.
- **Confidence calibration:** detection/label/mask tiers vs measured correctness; replace single 0.45 gate.
- **Cold-load timing isolated:** warm-cache reload per provider (E2 number is download-conflated); CPU (i7-6700) latency table for GDINO/SAM CPU fallback.
- **Anime real-image evidence:** all anime-like evidence so far is synthetic/flat; no real anime image has been segmented in measured runs.
- **Multi-character analysis, SD filtering decision, session caching** — see failure-analysis F7/F9/F12 and technical-debt.

## Deliberately not built in PoC

GUI canvas editor (CLI + preview PNGs first; Gradio thin client only after engine proves out),
LLM/NLP planner, multi-op plan chains, plugin loading, DB/queue/auth, cloud anything,
training/fine-tuning, video, branching history DAG, blob GC, pose-standard enforcement.

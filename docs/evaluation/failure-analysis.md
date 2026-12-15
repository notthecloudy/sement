# Failure analysis (from measured runs, 2026-12-15)

Catalogue of observed failures. Root-cause classes: `model` (model behaviour),
`architecture` (pipeline/design choice), `impl` (our code), `data` (inputs/
fixtures), `ops` (environment/operations). Evidence: [results.md](results.md)
(E1/E2/benchmark/provider smokes). No failure below is hidden by a passing
neighbouring case.

---

## F1 — GDINO returns hair box for "upper clothing" on flat synthetics

- **Conditions:** Pillow flat figures (`synth_flat1/2`, 512×768), prompt `upper clothing.`
- **Expected:** torso/clothing region.
- **Actual:** box identical to the hair box (synth_flat1 area 25195px vs hair 25188px; synth_flat2 7097px = hair area). 0/2 correct.
- **Root cause:** model — zero-shot phrase grounding does not distinguish flat colour-block garments from hair on synthetic figures.
- **Mitigation:** manual mask import/correction always available; photos score correctly (0.5642 woman, 0.8335 man). Prompt/phrase sweep still owed.
- **Blocks production?** **Yes** for unattended ML masking on flat/anime-like art. Manual-mask path unaffected.

## F2 — "arm" collapses to whole-figure / whole-person mask

- **Conditions:** all E1 image kinds; prompt `arm.`
- **Expected:** arm/limb region only.
- **Actual:** photos → whole-person (woman 1891865px ≈ person 1891887px) or arms+torso (man 880431px); flat synthetics → whole figure (107072px ≈ character 107102px); scores low (0.32–0.45).
- **Root cause:** model — detector box spans the figure; SAM faithfully segments the box content. SAM is not the failing stage.
- **Mitigation:** none landed for arm prompting; warp demos use manual masks. Oracle-box control (feed correct box, check SAM) still owed to isolate stage blame.
- **Blocks production?** **Yes** for auto-mask limb warp. Manual masks unaffected.

## F3 — Small-part collapse on pixel-art synthetic

- **Conditions:** `pixel_art1.png` (32×48 grid upscaled NEAREST to 512×768), prompts hair/face/upper clothing/arm.
- **Expected:** distinct part masks.
- **Actual:** hair → whole head (NO); face → same head mask (PARTIAL at best); clothing NO; arm → torso (NO). Only `character` correct.
- **Root cause:** model+data — zero-shot GDINO/SAM2 (1024² resize internally) has no pixel-art part concept at this evidence level (n=1 image).
- **Mitigation:** pixel-art path is manual-mask + nearest-neighbour ops; SD generative fill refused for pixel_art. No ML pixel-art claim is made.
- **Blocks production?** **Yes** for ML-assisted pixel-art editing. Manual path unaffected.

## F4 — Small-part collapse on 3D primitives render

- **Conditions:** `render3d1.png` (Blender EEVEE primitives), prompts hair/face/arm.
- **Expected:** distinct part masks.
- **Actual:** hair/face/arm all → whole-character masks (areas 78602/78619/78593px). `upper clothing` and `character` correct.
- **Root cause:** model — primitive-render figure has no hair/face features for the detector to ground; boxes collapse to the character.
- **Mitigation:** same as F3 (manual masks). n=1 render; do not generalise to all 3D renders.
- **Blocks production?** Yes for auto-masking renders of this kind; evidence is too thin to scope the general case either way.

## F5 — SAM `predicted_iou` is 0.88–1.00 even on wrong boxes

- **Conditions:** every E1 case, including F1–F4 wrong-region masks.
- **Expected (naive reading):** low predicted IoU flags bad masks.
- **Actual:** predicted_iou 0.8804–0.9961 across all 30 prompt cases. It scores how well SAM fits the given box, not whether the box named the right part.
- **Root cause:** architecture — treating a box-conditional quality score as unconditional correctness.
- **Mitigation:** documented as non-gate in results.md; quality evidence is eyeball/GT-IoU only. No code path gates on predicted_iou.
- **Blocks production?** Not by itself (no gate depends on it); blocks any future auto-acceptance rule built on it.

## F6 — SD generative artifacts: headband, garbled text, ragged hairline

- **Conditions:** E2 spike, SD1.5-inpaint fp16 sequential offload, hairstyle prompt on synthetic 512² case.
- **Expected:** coherent hair replacement inside mask.
- **Actual:** short black hair coherent overall, plus hallucinated white headband-like band, ragged hairline, garbled "SYNTHETIC TEST" text rendered into the fill.
- **Root cause:** model — diffusion inpainting hallucinates accessories/text; single-case evidence, no rate measurable.
- **Mitigation:** engine compositing confines damage to the affected mask (outside diff 0 in product); preview-before-commit lifecycle lets user reject. No artifact detector exists.
- **Blocks production?** **Yes** for unattended generative fill. Acceptable behind preview/commit with user eyeball.

## F7 — SD safety checker false positive blacks out the frame; checker disabled

- **Conditions:** first in-product SD smoke, checker enabled, tight crop [82,47,431,424].
- **Expected:** normal generation.
- **Actual:** black frame (`nsfw_content_detected` false positive on the crop); inside diff 215.6. Provider now sets `safety_checker = None`; rerun inside diff 97.7.
- **Root cause:** model — diffusers safety checker misclassifies tight photographic crops; compounded by impl choice to disable rather than crop-pad/retry.
- **Mitigation:** deliberate deviation, documented in results.md. Consequence: provider output is no longer NSFW-filtered at all.
- **Blocks production?** **Yes** until a filtering/offline-moderation decision is made explicitly (product/legal call, not an engineering default).

## F8 — `/tmp` tmpfs quota breaks model downloads (ops)

- **Conditions:** E2-era model downloads into a venv under `/tmp` (~12G tmpfs, usrquota).
- **Expected:** downloads complete.
- **Actual:** quota hit twice mid-download. Fix: venv libs relocated to `~/.cache` with symlinks back.
- **Root cause:** ops — ephemeral/quota-limited `/tmp` used for multi-GB torch+weights trees.
- **Mitigation:** relocated venv; weights are user-managed outside tmpfs via env vars. Rule for future lanes: never place venvs/weights under `/tmp`.
- **Blocks production?** No (dev-environment incident), but it invalidates any timing measured across a failed/restarted download (see F12).

## F9 — `analyse` assumes a single character

- **Conditions:** `Engine.analyse` on any project (CLI or MCP).
- **Expected:** regions distributed over detected characters.
- **Actual:** all regions attach to the first character (`characters[0]`); engine emits warning "single-figure assumption: all regions attached to the first character". Multi-character images get one merged identity.
- **Root cause:** architecture — v1 analysis scope cut, recorded in `analyses[]` record.
- **Mitigation:** warning surfaced in CLI/MCP output; manual import can set `character_id` per mask. Character splitting is unimplemented.
- **Blocks production?** **Yes** for multi-character images via analyse. Single-character flow unaffected.

## F10 — Confidence is uncalibrated; detection score aliases as label confidence

- **Conditions:** grounding-sam regions; recolour/fill/warp confidence gate (0.45).
- **Expected:** calibrated per-field confidence (detection vs label vs mask tiers).
- **Actual:** one zero-shot score populates detection and label concepts alike; `mask_iou_pred` is SAM's box-fit score (F5), not mask correctness. Manual regions carry all-null confidence. Scores like clothing→hair (0.5871, flat) pass the 0.45 gate while being wrong-region.
- **Root cause:** model+architecture — no calibration study exists; gate is a placeholder threshold on an uncalibrated score.
- **Mitigation:** `--confirm-low-confidence` override exists; wrong-region-but-high-score cases are **not** caught by any gate. Calibration owed with the GT IoU study.
- **Blocks production?** **Yes** for any flow that auto-accepts `analyse` output without eyeball/preview.

## F11 — Warp holes are filled+flagged, but there is no re-layering

- **Conditions:** axial warp (`core-warp`) on synthetic/manual masks; disocclusion at silhouette edges.
- **Expected:** stretched limb re-occludes background/neighbours plausibly.
- **Actual:** hole pixels (sampled source outside source mask) are Telea-filled from pre-warp image and flagged `degraded` with hole count + uncertainty blob. Neighbouring regions go stale; nothing re-orders overlap correctly. Scale limited to [0.7, 1.6].
- **Root cause:** architecture — v1 warp is a 2D resample + classical hole fill by design; occlusion reasoning (depth_rank/occluded_by) is advisory only.
- **Mitigation:** honesty (holes flagged, never presented as recovered anatomy); perfect-mask real-image E3 spike **not run**, so seam acceptability on real images is unknown.
- **Blocks production?** **Yes** for structural edits on real images until E3-equivalent evidence exists. Synthetic mechanics verified (benchmark warp cases pass).

## F12 — Per-call model reload latency and SD load-peak inflation

- **Conditions:** every provider call (fresh process or fresh provider object): SD load 2320 ms before 18374 ms inference; LaMa session load+hash inside 6.3 s total (~1–2 s overhead/call); grounding-sam CLI analyse 12 s incl. both model loads.
- **Expected:** session reuse across calls in one process.
- **Actual:** providers load per call and release; SD additionally `.to("cuda")`s before sequential offload, inflating load+inference peak VRAM to 2156 MB vs E2's 1260 MB inference-only.
- **Root cause:** impl — stateless provider lifecycle (safe on 6 GiB, simple), no session cache under the one-model-resident rule.
- **Mitigation:** sequential-unload rule keeps VRAM inside budget; latency is the price. Fix path: session caching behind a VRAM mutex (one resident model, cached per provider).
- **Blocks production?** Not correctness-blocking; **yes** for interactive latency expectations. Also note E2's 242.6 s "load" includes download and must never be quoted (F8).

## F13 — GDINO scores collapse without trailing period (found in E1, fixed)

- **Conditions:** E1 prompt sweep, GDINO-tiny via transformers.
- **Expected:** label text `"person"` grounds the person.
- **Actual:** `"person"` 0.044 vs `"person."` 0.925. Near-zero scores without the period.
- **Root cause:** impl/model interface — GDINO phrase grounding expects sentence-style prompts; raw label strings under-trigger.
- **Mitigation (landed):** `grounding-sam` provider appends `.` to every label before sending. In-product smoke reproduced E1 photo scores exactly.
- **Blocks production?** No — fixed and verified. Kept in catalogue because any future detector swap must re-validate prompt formatting.

---

## Summary

| Class | Entries |
|---|---|
| model | F1, F2, F3, F4, F6, F7 (partly), F10 (partly) |
| architecture | F5, F9, F10 (partly), F11 |
| impl | F12, F13 (fixed) |
| data | F3 (partly; n=1 evidence) |
| ops | F8 |

Production-blocking for unattended ML flows: F1–F4 (auto-masking quality),
F6/F7 (generative fill), F9 (multi-character analyse), F10 (auto-accept),
F11 (real-image warp). The deterministic core (manual masks, compositing
invariant, preview/commit) is not implicated by any entry above.

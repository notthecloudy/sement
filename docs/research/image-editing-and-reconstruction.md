# Image editing and reconstruction

Synthesis of research lanes (2026-12-15). Core principle: **least destructive method that
satisfies the request**, and engine-side compositing so original pixels survive byte-identical
outside a declared affected region.

## Preservation invariant (hard gate)

Provider/op output never writes the full image. The engine composites only inside
`affected = dilate(target_mask, feather_px)` (default feather 2px; pixel-art 0).
Outside affected pixels are copied from the input image. The benchmark asserts
`outside_diff_pixels == 0` and `outside_max_absdiff == 0` for every op; any larger
permitted region (blending band, inpaint crop) must be declared in the op record,
never hidden behind "visually similar". A generative model alone can never guarantee
this — only compositing can: `final = where(paste_mask, generated_crop, original)`.

## Method ladder (cheapest/safest first)

1. **Deterministic pixel ops** — e.g. garment recolour by Lab delta-shift (keep L,
   shift a/b by `strength × (target − region_mean)`). Preserves luminance/texture,
   zero model risk, always available offline. Validated: inside mean |ΔL| ≤ 1.0.
2. **Geometric warp** — axial stretch via `cv2.remap` for limb-lengthen class edits.
   Pixels sampled outside the source part mask are *holes*: filled classically from the
   pre-warp image and returned as an uncertainty mask. No invented anatomy. Scale
   bounds 0.7–1.6 in PoC. Neighbouring regions outside the limb mask untouched;
   overlap with other parts warns, no re-layering (documented limitation).
3. **Classical inpainting** — OpenCV Telea: honest erase-only fill for small/background
   holes. Never labelled as semantic generation.
4. **LaMa (OpenCV ONNX, Apache-2.0, 0.09GB)** — primary learned *erase* engine:
   full-resolution CNN, no VAE bottleneck, strong texture completion, blurry on large
   semantic holes. Best pixel-art behaviour of the learned options.
5. **Masked diffusion inpainting (SD 1.5 inpainting, OpenRAIL-M, user-downloaded)** —
   prompted fill at 512² crop, fp16, sequential load (detectors unloaded first).
   Photo-biased base: anime quality is a measured unknown, gated by experiment E2.
   FLUX [dev] Fill/Kontext rejected (non-commercial licence + 23.8GB bf16 file);
   SDXL-inpaint deferred (licence unverified/gated, marginal on 6GB);
   Qwen-Image-Edit/Step1X rejected on size (20B/~40GB; 18GB peak respectively).

## Occlusion and hidden regions

Moving/removing a part reveals content the source image does not contain. Rules:
- Visible masks only in PoC; no amodal masks, no fabricated "visible fraction".
- `depth_rank` (higher = nearer) + `occluded_by` edges drive preview warnings only.
- Disoccluded pixels are reconstructed (classical/LaMa) or left as flagged uncertainty
  holes — never presented as recovered ground truth.
- Post-warp/inpaint, regions intersecting the affected area are marked `stale` until
  re-analysis or manual mask import; stale regions are refused by selectors.

## Pixel art and anime risks in generation

SD/SDXL/FLUX VAEs downsample 8×, structurally destroying pixel grids and fine linework
*inside* the mask; compositing saves everything outside, nothing inside. Pixel-art mode:
generative fill refused; classical/LaMa only, zero feather, nearest-neighbour resampling,
native-resolution crops aligned to 64px multiples. Anime: base diffusion models are
photo-biased; no anime finetune is bundled (checkpoint licences are a provenance swamp).

## Articulation without 3D

2D-only: free-form landmark points (no skeleton topology), region masks, axial/piecewise
warps. A conventional human skeleton/landmark layout may be an optional interpretation,
never the universal foundation — unknown appendages are regions with geometry,
appearance, relations, and confidence, `custom: true` when outside the seed label list.
Full pose-conditioned reconstruction is a research objective, not a PoC claim.

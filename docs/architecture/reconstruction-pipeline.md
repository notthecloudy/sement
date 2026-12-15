# Reconstruction pipeline

## Compositing invariant (the core guarantee)

Providers produce a **candidate** full image. The engine — never the provider — produces the result:

```
affected, alpha = feather_mask(raw_affected, feather_px)   # alpha 1 inside, Gaussian ramp at edge (sigma = feather/2, min 0.5); affected = alpha > 1e-3
out = composite(base, candidate, affected, alpha)          # out[affected] = alpha*candidate + (1-alpha)*base; out[~affected] = base copy, byte-identical
assert outside_diff(base, out, affected).max_absdiff == 0  # hard gate in execute_plan; breach → E_PROVIDER_FAILED, nothing stored
```

Research doc phrases affected as `dilate(mask, feather)`; code reality is Gaussian-alpha feather with `alpha>1e-3` threshold — equivalent intent, declared in op record via `affected_blob` + metrics.

## Warp holes

`warp_stretch` builds dest→source maps from anchor/tip/target_tip (scale must be ∈ [0.7,1.6] else `E_INVALID_SCALE`). `destination_footprint` = warped mask. **Holes** = footprint pixels whose sampled source coord lies outside the source limb mask. Holes are Telea-filled from the *pre-warp* image (`cv2.INPAINT_TELEA`, radius 5), returned as uncertainty mask blob, and set `degraded=True` with `holes` count in metrics. No invented anatomy; hole pixels are flagged invention. Pixel-art: `INTER_NEAREST` + threshold 0.5 (vs linear/0.01 otherwise). No re-layering: warp does not reorder or repair overlapping neighbouring regions — documented limitation.

## Fill ladder: classical vs LaMa vs diffusion

| | Classical Telea (landed) | LaMa ONNX (planned) | SD1.5 diffusion (planned, E2) |
|---|---|---|---|
| Method | Patch diffusion, small holes | Full-res CNN erase, no VAE bottleneck | Masked diffusion, 512² crop fp16 |
| Licence | Apache-2.0 (OpenCV) | Apache-2.0 (OpenCV dist.) | OpenRAIL-M, user-downloaded, hash-pinned |
| Honesty | Always `degraded=True`, never labelled semantic generation | Learned erase; blurry on large semantic holes | Photo-biased base; anime quality unknown until E2 |
| Pixel art | OK (nearest, feather 0 advised) | Best of learned options | Refused for pixel_art (8× VAE destroys grid) |

All three feed the same compositing path: provider output outside `affected` is discarded regardless of model behaviour. Generative models alone can never guarantee preservation; compositing can.

## Occlusion

Visible masks only. `depth_rank`/`occluded_by` drive warnings only. Disoccluded content = Telea/LaMa fill or flagged uncertainty holes — never presented as recovered truth. Post-op, intersecting regions marked stale until re-import/re-analysis.

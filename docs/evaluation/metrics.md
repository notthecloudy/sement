# Metrics (pending-E1/E2 thresholds where noted)

| Metric | Definition | Source in code | Threshold status |
|---|---|---|---|
| Outside diff (`outside_max_absdiff`, `outside_pixels`) | max/mean abs pixel diff between input and output over `~affected`; pixels = count outside | `composite.outside_diff`; stored in `Result.metrics.outside_diff`; asserted in `execute_plan` | **Hard gate now:** must be 0; nonzero raises `E_PROVIDER_FAILED` pre-storage |
| Inside coverage | `affected_pixels`, `affected_fraction` (post-feather); `mask_pixels` pre-feather in Plan | `execute_plan` metrics; Plan fields | Descriptive. Pre-feather fraction >0.95 or =0 refused at plan time (`E_INVALID_REGION`) |
| Colour error | `target_lab_distance_before/after` (a/b Euclidean to target Lab), `mean_abs_L_change_inside` | `ops/color.recolour` metrics | Descriptive now. Research target: inside mean \|ΔL\| ≤ 1.0 for recolour — pending validation on benchmark |
| Warp displacement | `tip_displacement = target_tip − tip`, `scale` (must ∈[0.7,1.6]) | `ops/warp.warp_stretch` metrics | Scale hard-refused outside range now; displacement accuracy vs intent descriptive until E3 |
| Warp holes | `holes` count = footprint pixels sampling outside source mask; uncertainty blob present iff >0 | warp metrics + uncertainty blob | Descriptive now; `degraded=True` iff holes>0 (honesty check). E3 sets acceptability |
| Segmentation IoU (E1) | per-region IoU vs reference masks; median major-region IoU per style | none landed (manual only) | pending-E1 kill: anime median <0.50 → pivot |
| Confidence calibration | score-vs-IoU bins (detection/label/mask_iou_pred), monotonicity | fields exist, all null for manual | pending-E1; current 0.45 gate uncalibrated |
| Fill quality (E2) | human coherence rating per prompt + time/image | none landed (Telea metrics: `masked_pixels`, radius) | pending-E2 kill: OOM/heavy offload, >60 s/img, incoherent |
| Fill honesty | classical results `degraded=True` always | `inpaint_classical` metrics | **Hard honesty gate now** |
| Cost | wall time/op, peak VRAM (NVML), peak RAM | not instrumented yet | pending-E1/E2 measurement; registry `vram_estimate_mb` unmeasured (0) until then |

Rule: descriptive metrics are reported per style/op, never averaged into one score. Hard gates fail the run regardless of other numbers.

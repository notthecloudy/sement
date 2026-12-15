# Technical debt (from actual PoC code shortcuts)

| Debt | Where | Risk / fix trigger |
|---|---|---|
| `pending.json` single-file simplicity: corrupt JSON silently → `{}`, no versioning, concurrent writers race (last-writer-wins whole file) | `engine.py:_load_pending/_save_pending` | Lost previews under concurrent CLI/MCP. Fix when MCP lands: per-result files or lock |
| No blob GC: truncated redo-tail ops, superseded previews, rejected-then-referenced edge cases leave unreachable CAS blobs forever | `store.py` (delete exists, no sweep); `engine.commit` truncates `ops[head+1:]` without blob cleanup | Disk growth on long edit sessions. Fix: reachability sweep from manifest (source+masks+ops blobs) |
| No branching undo: commit-after-undo destroys redo tail permanently | `engine.py:commit` `del ops[head+1:]` | User surprise. Documented behaviour; DAG only if needed |
| bbox xyxy-exclusive (`max+1`) vs inclusive expectations elsewhere | `providers/manual.py:_bbox`; union logic in `engine.import_masks` | Off-by-one in external tools consuming bbox. Documented in terminology; keep consistent |
| Appearance recompute failures swallowed silently on colour commit (`except: pass`) | `engine.commit` | Stale appearance without signal. Advisory-only field limits blast radius |
| Non-colour commit stale-marking failures also swallowed (`except: pass`) | `engine.commit` | Region may stay non-stale incorrectly → gate relies on it. Tighten when ML providers land |
| Confidence gate ≠ research tiers: only 0.45 implemented, `mask_iou_pred` unused, `label` reuses detection conceptually | `engine.CONFIDENCE_GATE` | Uncalibrated refusals/accepts. Calibrate in E1 |
| `analyses[]` field unused by landed code | `schema.ProjectManifest` | Dead weight; reserved for planned analysis stages |
| Alias sprawl (`SEED_TERMS`, `Manifest=ProjectManifest`, dict-style access on Plan/Result/ProviderInfo, op aliases) | `schema.py`, `engine.py`, `providers/base.py`, `ops/*` | Compatibility shims; prune only with consumer audit |
| Engine imports store's private `_atomic_write_bytes` | `engine.py:_save_pending` | Encapsulation leak; promote to public when touched |
| Warp `hole_fill` accepts "telea" string but same classical path; no LaMa/diffusion holes | `ops/warp.py` | Naming implies choices that don't exist yet |
| No timing/VRAM instrumentation; registry VRAM all 0 (unmeasured placeholders included) | `registry.py`, ops |-benchmarks (E1/E2) must instrument before any perf claim |
| Per-call model reload latency: providers load per call (SD 2320 ms load, LaMa ~1–2 s session overhead, CLI analyse 12 s incl. loads); no session cache | `providers/sd_inpaint.py`, `providers/lama.py`, `providers/grounding_sam.py` | Interactive latency + SD load-peak inflation (2156 MB vs 1260 MB inference-only). Fix: session caching under VRAM mutex, one resident model (failure-analysis F12) |
| SD safety checker disabled (`safety_checker=None`) after NSFW false positive on tight crop | `providers/sd_inpaint.py` | Generated content unfiltered; needs explicit product/legal decision + alternative filtering (F7) |
| torch/torchvision/transformers pin maintenance: `torch==2.6.0` + `torchvision==0.21.0` hard-required by transformers Sam2 (`db3eff8`); `transformers>=5.27.1`, `diffusers==0.43.0` float | `pyproject.toml` [generative] | Upgrades must move as a tested unit; lockfile discipline before production |
| Single-character `analyse`: all regions attach to `characters[0]` (warned) | `engine.py:analyse` | Multi-character images get one merged identity (F9). Fix: character splitting + per-region assignment |
| Gaussian feather vs research-doc dilation wording drift: research docs phrase affected as `dilate(mask, feather)`; code is Gaussian-alpha (sigma=feather/2, min 0.5) with `alpha>1e-3` | `docs/research/image-editing-and-reconstruction.md` vs `composite.py` (already declared in reconstruction-pipeline) | Doc/code vocabulary drift; align research doc wording at next research-doc touch |
| CLI `fill` has `--provider` but no `--prompt`/`--seed`; MCP `preview_fill` has no provider/prompt/seed args — SD fill reachable only via engine params | `cli.py:fill`, `mcp_server.py:preview_fill` | Surface asymmetry: generative tier invisible to CLI/MCP-only users. Fix: add flags/tool args mapping to engine params |

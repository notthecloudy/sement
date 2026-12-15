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

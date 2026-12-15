# Document and history model

## Layout

```
<project>/
  manifest.json        # ProjectManifest, atomic save
  pending.json         # {result_id: Result-dict} previews awaiting commit/discard (deleted when empty)
  preview.png          # CLI default preview output (only when CLI op runs)
  blobs/<hh>/<rest>    # CAS blobs, SHA-256 hex split 2/rest
```

## Manifest + op log

`manifest.json` is the single source of truth: source, characters, regions, landmarks, relations, analyses, ops, `head_op`. Current image = source blob if `head_op<0` else `ops[head_op].output_blob`. Each commit appends one `OpRecord` (plan_hash, in/out/affected/uncertainty blobs, params, seed, providers_used, degraded, metrics, ts).

## pending.json previews

`Engine.save_pending(result)` stores Result dict keyed by `result_id`; CLI writes it on every non-`--commit` op so a later process can `commit --result <id>` / `discard --result <id>`. `_load_pending` tolerates corrupt/missing file → `{}` (simplicity debt, see technical-debt). Commit/discard drop the entry; discard also deletes unreferenced blobs.

## Undo/redo: head pointer only

`undo()`: `head_op -= 1` (floor -1). `redo()`: `head_op += 1` (ceiling `len(ops)-1`). Both save manifest. No branch DAG: commit while `head_op < len(ops)-1` **truncates the redo tail** (`del ops[head_op+1:]`) before appending. Truncated op blobs become unreferenced CAS garbage (no GC — debt).

## Atomic save

All persistence (`manifest.json`, `pending.json`, blob writes) via `store._atomic_write_bytes`: write `.tmp-<uuid>` in same dir → fsync → `os.replace`. Crash leaves previous complete file. Blob `put_bytes` short-circuits if hash path exists (content-addressed dedup).

## Staleness propagation on commit

- Colour commit: target region stale cleared + appearance recomputed from output (best-effort; failure swallowed, commit must not fail).
- Warp/fill commit: every region whose mask intersects `affected_blob` → `stale=True`, refused by selectors until mask re-import.

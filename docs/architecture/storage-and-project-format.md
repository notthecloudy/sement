# Storage and project format

## Directory layout

```
<project_dir>/
  manifest.json
  pending.json        (only while previews outstanding)
  preview.png         (CLI convenience copy; not part of format semantics)
  blobs/
    ab/
      cdef...          # file named by remaining 62 hex chars of SHA-256
```

## Blob addressing

`CASStore.path_for(hash) = blobs/hash[:2]/hash[2:]`. `put_bytes(data) -> sha256 hex` (atomic, dedup on existing). Images stored as-encoded bytes (source kept in original encoding bytes on init; masks/candidates/previews/affected/uncertainty stored as PNG via cv2 encode in `engine.encode_png`/`manual`). `exists/delete` provided; delete is used by `Engine.reject` for unreferenced preview blobs only.

## Manifest serialisation

`json.dumps(model_dump(by_alias=True, mode="json"), indent=2, sort_keys=True) + "\n"`. `Relation.from` serialises under alias `from`. Load via `ProjectManifest.model_validate`.

## Export reality

**Export is a single PNG of the current head image** (`cli.py:export`: decode current blob → `encode_png` → write `out`). There is **no zip/project-archive export in landed code** — plans mentioning zip export must land implementation first. Project portability today = copy the project directory (manifest + blobs are self-contained; no absolute paths stored inside manifest).

## Format versioning

`schema_version=1`. No migration machinery yet; `extra="ignore"` on models tolerates unknown fields on load.

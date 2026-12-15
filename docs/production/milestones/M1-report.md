# M1 report — Manual editor, engine-complete

Branch `m1-manual-editor` (from M0 `ce860ff`). No shell built: roadmap puts
desktop at M2 behind a spike gate. No AI provider required for any M1 path.

## Commits

- `0179501` feat(m1): pure mask ops + region CRUD engine methods.
- `2052d2a` docs(desktop): UI research, HeroUI evaluation, Tauri feasibility.
- `eb9ed2f` feat(m1): CLI + MCP accept/revalidate/region/mask surfaces, R4 affected surface.
- `64f1113` feat(m1): `mask_pixels` carried Plan→Result, per-category manual demo.
- This report + roadmap status commit (docs).

## Delivered

- **Mask ops** (`sement/mask_ops.py`, new): brush (disk stamps, erase),
  polygon, lasso, rectangle, ellipse, grow/contract, feather, invert,
  clear, combine (union/intersect/subtract). Pure uint8 in/out, inputs
  never mutated. Empty and full-canvas results refused with coded
  `E_INVALID_REGION` before any write — never clamped.
- **Region model** (`engine.py`): `create_region`, `apply_mask_op`
  (mints a derived Region sibling, `derived_from=[source]`, CAS blob,
  hash-chained history op), `rename_region` (supersedes + SUPERSEDES
  relation), `delete_region` (new `deleted` status; DB column already
  unconstrained TEXT), `duplicate_region`, `set_region_visible`,
  `revalidate_region` (clears `stale` in place, unblocking plans),
  `list_regions`. Actor recorded on all new mutating ops.
- **CLI**: `accept`, `revalidate`, `regions`, `region inspect/create/
  rename/delete/duplicate/set-visible`, `mask` (14 ops). Shared flags
  `--points/--radius/--erase/--px/--p1/--p2/--center/--axes/--other/
  --actor`. `project_dir` positional like every existing verb.
- **MCP**: 9 new tools (24 total): `accept_proposal`,
  `revalidate_region`, `list_regions`, `create_region`,
  `apply_mask_op`, `rename_region`, `delete_region`,
  `duplicate_region`, `set_region_visible`.
- **R4 affected breakdown** on CLI/MCP previews: requested region, mask
  blob id, bbox, affected blob, `affected_pixels`, `mask_pixels`,
  `grown_px`, `outside_diff` (explicit null where not computed), warp
  `holes_count` where present.
- **Desktop research** (`docs/production/desktop/research-and-design.md`):
  HeroUI 3.2.9 evaluated — adopt-with-custom-canvas verdict (shell
  primitives only; Apache-2.0 core, pin version, recheck license) —
  plus editor interaction patterns and Tauri feasibility risks/gates
  (T1 WebGL2 soak, T2 pen truth table first).

## Acceptance evidence

- Suite: **189 passed, 3 skipped** (env-gated providers), 8.5s.
- `tests/test_mask_ops.py`: 28 tests — pure-op algebra on synthetic
  masks, coded empty/full refusals with project unchanged, rename/
  duplicate/delete/revalidate semantics, persistence reload,
  preservation (`outside_diff == 0`) on derived regions.
- `tests/test_m1_demo.py`: parametrized photo/anime/render/pixel-art
  manual workflow — rectangle region → grow → recolour preview/commit
  → classical fill → undo/redo byte-equality → export with pixels
  outside the affected mask byte-identical to the source.
- CLI smoke: brush create → grow → recolour `--preview` reported
  `outside_diff.max_absdiff == 0`.

## Not in M1 (explicit dispositions)

- **Desktop shell (Tauri spike)**: M2, gated on T1/T2 feasibility.
- **R7 install operations / R10 progress-cancellation / R8
  external-change diff**: M2. No progress hooks built; large ops are
  synchronous with no partial state (locked writes).
- **Pair diagnostics (R3)**: not listed in roadmap M1 scope; unchanged.
- **`vacated_count` + fill `holes_count`**: computed nowhere today
  (warp fused maths reports `holes` only). Deferred to warp-unfusing
  work (M4) — surfaced as absent, never fabricated.
- **Warp unfusing / anatomical deformation**: M4, not presented as a
  production feature.
- Feathered masks binarize at >127 on engine reload (existing
  `decode_mask` behaviour, unchanged in M1).

## Next milestone

M2: Tauri feasibility spike first (T1 WebGL2 tiled-canvas soak on
Linux/WebKitGTK + T2 pen truth table; Electron fallback if either
fails), then provider manager (R7) and the editor shell on the
HeroUI-primitives + custom-canvas plan.

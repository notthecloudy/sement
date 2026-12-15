# Security and privacy

## Offline, no telemetry

Runtime requires no network. `capabilities()` downloads/loads nothing; providers never fetch weights implicitly. No analytics, no crash reporting, no phone-home anywhere in landed deps (numpy/Pillow/opencv/pydantic). Planned ML posture (ADR-0003): `HF_HUB_OFFLINE=1`, weights pre-fetched by explicit user action.

## No arbitrary FS/shell surface

Engine writes only inside project dir (blobs, manifest, pending) via atomic temp+replace. CLI additionally writes explicit user-named outputs: `export out`, `--preview path`, and reads `init image`, `import-masks masks_json` + referenced mask PNGs. No subprocess/shell/eval in `src/`. Planned MCP: workspace-root confinement (see mcp-design).

Input trust boundaries validated: hex colour parse, point parse, mask entry shape (`label`+`mask` required), empty/oversized masks (`E_INVALID_REGION`: 0 px or >95%), warp scale bounds [0.7,1.6] (`E_INVALID_SCALE`), unknown provider/op refused. Masks are resized to image shape with nearest where mismatched (documented behaviour, not silent content change beyond geometry normalisation).

## Hash-pinned user-downloaded weights (planned ML)

OpenRAIL weights (SD inpainting): user downloads themselves after licence acceptance; SHA-256 recorded in registry per ADR-0001; never bundled, never silently fetched. Apache/MIT/BSD weights (SAM2.1/GDINO/LaMa) bundle-safe per licence matrix. [COUNSEL] items in licensing doc gate any binary release.

## Error hygiene

All expected failures coded `E_*` with short messages; CLI prints `{"code","error"}` JSON to stderr, exit 1, never a traceback for handled errors (last-resort handler still JSON+nonzero). Error messages include user-supplied ids/labels (no secrets exist in this system). Manifest stores `rights_note` for source provenance — documentation aid, not rights clearance.

## Privacy

Images stay on local disk; project dir is self-contained. No embeddings/face recognition in PoC (appearance = Lab stats only). No output-ownership/copyright claims made for generated pixels (UK law unsettled — licensing doc).

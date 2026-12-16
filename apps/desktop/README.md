# sement desktop shell (M2 production)

Tauri 2.13.1 shell + production Python stdio sidecar. The Rust supervisor
(`src-tauri/src/main.rs`) contains **no engine logic**: it spawns the
sidecar, forwards whitelisted JSON-RPC (the 24 `WorkspaceTools` methods
plus `install_provider`/`install_status`),
serves workspace files over `workspace://file/<rel>`, and writes uploads
confined to `<workspace>/uploads/`. Engine code stays in `src/sement/`
(`sement.sidecar` is the production entrypoint; `sement.dev_bridge` is the
dev-only HTTP variant).

## Dev run

```fish
# 1. frontend deps + tauri cli (once)
npm --prefix apps/web install
npm --prefix apps/desktop install

# 2. run the shell in dev (vite on :5173 via beforeDevCommand, dev sidecar via env)
set -x SEMENT_DEV_SIDECAR 1
# optional: set -x SEMENT_WORKSPACE ~/my-workspace   (default ~/sement-workspace)
npm --prefix apps/desktop run tauri
```

`SEMENT_DEV_SIDECAR=1` makes the supervisor spawn
`<repo>/.venv/bin/python -m sement.sidecar` with cwd = repo root, so no
PyInstaller build is needed while iterating. Without it the shell expects
the bundled sidecar resource (below) and logs `sidecar spec: NONE` if it is
missing; RPCs then fail with `E_SIDECAR_SPAWN`.

Browser-only dev still works without Tauri: run the dev bridge
(`python -m sement.dev_bridge --workspace <dir>`, :8765) and
`npm --prefix apps/web run dev`; the frontend picks `DevBridgeTransport`
when `window.__TAURI__` is absent.

## Packaging

```fish
# 1. build the frozen sidecar into src-tauri/resources/sidecar/ (onedir)
bash apps/desktop/scripts/build-sidecar.sh

# 2. build the Tauri bundle (frontendDist ../../web/dist, deb + appimage)
npm --prefix apps/web run build   # tauri build also runs this via beforeBuildCommand
cd apps/desktop
# AppImage step needs both vars (see "AppImage diagnosis" below); CI must set them too:
set -x LD_LIBRARY_PATH "$PWD/src-tauri/resources/sidecar/_internal:$LD_LIBRARY_PATH"
set -x APPIMAGE_EXTRACT_AND_RUN 1
./node_modules/.bin/tauri build
```

Notes:

- Run `build-sidecar.sh` **before** any cargo/tauri build: `tauri-build`
  fails compile if `resources/sidecar` does not exist. The built tree is
  gitignored (`src-tauri/resources/sidecar/`).
- `frontendDist` is `"../../web/dist"` relative to `src-tauri/` (Tauri
  resolves it against the config directory), i.e. `apps/web/dist`.
- Vite `base: "./"` (apps/web) makes bundled assets relative so the
  `tauri://localhost` custom protocol serves them at any mount depth.

### Sidecar packaging decision: onedir RESOURCE dir (measured 2026-12-15)

| Variant | Size | Cold startup-to-handshake |
|---|---|---|
| `--onedir` | 334 MB extracted | ~0.42 s (421–448 ms, 4 runs) |
| `--onefile` | 124 MB single file | ~1.6 s (1572–1646 ms, 3 runs) |

Onedir wins despite the larger footprint: the shell respawns the sidecar on
every workspace change, and onefile pays temp-extraction (`_MEI`) on each
spawn. So the bundle ships the onedir tree as a Tauri **resource** and the
supervisor spawns `<resource_dir>/sidecar/sidecar` (it also probes
`<resource_dir>/resources/sidecar/sidecar` for bundler layout variance).
`externalBin` single-file naming was rejected with onefile.

Build flags (`build-sidecar.sh`): `--onedir --name sidecar --paths src`,
entry `scripts/sidecar_entry.py` (package-context wrapper so
`sement.sidecar`'s relative imports resolve), modules excluded:
`torch`, `torchvision`, `diffusers`, `transformers`, `accelerate`.
Frozen smoke (handshake + capabilities against the built binary):

- available: `manual`, `classical-telea`, `core-color`, `core-warp`
- missing_weights: `lama-onnx`, `sd-inpaint`, `grounding-sam` — honest
  reporting: the base bundle carries no weights and no torch, so the
  generative/grounding providers report unavailable instead of failing.

### Bundle artifacts (measured 2026-12-16, full `tauri build`, exit 0)

`bundle.targets` in `tauri.conf.json` is **`["deb", "appimage"]`** (kept;
CI/workflow lane reads targets from there and must set the AppImage env
vars in step 2 above or the appimage step fails).

| Artifact | Size | Status |
|---|---|---|
| `sement_0.1.0_amd64.deb` | 129.85 MiB | built |
| `sement_0.1.0_amd64.AppImage` | 236.85 MiB | built with the mitigation below; smoke-launched (timeout 20s, `--appimage-extract-and-run`): bundled frozen sidecar child spawned and `sidecar handshake ok` logged, no orphans after kill |

### AppImage diagnosis (2026-12-16)

Baseline verbatim failure (`tauri build --bundles appimage`, exit 1):

```text
failed to bundle project: `failed to run linuxdeploy`
```

Mitigations tried, in order:

1. `APPIMAGE_EXTRACT_AND_RUN=1` alone: same verbatim failure, exit 1.
2. `NO_STRIP=true` (+ `APPIMAGE_EXTRACT_AND_RUN=1`, `--verbose`): same
   root error surfaced by verbose linuxdeploy output (not strip-related):
   `ERROR: Could not find dependency: libavif-c6062d5f.so.16.4.2` /
   `ERROR: Failed to deploy dependencies for existing files`.
   `ldd` on the release binary shows no missing libraries, so the binary
   itself is fine: linuxdeploy scans *every* ELF in the AppDir, including
   the 334 MB PyInstaller resource tree, and cannot resolve the hashed
   SONAMEs inside `resources/sidecar/_internal/` (e.g. PIL's `_avif`
   extension needing `libavif-c6062d5f.so.16.4.2` from its parent dir).
3. **Fix:** put that directory on the search path for the bundler:
   `LD_LIBRARY_PATH=<abs>/apps/desktop/src-tauri/resources/sidecar/_internal`
   plus `APPIMAGE_EXTRACT_AND_RUN=1` → exit 0, 236.85 MiB AppImage.
   No config change needed; `appimage` stays in `bundle.targets`.

### Live shell exercise (2026-12-16, debug binary, real display)

`cargo build` (debug), then `DISPLAY=:0 SEMENT_DEV_SIDECAR=1 timeout 45
target/debug/sement-desktop`. Process tree while running:
`timeout → sement-desktop → python -m sement.sidecar --workspace
sement-workspace`; log shows `sidecar handshake ok: {"engine_version":
"0.1.0","protocol_version":1,...}`. After timeout kill: no
`sement-desktop`/`sidecar` orphans.

Screenshot (grim, Wayland; `/tmp/opencode/m2-shell-shot.png`, 1920×1080,
not committed) shows the frontend loaded: top bar (`Undo`/`Redo` disabled,
`Providers 4/7`, `bridge online`), welcome card "sement editor" with
"Bridge online — Workspace: /home/cloudy/Documents/sement/
sement-workspace", "Open existing project" and "Create project from an
image" forms. No bridge error visible. A second launch + one `xdotool`
click (`/tmp/opencode/m2-shell-shot2.png`) was inconclusive: the window
tiled fullscreen instead of the right-half layout of the first shot, so
the click missed the Open button; no visible change, process healthy,
no orphans. `xdotool search` finds no X11 window under Wayland.

**Unexercised:** the folder picker (`pick_workspace`) — the frontend does
not call it yet and shows no picker affordance, so there was nothing to
drive; the click-through above is also not verified interaction.

### workspace:// confinement tests

Handler confinement is extracted as pure
`resolve_workspace_path(ws, rel) -> Result<PathBuf, ResolveError>`
(canonicalised containment; absolute-inside still allowed, everything
escaping → `Escape`/403). `cargo test` in `src-tauri`: **5 passed**
(normal nested file, `../` traversal + missing + directory,
absolute-outside rejected / absolute-inside ok, symlink escape via a
temp symlink, content-type mapping for png/jpg/jpeg/webp/gif/svg/json/
txt/unknown). `cargo fmt --check` and
`cargo clippy --all-targets -- -D warnings` also pass for this crate
(fmt reformatted the previously unformatted file; two pre-existing
clippy errors fixed: doc lazy-continuation, complex-type alias).

## Runtime wiring

- Commands: `engine_rpc(method, params)` (26-method whitelist enforced in
  Rust *and* in the sidecar; `install_provider` gets an 1800s RPC timeout,
  all other methods keep 120s), `engine_handshake()`, `set_workspace(path)`
  (kill + respawn + handshake), `pick_workspace()` (tauri-plugin-dialog
  folder picker → set_workspace → emits `workspace-changed`),
  `write_workspace_file(rel, data_base64)` (basename-sanitised, 25 MB cap,
  `<workspace>/uploads/` only, returns `uploads/<name>`).
- `workspace://file/<rel>` serves confined bytes with content-type by
  extension (png/jpg/webp/gif/svg/json/txt); traversal and symlink escapes
  get 403 (canonicalised containment check in Rust).
- Startup workspace: `$SEMENT_WORKSPACE` else `~/sement-workspace`
  (created). `ExitRequested` kills the sidecar child; EOF on stdin also
  exits the sidecar cleanly (0).
- Frontend transport selection: `window.__TAURI__` present →
  `TauriTransport` (`@tauri-apps/api/core` invoke, `withGlobalTauri`
  enabled), else `DevBridgeTransport`. Capability file grants
  `core:default` + `dialog:allow-open` to the main window.

## Known limits

- **Linux only, tested here.** Windows (NSIS + WebView2 payload) and
  macOS (signing/notarization) bundles are untested (ADR-0008
  BLOCKED-platform for those webviews; real-pen T2 remains
  BLOCKED-hardware everywhere). `.deb` depends on system
  `webkit2gtk-4.1`; AppImage bundles the WebKitGTK stack.
- Sidecar bundle is x86_64-linux/glibc-specific (PyInstaller onedir from
  this host); rebuild on each target platform.
- No auto-update, no code signing, no crash reporting.
- CSP is `null` (matches the spike); tighten before any remote-content use.
- `pick_workspace` returns `E_CANCELLED` when the picker is dismissed; the
  frontend does not yet call it or listen for `workspace-changed` (shell
  commands are wired and exercised via supervisor logs/smoke only).
- Observed 2026-12-16 (not fixed here): with no `$SEMENT_WORKSPACE`, the
  default workspace resolves as relative `sement-workspace` under the
  process cwd (repo root in dev → `<repo>/sement-workspace`; inside the
  AppImage → the extracted `usr/sement-workspace`), not `~/sement-workspace`.

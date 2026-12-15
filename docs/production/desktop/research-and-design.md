# Desktop research and design (M1 preparation)

Status: research only. No shell is built in M1 — the production roadmap
(`../architecture/implementation-roadmap.md`) assigns the desktop spike to M2.
This note records the evidence so M2 starts from decisions, not rediscovery.
Research date: 2026-12-15 (librarian pass over official docs/repos).

## Verdict

Tauri 2.13.1 + TypeScript/React + custom WebGL2 tiled canvas + Python
sidecar (PyInstaller) over stdio JSON-RPC is viable **if** the Linux
(WebKitGTK) spike passes. Linux is the make-or-break platform: WebGL2 and
pen input on WebKitGTK are the two unverified risks. Spike gates T1/T2 below
must pass before committing to the shell; failure on any platform means the
documented Electron fallback (uniform Chromium, no WebView variance).

HeroUI: adopt-with-custom-canvas — shell primitives only. The canvas,
overlays, brush cursor, and region tree are custom code, never HeroUI.

## Component library: HeroUI

- `@heroui/react` 3.2.9 (2026-12-08). Requirements: React >= 19,
  Tailwind >= 4 (mandatory), `react-aria`/`react-aria-components` peers.
  No Provider needed in v3. Foundation is React Aria + Tailwind v4,
  compound-component API.
- Licence: core package Apache-2.0 (npm metadata and v3-branch LICENSE).
  Flag: the main-branch LICENSE still reads MIT from legacy; PRs #6929/#6973
  fixed badge/license in 3.2.7. Action: pin the exact version and recheck
  the licence file at adoption time.
- Coverage (editor-shell relevant): button/toggle/toolbar, dropdown/menu,
  modal/alert-dialog/popover, tooltip, tabs, input/slider, full color suite
  (color-picker/area/slider/swatch), toast, switch. No dedicated settings
  component — compose from tabs/accordion/fieldset. Pro ($299 perpetual web /
  $99/yr updates) gates kanban/data-grid/charts/command-menu — none are
  editor-critical; do not buy.
- Accessibility: React Aria heritage, WCAG-oriented; no VPAT found; the
  default "vibrant" palette may fail WCAG — theme tokens are overridable.
- Theming: CSS variables / `@theme` tokens (oklch, color-mix), density by
  token override. Per-component subpath imports, tree-shakeable.
- Maintenance: monthly 3.2.x releases, small core team, peer-bump churn —
  pin peer versions.
- Unverified: HeroUI CSS (oklch/color-mix/@layer) inside WebKitGTK 4.1 —
  must be covered by spike T6.

Alternatives considered: shadcn/ui + Radix (MIT, copy-source you maintain;
gaps in color/toast), plain Radix (MIT, unstyled primitives, most control,
most styling work), Ark UI (headless, bring-your-own-styles). HeroUI wins on
coverage-per-effort for a small team; revisit if the licence pin or WebKitGTK
CSS spike fails.

## Interaction patterns worth copying (Krita/GIMP/Photopea official docs)

Consensus patterns to adopt, each remappable where editors diverge:

1. Hold Space = pan/hand; Ctrl+Space = temporary zoom, release returns.
2. Cursor-anchored zoom on wheel (Ctrl or Alt wheel — divergent; pick one,
   make it remappable).
3. Brush = dab stamps along the stroke path (spacing <= 25% of size),
   size + hardness controls, pressure drives size or opacity (toggle).
4. Foreground/background colour pair: X swaps, D resets.
5. Selections (rect/ellipse/lasso/polygon) support boolean modes
   replace/add/subtract/intersect, plus feather. Polygon: Delete = undo
   corner, Enter = finish.
6. Ctrl+click a layer/mask thumbnail selects its alpha — essential for
   "selection from region".
7. Layer docker: blend mode + opacity block on top, stack with
   eye/name/thumbnail, bottom ops bar (add/duplicate/move/mask/delete).
8. Mask editing: clicking the mask thumbnail chooses the edit target;
   Shift+click toggles mask enable; density/feather as mask properties.
9. Linear clickable history, newest at bottom; clicking an entry undoes to
   that point.
10. Dockable panels anywhere + floating + saved workspaces.
11. Krita-style right-click popup palette at the cursor for quick tools.
12. Fully remappable shortcuts + action search.

Gaps found: no official "mirror view" before/after in Krita docs — design
our own compare toggle. GIMP's wand has live threshold dragging; note for
the (M3+) automatic tools, not M1 manual tools.

## Tauri 2.x feasibility evidence

- WebViews: WebView2 (Windows, Evergreen), WKWebView (macOS; Safari 15+
  implies macOS 12 floor for WebGL2), WebKitGTK 4.1 (Linux, system dep).
- WebGL2: fine on Chromium/WebView2. On WebKitGTK it is the known weak
  spot: no caniuse/MDN baseline listing; GitHub evidence includes
  context-lost on Arch (#6559), compositor freeze on webkit2gtk 2.40.5
  (workaround `WEBKIT_DISABLE_COMPOSITING_MODE=1`, #7761), a Tauri 2 SIGSEGV
  on NVIDIA GTX 1070 with all workarounds failing (#14721), blank under Xvfb
  (#15936). Treat Linux WebGL2 as unproven until T1 passes on Intel/NVIDIA/AMD.
- Pointer/pen: Pointer Events baseline is fine (pressure widely available
  since 2020; capture needs `touch-action: none`). Pen fields
  (pressure/width/height/tilt/coalesced events) on WKWebView/WebKitGTK are
  unverified — no upstream tracking; hardware spike T2 is mandatory.
- HiDPI/Wayland: devicePixelRatio handling has an open Tauri bug (#5600);
  spike must check backing store = CSS x DPR and pointer error < 1px after
  monitor hotplug (T3).
- Sidecar: officially blessed for Python/PyInstaller
  (tauri.app/develop/sidecar). `bundle.externalBin` per-platform-triple
  binaries; JS `Command.sidecar` spawn + stdout events (raw encoding), or
  Rust `shell().sidecar`; capability `shell:allow-execute` with exact args.
  Gotcha to verify in spike: bare-name resolution (Rust) vs path (JS).
- PyInstaller 6.22: onedir is faster and debuggable; onefile starts slow with
  temp extraction and known `_MEI` leak issues, breaks on noexec `/tmp`.
  `externalBin` wants a single file — onefile fits the shape, onedir folder
  bundling is unverified. Per-OS/arch builds only, no cross-builds.
- Packaging: deb/rpm/AppImage/MSI/NSIS/DMG. macOS signing + notarization
  mandatory ($99/yr); externalBin notarization has an open issue (#11992).
  Windows: prefer NSIS (MSI/VBScript deprecation). Linux: webkit2gtk-4.1
  distro variance is the packaging risk.

## Spike gates for M2 (pass criteria; T1/T2 failure => Electron)

- T1 WebGL2 tiled canvas soak, Linux first (Intel/NVIDIA/AMD, Arch +
  Ubuntu 24.04): >= 55 fps at DPR 2 for 30 min, zero context-lost events.
- T2 Pen truth table on real tablet hardware (all three OSes): pressure,
  width/height, tilt, coalesced events, pointer capture.
- T3 HiDPI: DPR 1 / 1.5 / 2 / 3, mixed monitors, hotplug; pointer error < 1 px.
- T4 Sidecar: onefile vs onedir, stdio JSON-RPC 10k sequential + 100 parallel
  requests, kill/restart recovery, p95 startup — choose by numbers.
- T5 Clean-machine packaging: NSIS, notarized DMG, deb + AppImage on oldest
  supported distro; noexec `/tmp` check.
- T6 HeroUI shell in WebKitGTK 4.1: light + dark computed styles correct,
  keyboard/a11y walkthrough.
- T7 Shortcut conflicts (Space / Ctrl+Space / wheel zoom) on all three OSes.
- T8 Stroke throughput: replay 10k dabs, no frame stall > 16 ms.

## Design direction (when built)

Professional creative tool: dark neutral workspace (light theme if cheap),
restrained accent, high information density without clutter, canvas is the
focus. Layout: top bar (project/save/undo/export), left tool rail
(pointer/brush/eraser/polygon/lasso/rect/ellipse/hand/zoom), central
canvas, right panels (regions, mask properties, operation settings,
diagnostics), bottom status (zoom, dimensions, tool, region, warnings).
Every visible control must work or not be shown. The Python engine stays
authoritative for all image/project logic; the frontend owns presentation
only, over typed contracts (image refs and tiles, never full images over RPC).

## Sources

HeroUI: heroui.com docs, github.com/heroui-inc/heroui (releases, LICENSE
fixes #6929/#6973), npm registry metadata for `@heroui/react`.
Editors: docs.krita.org, gimp.org/docs, photopea.com/learn (official help).
Tauri: tauri.app (sidecar, capabilities, distribution), GitHub issues
#6559/#7761/#14721/#15936/#5600/#11992. MDN/caniuse for Pointer Events and
WebGL2 baselines. PyInstaller 6.22 release notes.

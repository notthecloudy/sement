# System overview

```mermaid
flowchart TD
  CLI["CLI<br/>sement.cli (14 verbs, JSON)"] --> ENG
  MCP["MCP server<br/>sement-mcp stdio (15 tools)"] --> ENG
  GUI["Gradio thin client<br/>(planned) / Tauri later"] -->|"same engine API"| ENG
  ENG["Engine<br/>engine.py: build_plan → execute_plan → commit"] --> REG["Registry<br/>registry.py: capabilities()"]
  REG --> MAN["manual (segment)<br/>available"]
  REG --> COL["core-color<br/>available"]
  REG --> WRP["core-warp<br/>available"]
  REG --> TEL["classical-telea (inpaint)<br/>available, degraded"]
  REG --> GS["grounding-sam (segment)<br/>env-resolved, sequential unload"]
  REG --> LM["lama-onnx (inpaint)<br/>Apache-2.0, CPU"]
  REG --> SD["sd-inpaint (inpaint)<br/>OpenRAIL-M, user-download-only"]
  ENG --> CAS[("CAS store<br/>blobs/&lt;hh&gt;/&lt;rest&gt; SHA-256")]
  ENG --> MF["manifest.json + pending.json"]
  COMP["composite.py: feather + composite + outside_diff hard gate"] --> CAS
```

## Boundaries

- **Engine is the only writer.** CLI/MCP/GUI call Engine methods; providers return candidate images, engine composites. No provider touches the manifest or full final image.
- **CAS store** (`store.py:CASStore`) holds all bytes: source, masks, candidates, previews, affected/uncertainty masks. Manifest holds only hashes + metadata.
- **Registry** (`registry.py:PROVIDERS`) is code-defined, static today. `capabilities()` is pure: no downloads, no model loads.
- **Ops** (`ops/color.py`, `ops/warp.py`, `ops/inpaint_classical.py`) are pure numpy/cv2 functions: `(image, mask, params) → (candidate, uncertainty|None, metrics)`.
- Python 3.12 via uv; numpy/Pillow/opencv-headless/pydantic. Offline at runtime.

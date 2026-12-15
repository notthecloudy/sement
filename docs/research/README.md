# Research docs

Primary-source research verified 2026-12-15 (no model executed during research; hardware numbers must come from E1/E2). Synthesis in [executive-summary.md](executive-summary.md); framework choices in [framework-comparison.md](framework-comparison.md); measured hardware in [hardware-and-performance.md](hardware-and-performance.md).

## Pre-existing primary docs

| Doc | Contents |
|---|---|
| [segmentation-and-parsing.md](segmentation-and-parsing.md) | Detector/segmenter/cutout/face/pose candidates; parsing verdict (none adopted); licence rejects |
| [character-understanding.md](character-understanding.md) | Flat regions + lite relations; per-field confidence; identity/style per category |
| [image-editing-and-reconstruction.md](image-editing-and-reconstruction.md) | Preservation invariant, op ladder, warp holes, pixel-art/anime risks |
| [licensing-and-provenance.md](licensing-and-provenance.md) | Code vs weights vs training-data licence matrix; accepted/excluded summary; [COUNSEL] items |
| [research-gaps.md](research-gaps.md) | Ranked risks; E1/E2/E3 kill experiments; open questions; deliberately-not-built list |
| [bibliography.md](bibliography.md) | URLs for repos, papers, model cards, licence files |

Decisions taken from this research: [../decisions/](../decisions/) ADR-0001 (licensing), ADR-0002 (segmentation stack, pending E1), ADR-0003 (Python 3.12/uv).

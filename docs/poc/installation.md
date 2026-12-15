# Installation

Requires: uv, Python 3.12 (uv-managed; **never system python3.14** — ADR-0003), Linux. Network needed only for initial dep fetch; runtime offline.

```fish
cd ~/Documents/sement
export PATH="$HOME/.local/bin:$PATH"   # uv user-local install
uv sync --extra dev                    # creates .venv pinned to 3.12 (>=3.12,<3.13)
uv run python -m sement --help
uv run pytest                          # testpaths=tests, pythonpath=src (pyproject)
```

Entry points: `uv run sement ...` (console script `sement = sement.cli:main`) or `uv run python -m sement ...`. Deps: numpy, Pillow, opencv-python-headless, pydantic>=2; dev: pytest.

Verify honest capabilities (no weights installed):

```fish
uv run python -m sement capabilities
# manual, classical-telea, core-color, core-warp = available
# grounding-sam, sd2-inpaint = missing_weights (expected in PoC)
```

# Datasets and provenance (E1 measured — see [results.md](results.md), [final-report.md](../final-report.md))

## Policy

- **Licence-clean only:** CC0, CC-BY (attribution recorded), or self-made/synthetic. No scraped images, no licence-unknown assets, no gated-repo downloads without recorded terms.
- **Images kept out of repo distribution:** benchmark images live outside the repo (local eval dir), never committed. Repo carries only `samples.tsv` metadata + hashes, synthetic generators, and tiny generated fixtures already in tests.
- Each ML weight follows ADR-0001 separately (licence ≠ image licence); record provider licence+SHA-256 for E1/E2 weights (see [final-report.md](../final-report.md) §3.3).
- `rights_note` on project init (`Source.rights_note`) records per-image basis at ingest.

## samples.tsv columns

```
sample_id  kind      source_type   licence     attribution  sha256        width  height  notes
photo-01   photo     cc0           CC0         -            <hex>         ...    ...     single char, shirt target
anime-02   anime     self-made     project     -            <hex>         ...    ...     synthetic generator v1
```

`source_type` ∈ {cc0, cc-by, self-made}; `sha256` of image bytes lets runs be reproduced/audited without redistributing pixels; `notes` records slice role + edge-case tags (occluded, creature, tiny-mask…).

## Synthetic generation

Fixtures in `tests/conftest.py` (grey bg + coloured rect shirt; green limb bar) are the pattern: generated programmatically, zero licence risk, deterministic. Extend same style for benchmark slices where real CC0/CC-BY images are impractical (pixel-art grids, multi-char occlusions). Synthetic-only results must be labelled as such — never presented as real-asset evidence.

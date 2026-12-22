# Environment

Recorded 2026-12-22 (Phase 0).

| Item | Value |
|---|---|
| Machine | Apple M3 Pro, 12 cores, macOS 26.7.3 |
| RAM | 36 GB |
| GPU | No NVIDIA GPU (`nvidia-smi` not found). MPS available. |
| Free disk | 424 GiB of 926 GiB on the data volume |
| Python | 3.12.2 (venv at `.venv/`, built from the anaconda Python) |
| torch | `2.16.0 False True` (version, CUDA, MPS) |

## Setup notes

- sightline was installed editable from the sibling checkout `../sightline` with the `[ollama,openai]` extras.
- `cairocffi` couldn't find libcairo inside the venv. The fix is `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib` (Homebrew cairo 1.18.6), which is now appended to `.venv/bin/activate`. Run `source .venv/bin/activate` before using the tools.
- `pytest tests`: 49 passed.
- Sibling checkouts present: `~/sightline`, `~/buildLang`, `~/Raster-to-Graph`.

## Training implication

This machine has no CUDA GPU, so it's suitable only for data prep, evaluation plumbing and tiny smoke tests. Real VLM training needs a CUDA GPU elsewhere (Phase 5).

## Dataset

CubiCasa5K root: _(filled in during Phase 1)_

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

CubiCasa5K root: `/Users/cimendoz/semantic-floorplans/data/cubicasa5k` (contains `train.txt`, `val.txt`, `test.txt`).

- **Source.** The Kaggle copy `qmarva/cubicasa5k` (uploaded 2024-09-27), downloaded anonymously. Zenodo record 2613548 throttled to about 0.5 MB/s; Kaggle ran at about 8 MB/s.
- **Verified against Zenodo.** The Zenodo zip's catalog was fetched with HTTP range requests. All 17,345 files match it exactly, by size and CRC32: none missing, changed or extra. The plan's MD5 can't be checked, because Kaggle packages its own zip.
- **Kaggle-only extra.** `data/kaggle/cubicasa5k_coco/` holds COCO-format JSON files that aren't part of the original. They're unused.
- **License.** CC BY-NC 4.0 (Kaggle mislabels it CC BY-NC-SA 3.0 IGO). Research use only; cite Kalervo et al. 2019.
- **Splits.** train 4,200, val 400, test 400 (5,000 total). Every listed folder exists with `F1_scaled.png`, `F1_original.png` and `model.svg`, and no sample is in more than one split.
- **Gotchas.** The split files have no newline at the end, so shell `while read` loops skip their last line. Some samples also have `F2_*` images (multi-floor), for example `/high_quality/20149/`.

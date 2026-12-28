# GPU probe on the RTX 3080 (2026-12-28)

Raw output: `reports/gpu_probe/` (`probe_summary.txt`, `probe_results.json`, `probe_log.txt`).

**Setup:** RTX 3080 (10 GB), Ubuntu 24.04, driver 580; torch 2.14.1+cu130, transformers 5.27.1, peft 0.22.0, bitsandbytes 0.51.0, flash-linear-attention 0.6.2. The fast kernels were in use: no slow fallback code ran. LoRA r64 on all language-model projections; vision tower frozen.

| | 4B, 4-bit (QLoRA) | 2B, bf16 (LoRA) |
|---|---|---|
| Memory after loading | 3.5 GB | 4.4 GB |
| Trainable parameters | 122M | 62M |
| Training step, median example (2,553 tokens) | 2.1 s | 1.1 s |
| Training speed | 1,200 tokens/s | 2,340 tokens/s |
| **Projected time for 1 epoch (114M tokens)** | **26 h** | **13.5 h** |
| Peak memory, longest example (6,080 tokens) | 7.4 GB | 6.9 GB |
| Examples that don't fit | none | none |
| Generation speed (256 tokens; first image includes warm-up) | 9–16 tokens/s | 13–26 tokens/s |

## What this means

- **Both fit, with about 2 GB to spare** on the longest example in the dataset. The chunked loss keeps the 248k-word output layer from blowing up memory, so no examples need to be dropped.
- **Training 4B in 4-bit takes about a day per epoch**, much faster than my earlier guess of 3–5 days. In practice, expect **about 28–30 h**. The probe didn't time loading and preparing each image (about 0.1 s per example on the CPU), saving checkpoints or validation-loss checks.
- **The first step of each run takes about 1 minute** while the Triton kernels compile. That's a one-off cost.
- **Generation is the slow part.** At about 16 tokens/s (4B, after warm-up), with answers averaging about 1,400 tokens, grading the 150 test images takes about 3.5–4 h, and the 60 validation images about 1.5 h. Generating several images at once should help, since memory allows it. So during training, checkpoints are picked by validation loss, and generation-based grading is done on the finalists.
- **Both untrained models write our JSON format** at the start of an answer: `{"rooms":[{"id":...`.

## Bugs found and fixed during the probe

- `setup.sh` picked up Ubuntu's built-in Python 3.12, which lacks `Python.h`. Triton needs that header to compile its kernels, and installing it requires sudo. Fixed: setup now always uses uv's own Python, and `check_env.py` checks for the header.
- `probe.py`'s CUDA memory helpers called themselves forever, caused by a find-and-replace when I added the Mac dry-run option. Fixed, with a test of the CUDA path.

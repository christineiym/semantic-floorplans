# Aside: the same models on the Mac and on the 3080

**Question.** The trained and untrained Qwen3.5-4B models were run on two machines: the RTX 3080 (the runs used in the main report) and the M3 Pro Mac (to check that the model works locally). The scores differ. Why, and does it matter?

**Short answer.**
- **The two machines don't run numerically identical models.** The weights are stored at different precision, and the software stacks differ.
- **Greedy decoding turns small numerical differences into different answers.** No answer is word-for-word the same on both machines.
- **The scores differ image by image in both directions, but not by a reliable amount** on the images compared so far.
- **Conclusions are the same on both:** the trained model can do the task, and the untrained model can't.
- **The main report keeps the 3080 runs,** because there both models were run the same way.

Main report: [gpu_4b_results.md](gpu_4b_results.md). Region grade and one-to-one grade as defined there.

## How each machine ran the models

| | RTX 3080 (main report) | M3 Pro Mac |
|---|---|---|
| Trained model | 4-bit base (NF4 quantisation) + trained LoRA adapter applied on top | Adapter merged into the base, stored uncompressed (bf16), converted to MLX |
| Untrained model | 4-bit base (NF4) | Uncompressed (bf16), MLX |
| Software | Hugging Face transformers + PyTorch/CUDA (`transfer/gpu/predict.py`) | mlx-vlm 0.8.6 (`scripts/mlx_predict.py`) |
| Same on both | prompt, image size (1,024 px long side), greedy decoding (temperature 0), 6,500-token limit, grader | |

## Why the results differ

1. **Different weights.** The 3080 runs the model compressed to 4 bits so it fits in 10 GB. The Mac runs it uncompressed. Every internal number is slightly different from the first step.
2. **Different software.** Image preprocessing and arithmetic (operation order, kernels, rounding) differ between transformers/CUDA and MLX, before the compression even matters.
3. **Greedy decoding amplifies small differences.** Each step picks the single most likely next token. When two tokens are close, a tiny difference flips the choice, and the rest of the answer then goes a different way.
   - The longer the answer, the more chances to diverge.
   - So large plans differ most: the trained model's answers on the three large plans compared are only 38–69% textually similar between machines, against 78–89% on small and medium plans.
4. **Cut-offs are knife-edge for the untrained model.** It often rambles, and whether an answer closes its JSON before the 6,500-token limit is close to a coin flip. That's why the Mac's untrained run has 7 cut-off answers on validation and the 3080's has 1.

## Trained model: Mac check (8 validation images)

These 8 images (small, medium and large; both styles) were run on the Mac to check the local setup. They're validation images, so not held out for the trained model; that doesn't matter for a machine-to-machine comparison.

| Metric (mean of 8 images) | Mac | 3080 |
|---|---|---|
| **Region grade** | | |
| Rooms (F1) | 0.89 | 0.92 |
| Room type correct | 67% | 69% |
| Connections (F1) | 0.82 | 0.88 |
| **One-to-one grade** | | |
| Rooms (F1) | 0.85 | 0.86 |
| Room shape overlap (IoU) | 0.89 | 0.88 |
| Room type correct | 68% | 70% |
| Connections (F1) | 0.70 | 0.72 |
| Side direction correct | 97% | 92% |
| **Answers** | | |
| Valid JSON / cut off | 100% / 0 | 100% / 0 |
| Identical answers | 0 of 8 | |
| Mean text similarity between the two answers | 0.72 | |

Per image (region grade, Mac / 3080):

| Val image | Plan | Rooms | Rooms F1 | Connections F1 | Text similarity |
|---|---|---|---|---|---|
| 0 | small, original | 6 | 0.91 / 0.91 | 0.80 / 0.80 | 0.87 |
| 13 | small, clean | 5 | 1.00 / 1.00 | 1.00 / 1.00 | 0.86 |
| 21 | medium, original | 10 | 0.89 / 0.95 | 0.87 / 0.91 | 0.89 |
| 28 | medium, original | 9 | 1.00 / 1.00 | 1.00 / 1.00 | 0.84 |
| 31 | medium, clean | 10 | 0.95 / 0.95 | 0.96 / 0.91 | 0.78 |
| 45 | large, original | 23 | 0.72 / 0.63 | 0.53 / 0.58 | 0.38 |
| 50 | large, clean | 19 | 0.91 / 1.00 | 0.81 / 0.94 | 0.69 |
| 58 | large, clean | 22 | 0.75 / 0.93 | 0.62 / 0.90 | 0.48 |

- **Small and medium plans score the same or nearly the same on both machines.**
- **The differences are on the three large plans.** The Mac is better on one (45) and worse on two (50, 58).
- **Under the region grade, the Mac is lower on connections** on 4 images, higher on 1, the same on 3. With 8 images that can't be told apart from chance.
- **Running the 150 test images on the Mac would settle it** (about 2–4 hours). Not done; say if you want it.

## Untrained model: validation (60 images)

Both runs graded strictly (answers exactly as written), which is how both raw runs were graded; the format-repaired view in the main report exists only for the 3080 run.

| Metric (mean of 60 images) | Mac | 3080 |
|---|---|---|
| Valid answer | 43% | 53% |
| Cut off (scored 0) | 7 (12%) | 1 (2%) |
| **Region grade** | | |
| Rooms (F1) | 0.08 | 0.05 |
| True rooms credited (of 736) | 42 | 24 |
| Room type correct | 22%* | 43%* |
| Connections (F1) | 0.01 | 0.02 |
| Connections that count | 6 | 7 |
| **One-to-one grade** | | |
| Rooms (F1) | 0.07 | 0.03 |
| True rooms matched (of 736) | 28 | 12 |
| Room type correct | 23%* | 45%* |
| Connections (F1) | 0.003 | 0.000 |
| Identical answers | 0 of 60 | |

\* Scored only on the few rooms each run got credit for (a handful of images), so these two numbers rest on very little data.

**The differences are not statistically meaningful.** Paired by image (Wilcoxon signed-rank):

| Metric | Mac better / same / worse | p |
|---|---|---|
| Rooms F1 (region grade) | 17 / 32 / 11 | 0.24 |
| Connections F1 (region grade) | 5 / 49 / 6 | 0.50 |
| Valid answer | 14 / 26 / 20 | 0.30 |

On either machine, the untrained model credits 3–6% of true rooms and almost no connections. The trained model credits 84% of rooms and gets connection F1 0.80 on the test set.

## Untrained model: test (150 images)

**In progress.** The Mac run reached image 45 of 150 at 04:29 on 2026-12-31, at about 1¾ minutes per image, and should finish around 07:30. When it finishes, it will be graded the same way and added here: `python scripts/run_benchmark.py grade --out runs/test --model mac_base`.

## What this means for the results

- **Report numbers carry some run-to-run spread** from the inference setup itself, separate from sampling which images are tested.
  - For the trained model it shows up mostly on large plans: up to about 0.3 in connection F1 on a single image (0.05–0.28 on the three large plans compared).
  - Averages over many images move much less.
- **Comparisons are fair only within one setup.** Both main-report models were run the same way on the 3080 (4-bit, transformers), so the before/after comparison isn't affected.
- **Results from the Mac** (for example, drafts in the correction tool) are of comparable quality on average, but won't match the 3080 answer for any given image.

## Files

- **Trained, Mac:** `runs/val/out_mac_merged.csv` (8 images), graded as `runs/val/graded_mac_merged.csv`; only the 8 answered images are meaningful, the rest are graded as empty. Text similarity per image: `runs/val/check_mac_vs_3080.csv` (from `scripts/check_local_model.py`).
- **Untrained, Mac:** `runs/val/*_mac_base.*`; test in `runs/test/out_mac_base.csv` (in progress).
- **3080:** `runs/{val,test}/*_gpu4b_best.*` and `*_gpu4b_base.*`.
- **Setup:** `scripts/merge_adapter.py` (merge), `.venv-mlx/bin/python -m mlx_vlm.convert` (MLX conversion), `scripts/mlx_predict.py` (Mac inference).

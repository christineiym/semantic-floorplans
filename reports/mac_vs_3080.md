# Aside: the same models on the Mac and on the 3080

**Question.** The trained and untrained Qwen3.5-4B models were run on two machines: the RTX 3080 (the runs used in the main report) and the M3 Pro Mac (to check that the model works locally). The scores differ. Why, and does it matter?

**Short answer (test set, 150 images, held out).**
- **The first Mac version of the trained model was reliably worse.** Region grade: rooms F1 0.86 vs. 0.90, connections F1 0.74 vs. 0.81.
  - The 3080 was better on about 2½ times as many images as the Mac (connections: 73 vs. 29).
  - The gap appeared at every plan size and in both styles, and survived correction for multiple tests (p < 0.005).
- **The cause was how the adapter was merged, and it's fixed.**
  - The adapter was trained on top of the 4-bit base model. The first Mac version merged it into the full-precision base, which the adapter had never seen.
  - A second version first rounds the base to 4-bit and back, exactly as in training, then merges (`merge_adapter.py --match-4bit`).
  - That version scores the same as the 3080: rooms F1 0.898 vs. 0.897, connections 0.803 vs. 0.805. No metric differs significantly.
  - Its answers are 91% textually alike to the 3080's (76% for the first version). It's significantly better than the first version on rooms, types and connections.
- **The 4-bit-matched version is now the one to use on the Mac** (`checkpoints/qwen3.5-4b-floorplan-nf4-mlx`).
- **The untrained model is a little better on the Mac.** Format repaired: rooms F1 0.15 vs. 0.10 (p < 0.001); connections 0.06 vs. 0.05 (not significant). On either machine it remains far from usable.
  - This fits the explanation: with no adapter, the untrained model simply gains from the more precise weights.
- **Conclusions are unchanged:** on both machines, the trained model can do the task and the untrained one can't.
- **The main report keeps the 3080 runs.** There, both models were run the same way, which is also how the trained model was trained.

Main report: [gpu_4b_results.md](gpu_4b_results.md). Region grade (primary) and one-to-one grade (secondary) as defined there.

## How each machine ran the models

| | RTX 3080 (main report) | M3 Pro Mac |
|---|---|---|
| Trained model | 4-bit base (NF4 quantisation) + trained LoRA adapter applied on top, exactly as in training | First version: adapter merged into the uncompressed (bf16) base, converted to MLX.<br>4-bit-matched version: base rounded to NF4 and back (same bitsandbytes settings as training, vision tower included), then the adapter merged; stored as bf16, converted to MLX |
| Untrained model | 4-bit base (NF4) | Uncompressed (bf16), MLX |
| Software | Hugging Face transformers + PyTorch/CUDA (`transfer/gpu/predict.py`) | mlx-vlm 0.8.6 (`scripts/mlx_predict.py`) |
| Same on both | prompt, image size (1,024 px long side), greedy decoding (temperature 0), 6,500-token limit, grader | |

## Why the results differ

1. **Different weights.** The 3080 runs the model compressed to 4 bits so it fits in 10 GB; the Mac runs it uncompressed. Every internal number differs slightly, starting from the first step.
2. **The adapter was fitted to the 4-bit base.** Training (QLoRA) learned the adapter on top of the 4-bit model. Merging it into the uncompressed base gives a model that was never trained as such. This is a known side effect of merging QLoRA adapters.
   - **Confirmed:** merging into a base rounded to 4-bit removes the whole gap (see "4-bit-matched merge" below). This was the main cause.
   - The vision tower was also in 4-bit on the 3080: the training setting meant to keep it uncompressed didn't match its name. The first Mac version had it uncompressed; the 4-bit-matched version rounds it too.
3. **Different software.** Image preprocessing and arithmetic (operation order, kernels, rounding) differ between transformers/CUDA and MLX.
4. **Greedy decoding amplifies small differences.** Each step picks the single most likely next token. When two tokens are close, a tiny difference flips the choice, and the rest of the answer goes a different way.
   - With the first merge, no test answer is word-for-word the same on both machines; with the 4-bit-matched merge, 1 of 150 is.
   - Longer answers diverge more. For the first merge, text similarity to the 3080's answers is 0.83 on small plans, 0.79 on medium plans and 0.65 on large ones. For the 4-bit-matched merge it's 0.95, 0.93 and 0.84.
   - Images whose two answers are less alike tend to differ more in connection score (correlation −0.45).
5. **Cut-offs are knife-edge on large plans.** Whether an answer closes its JSON before the 6,500-token limit can flip either way.
   - Trained model: 6 cut-off answers with the first Mac merge, 1 with the 4-bit-matched merge, 3 on the 3080; all are large plans.
   - Untrained model: 11 on the Mac, 8 on the 3080.

## Trained model, first Mac version: test (150 images)

The adapter merged into the uncompressed base. This is the version the fix below replaces.

| Metric (mean of 150 images) | Mac | 3080 | Mac − 3080 [95% CI] | Mac better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| **Region grade** | | | | | |
| Rooms (F1) | 0.856 | 0.897 | −0.041 [−0.066, −0.017] | 29 / 61 / 60 | 0.004 |
| Room precision | 0.883 | 0.912 | −0.029 [−0.056, −0.007] | 28 / 81 / 41 | 0.15 |
| Room recall | 0.837 | 0.887 | −0.049 [−0.077, −0.025] | 21 / 70 / 59 | 0.001 |
| Room type correct | 72.5% | 76.6% | −4.1 pts [−6.8, −1.6] | 26 / 71 / 45 | 0.009 |
| Connections (F1) | 0.738 | 0.805 | −0.067 [−0.099, −0.036] | 29 / 48 / 73 | < 0.001 |
| True rooms credited (of 1,824) | 1,408 (77%) | 1,527 (84%) | | | |
| **One-to-one grade** | | | | | |
| Rooms (F1) | 0.800 | 0.845 | −0.045 [−0.070, −0.023] | 34 / 49 / 67 | 0.001 |
| Room shape overlap (IoU) | 0.893 | 0.900 | −0.007 [−0.014, −0.000] | 62 / 1 / 80 | 0.27 |
| Room type correct | 74.6% | 78.6% | −4.1 pts [−6.7, −1.5] | 25 / 75 / 42 | 0.03 |
| Connections (F1) | 0.584 | 0.656 | −0.072 [−0.109, −0.035] | 35 / 43 / 72 | 0.003 |
| Door vs. open correct | 98.1% | 97.7% | +0.5 pts | 9 / 123 / 7 | 1.0 |
| Side direction correct | 98.2% | 97.8% | +0.4 pts | 12 / 111 / 15 | 1.0 |
| **Answers** | | | | | |
| Valid JSON | 96% | 98% | | 1 / 145 / 4 | 1.0 |
| Cut off (scored 0) | 6 | 3 | | | |
| Rooms drawn (total) | 1,508 | 1,628 | | | |
| Identical answers | 0 of 150 | | | | |
| Mean text similarity between the two answers | 0.76 | | | | |

CI: cluster bootstrap over plans (each plan appears in both styles). p: Wilcoxon signed-rank (McNemar for valid JSON), Holm-corrected within each grade. Same method as the main report.

By plan size (region grade, Mac / 3080):

| Plans | Rooms F1 | Connections F1 | Connections: Mac better / worse | Text similarity |
|---|---|---|---|---|
| Small (50) | 0.91 / 0.94 | 0.80 / 0.87 | 4 / 16 | 0.83 |
| Medium (50) | 0.92 / 0.94 | 0.83 / 0.87 | 9 / 27 | 0.79 |
| Large (50) | 0.73 / 0.81 | 0.58 / 0.68 | 16 / 30 | 0.65 |
| Clean style (75) | 0.87 / 0.90 | 0.76 / 0.82 | | |
| Original style (75) | 0.84 / 0.89 | 0.71 / 0.79 | | |

What the tables show:
- **The Mac model mainly leaves rooms out.**
  - It draws 120 fewer rooms in total.
  - Room recall drops by 0.05, but precision drops by only 0.03, and the precision drop isn't significant after correction.
  - The rooms it does draw are placed just as well: shape overlap 0.89 vs. 0.90.
  - Door/open and side directions are equally good on both.
- **Fewer rooms means fewer connections.** Connection recall drops more (0.72 vs. 0.79) than precision (0.77 vs. 0.82).
- **Cut-offs explain only part of it.** Leaving out the 7 images cut off on either machine, the Mac is still lower: rooms 0.89 vs. 0.92, connections 0.77 vs. 0.83, both p < 0.002.
- **The gap is largest on large plans** (connections −0.10), but it's present on small plans too (−0.06), where answers are short and cut-offs never happen.

## Trained model, 4-bit-matched merge: test (150 images)

The base is rounded to NF4 and back, with the same bitsandbytes and transformers settings as training, vision tower included. Then the adapter is merged. Built with `scripts/merge_adapter.py --match-4bit`, converted to MLX and run on the Mac exactly like the first version.

| Metric (mean of 150 images) | Mac, 4-bit-matched | 3080 | Mac − 3080 [95% CI] | Mac better / same / worse | p (Holm) | Mac, first version |
|---|---|---|---|---|---|---|
| **Region grade** | | | | | | |
| Rooms (F1) | 0.898 | 0.897 | +0.002 [−0.010, +0.017] | 22 / 104 / 24 | 1.0 | 0.856 |
| Room type correct | 76.0% | 76.5% | −0.5 pts [−1.3, +0.3] | 13 / 115 / 18 | 0.77 | 72.5% |
| Connections (F1) | 0.803 | 0.805 | −0.002 [−0.019, +0.014] | 23 / 102 / 25 | 1.0 | 0.738 |
| True rooms credited (of 1,824) | 1,539 | 1,527 | | | | 1,408 |
| **One-to-one grade** | | | | | | |
| Rooms (F1) | 0.848 | 0.845 | +0.003 [−0.011, +0.019] | 21 / 101 / 28 | 1.0 | 0.800 |
| Room shape overlap (IoU) | 0.899 | 0.900 | −0.001 [−0.005, +0.002] | 63 / 1 / 83 | 1.0 | 0.893 |
| Connections (F1) | 0.651 | 0.656 | −0.005 [−0.022, +0.014] | 20 / 95 / 35 | 1.0 | 0.584 |
| Side direction correct | 98.1% | 97.8% | +0.3 pts | 8 / 130 / 5 | 1.0 | 98.2% |
| **Answers** | | | | | | |
| Valid JSON | 99.3% | 98.0% | | 2 / 148 / 0 | 1.0 | 96.0% |
| Cut off (scored 0) | 1 | 3 | | | | 6 |
| Rooms drawn (total) | 1,679 | 1,628 | | | | 1,508 |
| Identical answers to the 3080's | 1 of 150 | | | | | 0 of 150 |
| Mean text similarity to the 3080's answers | 0.91 | | | | | 0.76 |

By plan size (region grade, rooms F1 / connections F1):

| Plans | Mac, 4-bit-matched | 3080 | Mac, first version |
|---|---|---|---|
| Small (50) | 0.94 / 0.86 | 0.94 / 0.87 | 0.91 / 0.80 |
| Medium (50) | 0.94 / 0.88 | 0.94 / 0.87 | 0.92 / 0.83 |
| Large (50) | 0.82 / 0.67 | 0.81 / 0.68 | 0.73 / 0.58 |

What the tables show:
- **The gap is gone.** The 4-bit-matched merge and the 3080 agree on every metric to within 0.01 or less, at every plan size; no difference is significant.
- **It's clearly better than the first Mac version:** rooms F1 +0.043 [+0.020, +0.069] and connections F1 +0.064 [+0.032, +0.099], both p < 0.01 (Holm). The gain is largest on large plans.
- **The answers are almost the same text as the 3080's** (similarity 0.91). The remaining differences come from the software stack and greedy decoding. They move single images either way (5 of 150 differ by 0.3 or more in connection F1) but cancel out on average.

## Trained model: earlier Mac check (8 validation images)

This was the first local check. Validation images aren't held out for the trained model, which doesn't matter for a machine-to-machine comparison.

| Metric (mean of 8 images) | Mac | 3080 |
|---|---|---|
| Region grade: rooms (F1) | 0.89 | 0.92 |
| Region grade: connections (F1) | 0.82 | 0.88 |
| One-to-one: rooms (F1) | 0.85 | 0.86 |
| One-to-one: connections (F1) | 0.70 | 0.72 |
| Valid JSON / cut off | 100% / 0 | 100% / 0 |
| Mean text similarity | 0.72 | |

The direction (Mac a bit lower) matches the test set. With 8 images it couldn't be told apart from chance; with 150 it can.

## Untrained model: test (150 images)

Format repaired first, as in the main report's before/after comparison: a bare list is wrapped as `{"rooms": [...]}` and flat coordinates are paired up.

| Metric (mean of 150 images) | Mac | 3080 | Mac − 3080 [95% CI] | Mac better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| **Format repaired, region grade** | | | | | |
| Valid answer | 91% | 93% | | 9 / 129 / 12 | 1.0 |
| Rooms (F1) | 0.154 | 0.096 | +0.059 [+0.030, +0.089] | 68 / 50 / 32 | < 0.001 |
| Room type correct* | 33% | 30% | | 10 / 19 / 7 | 1.0 |
| Connections (F1) | 0.064 | 0.046 | +0.018 [−0.003, +0.039] | 41 / 81 / 28 | 0.31 |
| True rooms credited (of 1,824) | 195 (11%) | 112 (6%) | | | |
| **Format repaired, one-to-one grade** | | | | | |
| Rooms (F1) | 0.138 | 0.070 | +0.067 [+0.037, +0.098] | 65 / 54 / 31 | < 0.001 |
| Connections (F1) | 0.019 | 0.008 | +0.011 [+0.002, +0.023] | 18 / 124 / 8 | 0.14 |
| **Strict (answers exactly as written), region grade** | | | | | |
| Valid answer | 55% | 65% | | 32 / 72 / 46 | 0.84 |
| Rooms (F1) | 0.093 | 0.057 | +0.036 [+0.005, +0.070] | 42 / 76 / 32 | 0.48 |
| Connections (F1) | 0.037 | 0.029 | +0.008 [−0.013, +0.031] | 25 / 103 / 22 | 1.0 |
| True rooms credited (of 1,824) | 107 | 69 | | | |
| **Strict, one-to-one grade** | | | | | |
| Rooms (F1) | 0.081 | 0.038 | +0.043 [+0.015, +0.073] | 42 / 82 / 26 | 0.03 |
| Connections (F1) | 0.014 | 0.003 | +0.010 [+0.001, +0.023] | 14 / 132 / 4 | 0.24 |
| **Answers** | | | | | |
| Cut off (scored 0) | 11 | 8 | | | |
| Identical answers | 0 of 150 | | | | |
| Mean text similarity (strict answers) | 0.42 | | | | |

\* Scored only on the few images where both runs got credit for some rooms (36), so this number rests on little data.

What the table shows:
- **Once format is repaired, the untrained model finds more rooms on the Mac.** It credits 195 true rooms against 112, and is better on 68 images against 32.
  - Most of the gain is on small and medium plans: rooms F1 0.24 vs. 0.18 (small), 0.17 vs. 0.06 (medium), 0.06 vs. 0.05 (large).
- **Connections barely move:** a few percent on either machine, and the difference isn't significant.
- **Strictly graded, the Mac writes slightly fewer valid answers** (55% vs. 65%, not significant), so the room gain shrinks and isn't significant either.
- **Either way, it's nowhere near the trained model.** The untrained model credits 6–11% of true rooms; the trained model credits 77% on the Mac and 84% on the 3080.

## Untrained model: validation (60 images)

Strict grading only. No format-repaired version was made for the Mac validation run.

| Metric (mean of 60 images) | Mac | 3080 |
|---|---|---|
| Valid answer | 43% | 53% |
| Cut off (scored 0) | 7 | 1 |
| Region grade: rooms (F1) | 0.08 | 0.05 |
| Region grade: true rooms credited (of 736) | 42 | 24 |
| Region grade: connections (F1) | 0.01 | 0.02 |
| One-to-one: rooms (F1) | 0.07 | 0.03 |

Paired by image (Wilcoxon signed-rank), none of these differences is significant: rooms p = 0.24, connections p = 0.50, valid answer p = 0.30. The test set shows the same direction (Mac slightly ahead on rooms), with enough images to confirm it for format-repaired answers.

## What this means for the results

- **Main report numbers are 3080 numbers.** Both models were run there the same way the trained model was trained, so the before/after comparison is fair and unaffected.
- **Use the 4-bit-matched merge on the Mac.** It behaves like the 3080 model on average, so drafts made locally (for example in the correction tool) are as good as the benchmark says. `tools/annotator/draft.py` now uses it by default.
  - The first Mac version had 0.05 lower room recall (0.84 vs. 0.89) and 0.07 lower connection F1 than the 3080. It's kept for reference (`checkpoints/qwen3.5-4b-floorplan-mlx`, `runs/test/*_mac_merged.*`, copied to `runs/test/backup_mac_merged_bf16/`).
- **The inference setup still adds spread on single images.** Even with matched weights, the answer for a given image can differ between machines. On 5 of 150 test images, the connection F1 differs by 0.3 or more.
- **Compare models only within one setup.** Before the fix, Mac-vs-3080 differences were of the same order as some effects one might want to measure (for example, between two training runs).
- **Lesson for any future adapter:** merge it into a base rounded to 4-bit the same way as in training, not into the full-precision base.

## Files

- **Mac vs. 3080 comparison:** `scripts/compare_machines.py --split test` writes:
  - `reports/machines_test.json` (all paired tests, strata, cut-offs);
  - `runs/test/machines_{trained,untrained_strict,untrained_lenient,trained_nf4,nf4_vs_bf16_merge}.csv` (per image, with text similarity and token counts).
- **Trained, Mac:**
  - 4-bit-matched merge, test: `runs/test/*_mac_merged_nf4.*`; model `checkpoints/qwen3.5-4b-floorplan-nf4` (Hugging Face format) and `-nf4-mlx`;
  - first version, test: `runs/test/*_mac_merged.*` (backup in `runs/test/backup_mac_merged_bf16/`);
  - validation check: `runs/val/out_mac_merged.csv` (8 images; only those are meaningful in `graded_mac_merged.csv`) and `runs/val/check_mac_vs_3080.csv`.
- **Untrained, Mac:** `runs/{val,test}/*_mac_base.*`; format repaired: `runs/test/*_mac_base_lenient.*`.
  - The format-repaired files were made by `scripts/compare_models.py --a mac_merged --b mac_base --split test`. That run also writes `reports/compare_mac_merged_vs_mac_base_test.json`, a trained-vs-untrained comparison within the Mac.
- **3080:** `runs/{val,test}/*_gpu4b_best.*`, `*_gpu4b_base.*`, `*_gpu4b_base_lenient.*`.
- **Setup:** `scripts/merge_adapter.py` (merge; `--match-4bit` for the 4-bit-matched version), `.venv-mlx/bin/python -m mlx_vlm.convert` (MLX conversion), `scripts/mlx_predict.py` (Mac inference).

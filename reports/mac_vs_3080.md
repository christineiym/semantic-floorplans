# Aside: the same models on the Mac and on the 3080

**Question.** The trained and untrained Qwen3.5-4B models were run on two machines: the RTX 3080 (the runs used in the main report) and the M3 Pro Mac (to check that the model works locally). The scores differ. Why, and does it matter?

**Short answer (test set, 150 images, held out).**
- **The trained model is reliably worse on the Mac.** Region grade: rooms F1 0.86 vs. 0.90, connections F1 0.74 vs. 0.81.
  - The 3080 is better on about 2½ times as many images as the Mac (connections: 73 vs. 29).
  - The gap appears at every plan size and in both styles, and it survives correction for multiple tests (p < 0.005).
  - The 8-image validation check had hinted at this, but was too small to tell.
- **The untrained model is a little better on the Mac.** Format repaired: rooms F1 0.15 vs. 0.10 (p < 0.001); connections 0.06 vs. 0.05 (not significant). On either machine it remains far from usable.
- **Likely reason for the trained-model gap: the adapter was trained against the 4-bit base, but the Mac runs it merged into the full-precision base.** The adapter partly learned to correct the 4-bit model's rounding errors, so on a base without those errors its corrections are slightly off. The untrained model has no adapter, so on the Mac it simply gets the more precise weights. This is the most plausible explanation, not a proven one; see [Next step](#next-step-optional) for a free test.
- **Conclusions are unchanged:** on both machines, the trained model can do the task and the untrained one can't.
- **The main report keeps the 3080 runs.** There, both models were run the same way, which is also how the trained model was trained.

Main report: [gpu_4b_results.md](gpu_4b_results.md). Region grade (primary) and one-to-one grade (secondary) as defined there.

## How each machine ran the models

| | RTX 3080 (main report) | M3 Pro Mac |
|---|---|---|
| Trained model | 4-bit base (NF4 quantisation) + trained LoRA adapter applied on top, exactly as in training | Adapter merged into the base, stored uncompressed (bf16), converted to MLX |
| Untrained model | 4-bit base (NF4) | Uncompressed (bf16), MLX |
| Software | Hugging Face transformers + PyTorch/CUDA (`transfer/gpu/predict.py`) | mlx-vlm 0.8.6 (`scripts/mlx_predict.py`) |
| Same on both | prompt, image size (1,024 px long side), greedy decoding (temperature 0), 6,500-token limit, grader | |

## Why the results differ

1. **Different weights.** The 3080 runs the model compressed to 4 bits so it fits in 10 GB; the Mac runs it uncompressed. Every internal number differs slightly, starting from the first step.
2. **The adapter was fitted to the 4-bit base.** Training (QLoRA) learned the adapter on top of the 4-bit model. Merging it into the uncompressed base gives a model that was never trained as such. This is a known side effect of merging QLoRA adapters.
   - It fits the direction of the results: the trained model loses on the Mac, while the untrained model, with no adapter, gains a little from the more precise weights.
3. **Different software.** Image preprocessing and arithmetic (operation order, kernels, rounding) differ between transformers/CUDA and MLX.
4. **Greedy decoding amplifies small differences.** Each step picks the single most likely next token. When two tokens are close, a tiny difference flips the choice, and the rest of the answer goes a different way.
   - No test answer is word-for-word the same on both machines.
   - Longer answers diverge more. For the trained model, text similarity between the two machines' answers is 0.83 on small plans, 0.79 on medium plans and 0.65 on large ones.
   - Images whose two answers are less alike tend to differ more in connection score (correlation −0.45).
5. **Cut-offs are knife-edge on large plans.** Whether an answer closes its JSON before the 6,500-token limit can flip either way.
   - Trained model: 6 cut-off answers on the Mac, 3 on the 3080; all are large plans, 2 cut off on both.
   - Untrained model: 11 on the Mac, 8 on the 3080.

## Trained model: test (150 images)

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
- **A model run on the Mac is a slightly different model.** Expect about 0.04 lower room F1 and 0.07 lower connection F1 on average, mostly from rooms left out, and more on large plans.
  - This matters for drafts made locally, for example in the correction tool: expect a few more missing rooms to add by hand.
- **The inference setup itself adds spread on single images.** With no answers identical, scores differ on most images in both directions. On 21 of 150 test images, the connection F1 differs by 0.3 or more.
- **Compare models only within one setup.** Mac-vs-3080 differences are of the same order as some effects one might want to measure (for example, between two training runs).

## Next step (optional)

**Test the merge explanation for free on the Mac.**
- Round the base weights to 4-bit NF4 and back, then merge the adapter into that base, so the merged model sees the same base it was trained on.
- Convert to MLX and rerun the 150 test images (about 4 hours; this run took 4.0).
- If the gap to the 3080 mostly closes, the merge is the cause, and that merged model should be the one used locally.
- If it doesn't close, the remaining difference comes from the software stack and greedy decoding.

Not started; say if you want it.

## Files

- **Mac vs. 3080 comparison:** `scripts/compare_machines.py --split test` writes:
  - `reports/machines_test.json` (all paired tests, strata, cut-offs);
  - `runs/test/machines_{trained,untrained_strict,untrained_lenient}.csv` (per image, with text similarity and token counts).
- **Trained, Mac:**
  - test: `runs/test/*_mac_merged.*`;
  - validation check: `runs/val/out_mac_merged.csv` (8 images; only those are meaningful in `graded_mac_merged.csv`) and `runs/val/check_mac_vs_3080.csv`.
- **Untrained, Mac:** `runs/{val,test}/*_mac_base.*`; format repaired: `runs/test/*_mac_base_lenient.*`.
  - The format-repaired files were made by `scripts/compare_models.py --a mac_merged --b mac_base --split test`. That run also writes `reports/compare_mac_merged_vs_mac_base_test.json`, a trained-vs-untrained comparison within the Mac.
- **3080:** `runs/{val,test}/*_gpu4b_best.*`, `*_gpu4b_base.*`, `*_gpu4b_base_lenient.*`.
- **Setup:** `scripts/merge_adapter.py` (merge), `.venv-mlx/bin/python -m mlx_vlm.convert` (MLX conversion), `scripts/mlx_predict.py` (Mac inference).

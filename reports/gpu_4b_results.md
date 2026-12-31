# Fine-tuned Qwen3.5-4B: results (Phase 5)

**Status:** trained and graded on 2026-12-30. Visual summary with examples: [gpu_4b_results.html](gpu_4b_results.html). Generate it with `python scripts/make_results_html.py`; the pictures go to `reports/gpu_4b_results/`, which is kept out of git.

**Baseline pending.** The untrained model is still running on the validation set. When its answers are graded, the "before vs. after" section here and in the HTML gets filled in.

## Summary

- **The model learned the task.** On 150 unseen test plans it finds 85% of rooms (F1 0.85) with 90% mean shape overlap. It types 79% of them correctly and recovers about two-thirds of the connections (F1 0.66).
- **It scores almost the same on validation as on test** (room F1 0.87 vs. 0.85), so it isn't memorising the plans it trained on.
- **The connections it does find are almost always described correctly.**
  - Door vs. open: 98% right.
  - Side direction: 98%.
  - Clockwise neighbour order: 99%.
  - The JSON is valid in 98% of answers.
- **Three weak spots:**
  1. **Room types on clean renders.** It gets 62% right there, against 91% on original drawings. When it's wrong it usually still reports high confidence.
  2. **Large plans (14+ rooms).** Room F1 is about 0.78 and connection F1 about 0.55.
  3. **Looping.** 3 of 150 test answers (2%) repeated the same coordinates until they hit the 6,500-token limit, and score zero.

## Training run

| | |
|---|---|
| Model | Qwen3.5-4B, QLoRA (4-bit NF4 base, LoRA r64/α128 on all language-model projections, 122M trainable), vision encoder frozen |
| Data | 41,450 examples, 1 epoch (114M tokens), batch 16 via gradient accumulation, 2,591 steps |
| Optimiser | AdamW, lr 5e-5, 3% warm-up then cosine, gradient clip 1.0 |
| Hardware | 1 × RTX 3080 (10 GB), peak 7.87 GB, ~1,184 tokens/s |
| Wall time | ~30 h of compute (2026-12-28 19:47 to 2026-12-30 10:06, with a gap overnight) |
| Skipped examples | 0 |
| Validation loss | 0.154 at step 200, 0.128 at 600, 0.107 at 2,591 (best = final) |

- **The run was interrupted once.** At step 455 the first session stopped: the machine couldn't be kept awake overnight, which `train.sh` had warned about at start-up. `train.sh` resumed from the step-450 checkpoint using the same data order, so the result is the same as an unbroken run.
- **Training loss** fell from 0.42 to about 0.10 at the end, with no instability.
- **Validation loss was still falling slowly at the end:** 0.1073, then 0.1069, then 0.1068 over the last 400 steps. A second epoch would likely give only a small gain, for another ~27 h.

## Results

Rooms are matched to ground truth by polygon IoU ≥ 0.5 (Hungarian matching); every other metric is computed through that matching. Cut-off answers are graded as empty.

| Metric | Validation (60) | Test (150) |
|---|---|---|
| Valid JSON answer | 100% | 98% |
| Cut off (scored 0) | 0 | 3 (2%) |
| Rooms found: precision / recall / F1 | 0.92 / 0.84 / 0.87 | 0.88 / 0.83 / 0.85 |
| Room shape overlap (mean IoU of matched rooms) | 0.90 | 0.90 |
| Room type correct | 72% | 79% |
| Type confidence calibration (Brier; 0 = perfect) | 0.22 | 0.17 |
| Connections: precision / recall / F1 | 0.71 / 0.65 / 0.67 | 0.68 / 0.64 / 0.66 |
| Door vs. open correct | 97% | 98% |
| Side direction correct (exact) | 96% | 98% |
| Neighbour order correct | 99% | 99% |
| Sides per room, mean abs. error | 0.81 | 0.76 |
| Links listed from both rooms | 99% | 99% |

### By plan size and style (test)

| Difficulty | Style | Room F1 | Shape IoU | Type correct | Connection F1 | Cut off |
|---|---|---|---|---|---|---|
| small | original | 0.85 | 0.89 | 95% | 0.68 | 0 |
| small | clean | 0.87 | 0.92 | 66% | 0.69 | 0 |
| medium | original | 0.90 | 0.89 | 92% | 0.76 | 0 |
| medium | clean | 0.89 | 0.94 | 71% | 0.71 | 0 |
| large | original | 0.78 | 0.84 | 86% | 0.55 | 1 |
| large | clean | 0.77 | 0.93 | 57% | 0.55 | 2 |

- **Finding rooms barely depends on style**, but it drops for large plans.
- **Shapes are tighter on clean renders** (IoU 0.92–0.94 vs. 0.84–0.89). The clean image is drawn from the same SVG as the ground truth, while original scans can sit a few pixels off their annotation.
- **Room types depend heavily on style.** See the next section.

### Room types and confidence

On the test set the model types 91% of rooms correctly on original drawings and 62% on clean renders. The gap holds for every type except outdoor spaces:

| Type | Original | Clean |
|---|---|---|
| bedroom | 98% | 65% |
| bathroom | 94% | 65% |
| kitchen | 90% | 47% |
| storage | 90% | 54% |
| utility | 69% | 28% |
| entry | 94% | 85% |
| outdoor | 100% | 95% |
| room (generic) | 65% | 16% |

**Why the clean renders are harder.** They keep only walls, doors, windows and openings. The original drawings carry room labels (Finnish abbreviations such as MH = bedroom, KPH = bathroom, K = kitchen) plus fixtures and furniture. On a clean render, a kitchen, a bedroom and a generic room can look identical, so some of this gap can't be closed from the image alone.

**The fixable part is confidence.** Wrong answers come with mean confidence 0.84 on clean renders and 0.85 on originals, against 0.98–0.99 for correct answers. So the model rarely says when it's guessing; one exception is that it sometimes falls back to "room" at 0.3.

The most common mistakes on clean renders:
- generic room → bedroom (27)
- bedroom → room (18)
- bathroom → room (13)
- bathroom → storage (13)
- kitchen → bedroom (13)

**Rooms that are "unknown" in ground truth** (CubiCasa "Undefined") aren't scored for type. The model mostly calls them `room`: 145 of 283 matched, at mean confidence 0.67.

### Connections

Connection F1 is the weakest headline number: about a third of the connections are missed or wrong. The examples point to two causes:

1. **A missed room takes all its connections with it.** Connections can only match between matched rooms. Merging a hallway into a neighbouring room (HTML example 5) or skipping a floor (example 4) loses every connection through that room. That's why connection F1 tracks room recall so closely, especially on large plans.
2. **Some doorways are simply not read.** For connections between correctly matched rooms, the kind, direction and order are right 96–99% of the time, so the attributes aren't the problem; detecting the doorway in the first place is.

### Cut-off answers

Three test answers didn't finish: images 105 (large, original, 34 rooms), 127 (large, clean, 28 rooms) and 130 (large, clean, 34 rooms).
- **What happened:** in each, the model got stuck repeating the same few polygon points, for example `[534,620],[534,623],[536,623],[536,620]` over and over, until it hit the 6,500-token limit. The longest finished answer was 3,628 tokens, far below the limit.
- **So these are loops, not answers that were simply too long.** A repetition penalty or a stop on repeated n-grams at inference would likely turn them into usable partial answers, though under our rules a cut-off answer still scores zero.
- **Cost:** they take about 2 points off test room F1 (0.86 without them).
- They're listed in `runs/test/cutoff_gpu4b_best.csv`.

## Before vs. after training

*Pending: the untrained Qwen3.5-4B on the 60 validation images.* The earlier Mac run of the untrained model (`out_mlx_base.csv`) covered only 3 images, so it isn't a usable baseline.

## Possible next steps (not started; each needs your go-ahead)

1. **Fix looping at inference.** Add a repetition penalty or n-gram stop and re-run only the 3 cut-off test images. Costs a few minutes on the 3080; no retraining.
2. **Calibrate confidence on clean renders.** Options include training clean-style rooms toward lower confidence, or calibrating after the fact on validation. This changes what is trained, so I'd ask first.
3. **A second epoch.** ~27 h on the 3080. Validation loss suggests only a small gain.
4. **Paid frontier baselines** (Phase 4) are still blocked until you approve a model and a budget.

## Files

All under `runs/`, which is kept out of git.

- **Raw model output:** `runs/gpu_4b/`, holding the predictions, training log, status and trainer state copied from the 3080.
- **Graded, under `runs/val/` and `runs/test/`:** each file name ends `_gpu4b_best`.
  - `out_*.csv`: raw answers.
  - `graded_*.csv`: per image.
  - `summary_*.csv`: by difficulty and style.
  - `rooms_*.csv`: per room.
  - `cutoff_*.csv`: the cut-off answers (test only).
  - `pred_*/`: predicted graphs as JSON and buildLang.
- **Regrade:** `python scripts/run_benchmark.py grade --out runs/test --model gpu4b_best`.

Data: CubiCasa5K (Kalervo et al., 2019), CC BY-NC 4.0, research use only.

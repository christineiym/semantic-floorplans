# Fine-tuned Qwen3.5-4B: results (Phase 5)

**Status:** trained and graded on 2026-12-30. Visual summary with examples: [gpu_4b_results.html](gpu_4b_results.html). Generate it with `python scripts/make_results_html.py`; the pictures go to `reports/gpu_4b_results/`, which is kept out of git.

**Baseline:** the untrained model was graded on the validation set on 2026-12-30 and on the held-out test set on 2026-12-31; see "Before vs. after training" below. The statistics come from `python scripts/compare_models.py --split test` (and `--split val`), which write `reports/compare_gpu4b_best_vs_gpu4b_base_<split>.json`. The per-image, side-by-side view is in [inspector.html](inspector.html).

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
- **Training is what made this possible.** On the same 150 held-out test images, the untrained model matches only 79 of 1,824 rooms (4.3%; room F1 0.07) and 14 connections (F1 0.008), even after its formatting mistakes are repaired. The trained model finds more rooms on 146 of 150 images and fewer on none (paired Wilcoxon, p < 0.001).

**Held-out scores only (test set, 150 images).** Neither model was trained on these images or tuned with them, so these are the numbers to quote. The untrained answers are **format repaired**: two mechanical fixes before grading (a bare list of rooms is wrapped as `{"rooms": [...]}`, and flat coordinate lists are paired into points). This measures understanding of the plan rather than following the output format; the trained model's answers need no repair.

| Metric | Untrained (format repaired) | Trained |
|---|---|---|
| Valid JSON answer | 93% | 98% |
| Cut off (scored 0) | 8 (5%) | 3 (2%) |
| Rooms found (F1) | 0.07 | 0.85 |
| Room shape overlap (mean IoU of matched rooms) | 0.61† | 0.90 |
| Room type correct | 29%† | 79% |
| Connections (F1) | 0.008 | 0.66 |
| Door vs. open / side direction / neighbour order correct | 60% / 75% / –† | 98% / 98% / 99% |

† The untrained model's overlap, type and connection-detail scores come only from the few rooms (79) and connections (14) it matched, so they aren't comparable to the trained model's.

Graded strictly instead (answers exactly as written), the untrained model has 65% valid answers, room F1 0.04 (43 rooms) and connection F1 0.003 (6 connections); see "Strict grading" under "Before vs. after training".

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

\* **Held out vs. not.**
- **Validation (60 images):** never trained on, but their loss chose which checkpoint to keep. The final step won, so the choice changed nothing in practice. Strictly, they aren't held out for the trained model. The inspector and the HTML mark them "not held out".
- **Test (150 images):** held out. Used for nothing but this final grade.
- **The untrained model** wasn't selected on anything, so every image is held out for it.

Test is the held-out column; validation is shown for reference only.

| Metric | Validation (60, not held out*) | Test (150, held out) |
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

### Where rooms are drawn (test, held out)

Room shape overlap in more detail, over all 1,824 true rooms of the test set. Generated by `python scripts/shape_stats.py --split test --model gpu4b_best`; charts in section 4 of the HTML summary.

- **Found rooms fit closely.** Median IoU 0.95. The median distance between drawn and true walls is 0.18% of the image's long side (about 2 px on a 1,024 px image), and 88% of found rooms are within 1%.
- **The rooms that aren't found are mostly not near-misses.** Only 7% of true rooms have a best overlap of 0.3–0.5, just under the match threshold, so a looser threshold would add few matches.
- **The rooms off by more than 1% are mostly complex shapes.** 64% of them have more than four corners in the ground truth (32% of closer rooms), and the answer has a different number of corners for 59% of them (21%). So the error is more often a simplified outline than a shifted one.

**What happened to each true room.** Every true room the matching didn't pair goes in exactly one category, checked in this order:
- **merged:** an answer room covers ≥ 60% of it and ≥ 60% of another true room.
- **split:** two or more answer rooms each cover ≥ 20% of it.
- **too large:** one answer room covers ≥ 60% of it but is at least 1.5× its size.
- **too small:** an answer room lies ≥ 60% inside it.
- **misplaced:** best IoU 0.2–0.5.
- **missing:** nothing meaningful is drawn there.
- **no answer:** the image's answer was cut off.

| Outcome | Trained | Untrained (format repaired) |
|---|---|---|
| Found (IoU ≥ 0.5) | 1,430 (78.4%) | 79 (4.3%) |
| Merged with a neighbour | 152 (8.3%) | 464 (25.4%) |
| Split into several | 30 (1.6%) | 196 (10.7%) |
| Drawn too large | 20 (1.1%) | 65 (3.6%) |
| Drawn too small | 20 (1.1%) | 71 (3.9%) |
| Misplaced (partial overlap) | 4 (0.2%) | 66 (3.6%) |
| Missing | 72 (3.9%) | 728 (39.9%) |
| No answer (cut off) | 96 (5.3%) | 155 (8.5%) |

**Merging is the trained model's largest single failure,** ahead of the 96 rooms lost to cut-off answers.
- **Scale:** 102 answer rooms each cover two or more true rooms (84 cover 2, 12 cover 3, 5 cover 4, 1 covers 7), giving 171 merged pairs.
- **Half are open-plan spaces.** 83 pairs (49%) are joined in the ground truth by an **open** connection, with no wall between them. The most common are kitchen + dining (13), kitchen + living (10) and dining + living (7). Drawing those as one room is a plausible alternative reading of the plan rather than a plain error.
- **The rest are real mistakes.** 36 pairs are joined by a door and 52 aren't connected; most involve a space annotated as "unknown" or a generic "room".
- **By room type:** dining rooms are merged most often (45%), then kitchens (17%), generic rooms and unknowns (12%), entries (11%) and storage (10%). Bedrooms (3%) and bathrooms (4%) are rarely merged.

**Small rooms are found less often.** True rooms in fifths by size (share of the plan's room area):

| Size fifth | Median share of plan | Found | Merged | Median IoU (found) | Median wall distance (found) |
|---|---|---|---|---|---|
| smallest | 1.4% | 64% | 9% | 0.92 | 0.15% |
| small | 3.1% | 79% | 7% | 0.94 | 0.16% |
| middle | 5.9% | 79% | 10% | 0.95 | 0.19% |
| large | 9.5% | 83% | 8% | 0.96 | 0.18% |
| largest | 17.7% | 87% | 7% | 0.97 | 0.24% |

Merging by size depends on the style: in original drawings the smallest rooms are merged most often (15%); in clean renders, the middle-sized ones (about 10%).

**The untrained model** (format repaired) has essentially nothing drawn on 53% of true rooms (best IoU below 0.1). Its 79 found rooms are 2.5% of the image away from the true walls, about 14× the trained model's distance.

### Credit for alternative representations (region grade)

The official grade pairs rooms one-to-one. So when two true rooms are drawn as one, one of them goes unmatched, and every connection touching it is lost, including those of correctly drawn rooms branching off it. The **region grade** groups rooms by location instead and compares the graphs at that level. It adds to the official grade; the official numbers above are unchanged. Code: `src/floorgraph/regions.py`; run with `python scripts/grade_regions.py`, which writes `runs/<split>/regions_<model>.csv` and `reports/regions_<split>.json`.

**How it works:**
- **Grouping by location.** A true room and an answer room are linked when one covers ≥ 60% of the other, or when the official matching paired them. Each linked group is a region: one-to-one, merge (several true rooms, one answer room), split (one true room, several answer rooms) or complex. A region is kept if its true and answer rooms overlap with IoU ≥ 0.5. Location decides which rooms correspond, so no graph matching is needed; the cost is polynomial.
- **Connections.** Both graphs are merged region by region and compared as sets of region pairs, ignoring door vs. open as the official connection F1 does. A connection *inside* a region is judged by its kind:
  - an open connection between two true rooms drawn as one is excused, since there's no wall to draw;
  - a door hidden inside a merge counts as missed;
  - a door the answer adds inside one true room counts as extra.

  So an answer that draws the whole flat as one room doesn't score well (tested in `tests/test_regions.py`).
- **Rooms.** A true room is credited when it's matched one-to-one or officially, or when it lies in an **open-plan** region. A region is open-plan when its merged true rooms are joined only by open connections, or when the answer joins its split pieces only by open connections. In a merge that also takes in a room behind a door, the open-plan part still counts if the answer room alone covers it with IoU ≥ 0.5.
- **Baseline.** The same pair-set comparison on the official one-to-one matching. The gap between the two is the credit from merges and splits alone.

**Results, test set (held out):**

| Metric | Trained: official | Trained: region grade | Untrained (format repaired): official | Untrained: region grade |
|---|---|---|---|---|
| Rooms (F1) | 0.85 | 0.90 | 0.07 | 0.10 |
| Room type correct | 78% | 77% | 29% | 30% |
| Connections (F1) | 0.66 | 0.80 | 0.008 | 0.05 |
| Connections (F1), one-to-one rooms as pairs (baseline) | 0.66 | | 0.009 | |

- **Trained model, connections:** F1 rises from 0.66 to 0.80 (+0.14, 95% CI [+0.11, +0.18]). It's better on 87 of 150 images, the same on 63, worse on 0 (Wilcoxon, p < 0.001).
- **Trained model, rooms:** F1 rises from 0.85 to 0.90.
- **Trained model's regions:**
  - 1,322 one-to-one;
  - 87 merges (56 open-plan), covering 192 true rooms;
  - 39 splits (23 open);
  - 11 complex.

  Inside merges, 86 open connections were excused and 28 hidden doors counted as missed.
- **Gain by plan type:** small plans gain most (small clean +0.18); medium original plans gain least (+0.10).
- **Room types drop slightly** (78% → 77%). A merged room carries one type, so the other rooms in it are usually typed wrong.
- **The untrained model gains little** (0.009 → 0.05 connection F1):
  - its merged regions hide 193 true doors;
  - only 7 of its 85 merged or tangled regions are open-plan.

  So 112 of 1,824 true rooms are credited, against 79 matched officially. The grade rewards drawing open-plan spaces as one room, not coarse answers.
- **Validation (not held out):** the same picture. Trained connection F1 goes 0.68 → 0.81, rooms 0.87 → 0.91.

**Worked example (test image 7).** The answer drew the open-plan living room, kitchen and hall (three true rooms joined by open connections) as one room, but also took in the bedroom behind a door.
- **Officially:** the big room matches only one true room, so connection F1 is 0.17.
- **Region grade:** the outdoor area, the bathroom and the sauna behind it keep their connections, and the bedroom's hidden door counts as one miss. Connection F1 is 0.89, and 6 of 7 rooms are credited (all but the bedroom).

### Cut-off answers

Three test answers didn't finish: images 105 (large, original, 34 rooms), 127 (large, clean, 28 rooms) and 130 (large, clean, 34 rooms).
- **What happened:** in each, the model got stuck repeating the same few polygon points, for example `[534,620],[534,623],[536,623],[536,620]` over and over, until it hit the 6,500-token limit. The longest finished answer was 3,628 tokens, far below the limit.
- **So these are loops, not answers that were simply too long.** A repetition penalty or a stop on repeated n-grams at inference would likely turn them into usable partial answers, though under our rules a cut-off answer still scores zero.
- **Cost:** they take about 2 points off test room F1 (0.86 without them).
- They're listed in `runs/test/cutoff_gpu4b_best.csv`.

## Before vs. after training

The same Qwen3.5-4B before fine-tuning, with the same prompt, image size and 6,500-token limit. The main comparison is on the **150 held-out test images** (75 plans × 2 styles), which neither model saw or was tuned on. The comparison on the 60 validation images, which aren't held out for the trained model, is kept at the end for reference; it tells the same story.

**The main tables grade the untrained answers after a format repair**, because the question is whether the model understands the plan, not whether it follows the output format. Two mechanical fixes are applied before grading: a bare list of rooms is wrapped as `{"rooms": [...]}`, and polygons written as flat number lists are paired up into `[x, y]` points. Nothing else changes. The trained model's answers need no repair (its 3 cut-off answers still score zero). The strict grade, with every answer graded exactly as written, follows in its own table.

**Training is what made the model able to do the task.** Even with its format repaired, the untrained model writes plausible rooms with sensible types but can't place them:
- It matches 79 of 1,824 true rooms (4.3%), against 1,430 (78%) after training.
- 14 of its 2,541 connections match (the trained model: 1,105 of 1,614).
- For half of the true rooms, its closest room overlaps them by 9% or less.

### Paired comparison on test (format repaired)

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 93% | 98% | +5 pts [+1, +9] | 9 / 139 / 2 | 0.13 (exact McNemar) |
| Room precision | 0.09 | 0.88 | +0.79 [+0.74, +0.83] | 146 / 4 / 0 | < 0.001 |
| Room recall | 0.06 | 0.82 | +0.76 [+0.72, +0.81] | 145 / 5 / 0 | < 0.001 |
| Rooms found (F1) | 0.07 | 0.85 | +0.78 [+0.73, +0.81] | 146 / 4 / 0 | < 0.001 |
| Room shape overlap (IoU), n = 48 | 0.61 | 0.91 | +0.30 [+0.27, +0.33] | 48 / 0 / 0 | < 0.001 |
| Room type correct, n = 41 | 29% | 69% | +41 pts [+27, +54] | 31 / 3 / 7 | < 0.001 |
| Connections (F1) | 0.008 | 0.66 | +0.65 [+0.59, +0.70] | 145 / 5 / 0 | < 0.001 |
| Door vs. open correct, n = 10 | 60% | 99% | +39 pts [+15, +64] | 6 / 4 / 0 | 0.094 |
| Side direction correct, n = 10 | 75% | 99% | +24 pts [+2, +51] | 4 / 6 / 0 | 0.13 |

- **Valid JSON is no longer significantly different** once the format is repaired (93% vs. 98%). The rest of the gap is unchanged: it's about content.
- **The 4 room-F1 ties:** 3 are the trained model's cut-off answers, where both models score zero. The fourth is test image 26, a small plan where both score 0.67.
- **Door vs. open and direction** can only be compared on the 10 images where the untrained model matched any connection; too few for a firm conclusion. Neighbour order can't be compared at all.
- **Effect sizes** (matched-pairs rank-biserial correlation) are 1.00 for every room and connection metric, 0.81 for room type and 0.64 for valid JSON.

**How it was computed:**
- **Pairing:** each image gives one difference, trained minus untrained.
- **Tests:** a two-sided Wilcoxon signed-rank test on per-image scores, and an exact McNemar test for valid JSON (a yes/no outcome).
- **Multiple comparisons:** Holm correction across the tested metrics in each table.
- **Confidence intervals:** a bootstrap of the mean difference, 10,000 resamples. It resamples *plans*, not images, because each plan appears in both styles.
- **Small-n metrics:** shape overlap and room type exist only where a room was matched, so they're compared on the images where both models matched at least one room (48 and 41). Treat them as indicative.

### By plan size and style, test (format repaired; untrained → trained)

| Difficulty | Style | Valid JSON | Room F1 | Connection F1 |
|---|---|---|---|---|
| small | clean | 96% → 100% | 0.14 → 0.87 | 0.01 → 0.69 |
| small | original | 100% → 100% | 0.12 → 0.85 | 0.02 → 0.68 |
| medium | clean | 92% → 100% | 0.05 → 0.89 | 0.01 → 0.71 |
| medium | original | 92% → 100% | 0.04 → 0.90 | 0.00 → 0.76 |
| large | clean | 92% → 92% | 0.04 → 0.77 | 0.00 → 0.55 |
| large | original | 88% → 96% | 0.03 → 0.78 | 0.01 → 0.55 |

### Strict grading on test (answers graded exactly as written)

Without the repair, 67 of 150 untrained answers (45%) fail on format or never finish:

| Untrained answer format | Images |
|---|---|
| Well-formed | 83 |
| Bare list of rooms, without the `{"rooms": ...}` wrapper | 38 |
| Polygons as flat number lists instead of `[x, y]` pairs | 21 |
| Cut off at 6,500 tokens | 8 |

Graded strictly, the untrained model matches 43 of 1,824 rooms (2.4%) and 6 of its 1,445 connections:

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 65% | 98% | +33 pts [+25, +41] | 52 / 96 / 2 | < 0.001 (exact McNemar) |
| Room precision | 0.06 | 0.88 | +0.82 [+0.77, +0.85] | 145 / 4 / 1 | < 0.001 |
| Room recall | 0.03 | 0.82 | +0.79 [+0.75, +0.83] | 147 / 3 / 0 | < 0.001 |
| Rooms found (F1) | 0.04 | 0.85 | +0.81 [+0.77, +0.84] | 147 / 3 / 0 | < 0.001 |
| Room shape overlap (IoU), n = 31 | 0.60 | 0.92 | +0.32 [+0.29, +0.35] | 31 / 0 / 0 | < 0.001 |
| Room type correct, n = 26 | 33% | 68% | +36 pts [+17, +53] | 18 / 3 / 5 | 0.005 |
| Connections (F1) | 0.003 | 0.66 | +0.65 [+0.59, +0.71] | 145 / 5 / 0 | < 0.001 |
| Door vs. open correct, n = 5 | 50% | 100% | +50 pts [+10, +90] | 3 / 2 / 0 | 0.50 |
| Side direction correct, n = 5 | 60% | 99% | +39 pts [+0, +79] | 2 / 3 / 0 | 0.50 |

Strictly graded by size and style (untrained → trained):

| Difficulty | Style | Valid JSON | Room F1 | Connection F1 |
|---|---|---|---|---|
| small | clean | 56% → 100% | 0.06 → 0.87 | 0.00 → 0.69 |
| small | original | 84% → 100% | 0.07 → 0.85 | 0.01 → 0.68 |
| medium | clean | 64% → 100% | 0.04 → 0.89 | 0.01 → 0.71 |
| medium | original | 60% → 100% | 0.03 → 0.90 | 0.00 → 0.76 |
| large | clean | 80% → 92% | 0.03 → 0.77 | 0.00 → 0.55 |
| large | original | 44% → 96% | 0.02 → 0.78 | 0.00 → 0.55 |

### For reference: validation (not held out*)

On the 60 validation images, validation loss chose the trained model's checkpoint (the final step won, so the choice changed nothing), which is why test above is the main comparison.

**Format repaired:** the untrained model matches 32 of 736 rooms (4.3%) against 613 (83%) after training, and 7 of its 1,005 connections.

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 95% | 100% | +5 pts [+0, +12] | 3 / 57 / 0 | 0.50 (exact McNemar) |
| Room precision | 0.09 | 0.91 | +0.82 [+0.79, +0.85] | 60 / 0 / 0 | < 0.001 |
| Room recall | 0.06 | 0.84 | +0.78 [+0.74, +0.82] | 60 / 0 / 0 | < 0.001 |
| Rooms found (F1) | 0.07 | 0.87 | +0.80 [+0.77, +0.83] | 60 / 0 / 0 | < 0.001 |
| Room shape overlap (IoU), n = 24 | 0.60 | 0.91 | +0.31 [+0.28, +0.34] | 24 / 0 / 0 | < 0.001 |
| Room type correct, n = 24 | 28% | 75% | +46 pts [+29, +62] | 18 / 4 / 2 | 0.001 |
| Connections (F1) | 0.007 | 0.67 | +0.67 [+0.59, +0.74] | 59 / 1 / 0 | < 0.001 |

| Difficulty | Style | Valid JSON | Room F1 | Connection F1 |
|---|---|---|---|---|
| small | clean | 90% → 100% | 0.06 → 0.88 | 0.00 → 0.66 |
| small | original | 100% → 100% | 0.15 → 0.93 | 0.00 → 0.80 |
| medium | clean | 100% → 100% | 0.09 → 0.85 | 0.02 → 0.66 |
| medium | original | 90% → 100% | 0.07 → 0.87 | 0.01 → 0.73 |
| large | clean | 90% → 100% | 0.01 → 0.87 | 0.00 → 0.65 |
| large | original | 100% → 100% | 0.05 → 0.83 | 0.01 → 0.53 |

**Strict:** untrained answer formats were 27 well-formed, 22 bare lists, 8 flat polygons, 2 invalid JSON, 1 cut off. It matches 12 of 736 rooms (1.6%), and none of its 496 connections.

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 53% | 100% | +47 pts [+35, +58] | 28 / 32 / 0 | < 0.001 (exact McNemar) |
| Room precision | 0.06 | 0.91 | +0.86 [+0.81, +0.90] | 59 / 0 / 1 | < 0.001 |
| Room recall | 0.03 | 0.84 | +0.82 [+0.78, +0.86] | 60 / 0 / 0 | < 0.001 |
| Rooms found (F1) | 0.03 | 0.87 | +0.84 [+0.81, +0.87] | 60 / 0 / 0 | < 0.001 |
| Room shape overlap (IoU), n = 11 | 0.59 | 0.90 | +0.32 [+0.26, +0.36] | 11 / 0 / 0 | 0.002 |
| Room type correct, n = 11 | 45% | 88% | +42 pts [+12, +72] | 6 / 4 / 1 | 0.031 |
| Connections (F1) | 0.00 | 0.67 | +0.67 [+0.60, +0.74] | 59 / 1 / 0 | < 0.001 |

| Difficulty | Style | Valid JSON | Room F1 | Connection F1 |
|---|---|---|---|---|
| small | clean | 30% → 100% | 0.00 → 0.88 | 0.00 → 0.66 |
| small | original | 70% → 100% | 0.11 → 0.93 | 0.00 → 0.80 |
| medium | clean | 50% → 100% | 0.02 → 0.85 | 0.00 → 0.66 |
| medium | original | 70% → 100% | 0.04 → 0.87 | 0.00 → 0.73 |
| large | clean | 70% → 100% | 0.01 → 0.87 | 0.00 → 0.65 |
| large | original | 30% → 100% | 0.01 → 0.83 | 0.00 → 0.53 |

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
- **Untrained model:** `runs/val/*_gpu4b_base.*` and `runs/test/*_gpu4b_base.*`, plus the format-repaired re-grades `*_gpu4b_base_lenient.*` in both. Raw 3080 output: `runs/gpu_4b/preds/val_base.csv`, `test_base.csv`.
- **Regrade:** `python scripts/run_benchmark.py grade --out runs/test --model gpu4b_best`.
- **Region grade:** `runs/<split>/regions_<model>.csv` (per image) and `reports/regions_<split>.json` (means, totals, paired tests), from `python scripts/grade_regions.py`.
- **Room-shape statistics:** `runs/test/shapes_<model>.csv` (one row per true room; rebuilt automatically by the HTML generator).
- **Rebuild the pages:** `python scripts/compare_models.py --split val && python scripts/compare_models.py --split test && python scripts/grade_regions.py && python scripts/make_results_html.py && python scripts/make_inspector_html.py`.

Data: CubiCasa5K (Kalervo et al., 2019), CC BY-NC 4.0, research use only.

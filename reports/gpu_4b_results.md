# Fine-tuned Qwen3.5-4B: results (Phase 5)

**Status:** trained and graded on 2026-12-30. Visual summary with examples: [gpu_4b_results.html](gpu_4b_results.html). Generate it with `python scripts/make_results_html.py`; the pictures go to `reports/gpu_4b_results/`, which is kept out of git.

**Baseline:** the untrained model was graded on the validation set on 2026-12-30 and on the held-out test set on 2026-12-31; see "Before vs. after training" below. The statistics come from `python scripts/compare_models.py --split test` (and `--split val`), which write `reports/compare_gpu4b_best_vs_gpu4b_base_<split>.json`. The per-image, side-by-side view is in [inspector.html](inspector.html).

**Grading:** all headline numbers use the **region grade** (see "How answers are graded"). The stricter one-to-one grade is shown in a secondary table under each one.

## Summary

- **The model learned the task.** On 150 unseen test plans, under the region grade, it finds 89% of rooms (F1 0.90), types 77% of them correctly and recovers 79% of the connections (F1 0.80). Its rooms overlap their true outlines closely (mean IoU 0.90).
- **Under the stricter one-to-one grade** the same answers score room F1 0.85 and connection F1 0.66. The difference is mostly open-plan spaces (kitchen + dining, entry + kitchen) drawn as one room, which the one-to-one grade punishes twice: once for the room, and again for every connection touching it.
- **It scores almost the same on validation as on test** (room F1 0.91 vs. 0.90; connection F1 0.81 vs. 0.80), so it isn't memorising the plans it trained on.
- **The connections it does find are almost always described correctly** (one-to-one): door vs. open 98% right, side direction 98%, clockwise neighbour order 99%. The JSON is valid in 98% of answers.
- **It puts connections on the right wall (N/E/S/W) 98.2% of the time** (see "Connection directions"), and it reads the doors, not just where rooms sit. It doesn't learn where along the wall a door is, because the training answers don't say.
- **Three weak spots:**
  1. **Room types on clean renders.** It gets 62% right there, against 91% on original drawings. When it's wrong it usually still reports high confidence.
  2. **Large plans (14+ rooms).** Room F1 is about 0.81 and connection F1 about 0.68.
  3. **Looping.** 3 of 150 test answers (2%) repeated the same coordinates until they hit the 6,500-token limit, and score zero.
- **A frontier model doesn't match it yet** (see "A frontier model for comparison"). On 15 test images spread over plan complexity, GPT-5.5 scores room F1 0.66 and connection F1 0.52, against the trained model's 0.87 and 0.80, though its format is perfect. Cost: $3.18 for the 15.
- **Splitting a plan by hallway helps** (see "Corridors first"). With the true corridors as step 1, on 10 test plans with corridors, rooms F1 rose to 0.91 and connections F1 to 0.78, from 0.80 and 0.61 for the whole plan. The other rooms improve too, not just the corridors given away.
- **Cutting plans into tiles doesn't help on CubiCasa-sized plans** (see "Crop test"). On 10 test plans, the whole plan scores room F1 0.81 and connection F1 0.70, against 0.73 and 0.57 for the best grid (2×2). Room types suffer most on tiles. Tiles only rescue a plan too big for one answer.
- **Training is what made this possible.** On the same 150 held-out test images, the untrained model gets credit for only 112 of 1,824 rooms (6.1%; room F1 0.10) and connection F1 0.05, even after its formatting mistakes are repaired. The trained model finds more rooms on 145 of 150 images and fewer on 1, and more connections on 146 and fewer on none (paired Wilcoxon, p < 0.001).

**Held-out scores (test set, 150 images, region grade).** Neither model was trained on these images or tuned with them, so these are the numbers to quote. The untrained answers are **format repaired**: two mechanical fixes before grading (a bare list of rooms is wrapped as `{"rooms": [...]}`, and flat coordinate lists are paired into points). This measures understanding of the plan rather than following the output format; the trained model's answers need no repair.

| Metric | Untrained (format repaired) | Trained |
|---|---|---|
| Rooms found: precision / recall / F1 | 0.11 / 0.09 / 0.10 | 0.91 / 0.89 / 0.90 |
| Room type correct | 30%† | 77% |
| Connections: precision / recall / F1 | 0.05 / 0.05 / 0.05 | 0.82 / 0.79 / 0.80 |
| Valid JSON answer | 93% | 98% |
| Cut off (scored 0) | 5% | 2% |

**Secondary: the one-to-one grade** on the same answers:

| Metric (one-to-one) | Untrained (format repaired) | Trained |
|---|---|---|
| Rooms found (F1) | 0.07 | 0.85 |
| Room shape overlap (mean IoU of matched rooms) | 0.61† | 0.90 |
| Room type correct | 29%† | 78% |
| Connections (F1) | 0.008 | 0.66 |
| Door vs. open / side direction / neighbour order correct | 60% / 75% / –† | 98% / 98% / 99% |

† The untrained model's type, overlap and connection-detail scores come only from the few rooms and connections it got credit for, so they aren't comparable to the trained model's.

Graded strictly instead (answers exactly as written), the untrained model has 65% valid answers, region-grade room F1 0.06 and connection F1 0.03; see "Strict grading" under "Before vs. after training".

## How answers are graded

**The region grade (primary).** It asks whether the answer describes the same spaces and the same connections as the ground truth, while accepting one reasonable difference of representation: two spaces with no wall between them may be drawn as one room, or one room as two pieces. Rooms are put in correspondence by *where they are drawn*, so no graph matching is needed. Code: `src/floorgraph/regions.py`; the grader writes it into every `graded_*.csv` (`region_*` columns), next to the one-to-one metrics.

**What counts and what doesn't:**

| What the answer does | Rooms | Connections |
|---|---|---|
| Draws a room where the true room is (overlap IoU ≥ 0.5) | credited | its connections count |
| Draws two rooms that are **open** to each other as one room (kitchen + dining) | both credited | the open connection between them is excused; their connections to other rooms count as the drawn room's |
| Draws one room as two pieces joined by an open connection | credited | the open link between the pieces is excused |
| Absorbs a room into its neighbour across a **door or wall** | the absorbed room is not credited | the hidden door counts as missed; the absorbed room's other connections count as the drawn room's |
| Puts a door between two pieces of one true room | – | the door counts as an extra (wrong) connection |
| Draws the whole flat as one room | no credit, unless an open-plan part alone matches the drawn room | every hidden door counts as missed |
| Leaves a room out, or draws it in the wrong place | not credited | its connections are missed |
| Names a room's type | right if it matches the true room's type; a room drawn over two true rooms carries one type, so at most one can be right. "Unknown" true rooms aren't scored. | |

**Exact rules:**
- **Grouping.** A true room and an answer room are linked when either covers ≥ 60% of the other, or when the one-to-one matching paired them. Each linked group is a region: one-to-one, merge, split or complex. A region is kept only if its true rooms and its answer rooms overlap with IoU ≥ 0.5.
- **Connections.** Both graphs are contracted region by region and compared as sets of region pairs; door vs. open is ignored here, as in the one-to-one connection F1. A connection inside a region is excused if it's open, and counts (as missed or extra) if it's a door.
- **Rooms.** A region is *open-plan* if its true rooms are joined to each other only by open connections, and the answer joins its pieces only by open connections.
  - Credited: rooms in one-to-one and open-plan regions, plus one-to-one matches.
  - In a merge that isn't open-plan as a whole, an open-plan group of its true rooms is still credited if the drawn room alone overlaps that group with IoU ≥ 0.5.

**Worked example: an open-plan merge that counts (test image 95).** A medium clean plan with 9 rooms. The entry and the kitchen are open to each other, and the trained model drew them as one room.
- **One-to-one:** only one of the two can be paired with that room. The other counts as missed, and so does every connection touching it: room F1 0.94, connection F1 0.63.
- **Region grade:** the open space is one region, every true connection counts and the answer adds no wrong ones: room F1 1.00, connection F1 1.00.

| True connection | Kind | Region grade | One-to-one |
|---|---|---|---|
| living ↔ outdoor | door | ✓ counts | ✓ |
| bedroom ↔ living | open | ✓ counts | ✓ |
| bedroom ↔ storage | door | ✓ counts | ✓ |
| kitchen ↔ living | open | ✓ counts | ✓ |
| entry (1) ↔ living | open | ✓ counts | ✗ |
| bathroom ↔ entry (1) | door | ✓ counts | ✗ |
| bathroom ↔ unknown | door | ✓ counts | ✓ |
| entry (1) ↔ kitchen | open | excused (open, inside one drawn room) | ✗ |
| entry (1) ↔ entry (2) | door | ✓ counts | ✗ |
| entry (2) ↔ outside | door | ✓ counts | ✓ |

**Counter-example: a merge that partly counts (test image 7).** The answer drew the open-plan living room, kitchen and hall as one room, which counts. But it also took in the bedroom behind a door, which doesn't: the bedroom isn't credited and its door counts as missed. Everything else keeps its credit:

| | Region grade | One-to-one |
|---|---|---|
| Room F1 | 0.92 | 0.55 |
| Connection F1 | 0.89 | 0.17 |

The HTML summary shows both examples as pictures, colour-coded by what counts.

**The one-to-one grade (secondary).** Each true room is paired with at most one answer room (Hungarian matching, IoU ≥ 0.5), and everything else is scored through that matching. It's stricter about merged rooms. It's also the only source of shape overlap, door vs. open, side direction and neighbour order, which need a single answer room per true room.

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

Region grade unless marked otherwise. Cut-off answers are graded as empty.

\* **Held out vs. not.**
- **Validation (60 images):** never trained on, but their loss chose which checkpoint to keep. The final step won, so the choice changed nothing in practice. Strictly, they aren't held out for the trained model. The inspector and the HTML mark them "not held out".
- **Test (150 images):** held out. Used for nothing but this final grade.
- **The untrained model** wasn't selected on anything, so every image is held out for it.

Test is the held-out column; validation is shown for reference only.

| Metric | Validation (60, not held out*) | Test (150, held out) |
|---|---|---|
| **Region grade** | | |
| Rooms found: precision / recall / F1 | 0.94 / 0.89 / 0.91 | 0.91 / 0.89 / 0.90 |
| Room type correct | 71% | 77% |
| Connections: precision / recall / F1 | 0.83 / 0.79 / 0.81 | 0.82 / 0.79 / 0.80 |
| Valid JSON answer | 100% | 98% |
| Cut off (scored 0) | 0 | 3 (2%) |

**Secondary: one-to-one grade.**

| Metric (one-to-one) | Validation (60, not held out*) | Test (150, held out) |
|---|---|---|
| Rooms found: precision / recall / F1 | 0.91 / 0.84 / 0.87 | 0.88 / 0.82 / 0.85 |
| Room shape overlap (mean IoU of matched rooms) | 0.90 | 0.90 |
| Room type correct | 72% | 78% |
| Type confidence calibration (Brier; 0 = perfect) | 0.22 | 0.17 |
| Connections: precision / recall / F1 | 0.71 / 0.65 / 0.67 | 0.68 / 0.64 / 0.66 |
| Door vs. open correct | 97% | 98% |
| Side direction correct (exact) | 96% | 98% |
| Neighbour order correct | 99% | 99% |
| Sides per room, mean abs. error | 0.81 | 0.75 |
| Links listed from both rooms | 99% | 99% |

### By plan size and style (test)

| Difficulty | Style | Room F1 | Type correct | Connection F1 | One-to-one room F1 | One-to-one connection F1 | Shape IoU | Cut off |
|---|---|---|---|---|---|---|---|---|
| small | original | 0.94 | 92% | 0.86 | 0.85 | 0.68 | 0.89 | 0 |
| small | clean | 0.95 | 63% | 0.88 | 0.87 | 0.69 | 0.91 | 0 |
| medium | original | 0.92 | 91% | 0.86 | 0.90 | 0.76 | 0.89 | 0 |
| medium | clean | 0.95 | 69% | 0.88 | 0.89 | 0.71 | 0.94 | 0 |
| large | original | 0.81 | 86% | 0.66 | 0.78 | 0.55 | 0.84 | 1 |
| large | clean | 0.82 | 56% | 0.70 | 0.77 | 0.55 | 0.93 | 2 |

- **Finding rooms barely depends on style**, but it drops for large plans.
- **The region grade adds most for small plans** (connection F1 +0.16 to +0.18 over one-to-one, counted as room pairs) and least for medium original plans (+0.10); large plans gain +0.11 to +0.14.
- **Shapes are tighter on clean renders** (IoU 0.92–0.94 vs. 0.84–0.89). The clean image is drawn from the same SVG as the ground truth, while original scans can sit a few pixels off their annotation.
- **Room types depend heavily on style.** See the next section.

### Room types and confidence

This part uses the rooms matched one-to-one, so each type is compared with exactly one true room. On the test set the model types 91% of rooms correctly on original drawings and 62% on clean renders. The gap holds for every type except outdoor spaces:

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

Connection F1 is the weakest headline number: about a fifth of the connections are missed or wrong under the region grade, a third under one-to-one. The examples point to two causes:

1. **A missed room takes all its connections with it.** Under one-to-one matching, connections can only match between matched rooms, so merging a hallway into a neighbouring room (HTML example 5) loses every connection through that room. The region grade gives that credit back when the merge is open-plan; skipping a floor (example 4) still loses everything on it.
2. **Some doorways are simply not read.** For connections between correctly matched rooms, the kind, direction and order are right 96–99% of the time, so the attributes aren't the problem; detecting the doorway in the first place is.

### Where rooms are drawn (test, held out)

Room shape overlap in more detail, over all 1,824 true rooms of the test set. Generated by `python scripts/shape_stats.py --split test --model gpu4b_best`; charts in section 5 of the HTML summary. This part looks at rooms one by one, so it uses the one-to-one matching; its "merged" category is what the region grade partly forgives.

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

### Cut-off answers

Three test answers didn't finish: images 105 (large, original, 34 rooms), 127 (large, clean, 28 rooms) and 130 (large, clean, 34 rooms).
- **What happened:** in each, the model got stuck repeating the same few polygon points, for example `[534,620],[534,623],[536,623],[536,620]` over and over, until it hit the 6,500-token limit. The longest finished answer was 3,628 tokens, far below the limit.
- **So these are loops, not answers that were simply too long.** A repetition penalty or a stop on repeated n-grams at inference would likely turn them into usable partial answers, though under our rules a cut-off answer still scores zero.
- **Cost:** they take about 2 points off test room F1 (0.86 without them).
- They're listed in `runs/test/cutoff_gpu4b_best.csv`.

## Connection directions

Every connection sits in a wall of each room it joins, and each wall has a compass direction (north is up on the plan). This is what buildLang's sides encode, and what a route description needs ("the door on the south wall").

**Where the true direction comes from.** The ground truth is built from CubiCasa's door annotations:
- Each door is a rectangle in a wall. The parser finds the rooms on its two faces and puts the link on the side of each room that contains the door.
- Open connections (no door) go on the shared wall.
- So each true link carries the direction of the wall its doorway is in.

**How it's scored:** the same way as "side direction correct" above.
- Only rooms matched one-to-one (IoU ≥ 0.5) count, and only neighbours that appear exactly once around the room in both answer and ground truth. Pairs joined by two doors are skipped, and the outside counts as a neighbour.
- Each end of a connection is scored separately.
- On the test set that covers 2,085 connection ends in 144 images: about 57% of the 3,656 true connection ends. The rest belong to rooms not matched one-to-one, or to pairs joined by two doors.
- The region grade doesn't score directions: a merged room has no single wall for a link.

**Results (test, held out):**

| | Connection ends | Right wall | 95% CI |
|---|---|---|---|
| **All** | 2,085 | **98.2%** | 97.3–99.1% |
| Within 45° | | 98.9% | |
| Between rooms, door | 1,616 | 98.7% | 97.8–99.5% |
| Between rooms, open (no door) | 397 | 96.0% | 92.8–98.5% |
| To the outside, door | 71 | 100% | |
| Small / medium / large plans | 400 / 771 / 914 | 98.5% / 98.8% / 97.6% | |
| Original / clean style | 1,060 / 1,025 | 97.6% / 98.8% | |

CI: cluster bootstrap over plans. On the 60 validation images (not held out) it's 97.5% of 870. The untrained model, format repaired, has only 25 scorable connection ends on test (it rarely matches rooms), of which 80% are right; too few to compare.

By true direction: north 98.7% (522), east 98.9% (463), south 98.6% (574), west 98.5% (464). Diagonal walls are rare (62 ends) and harder: 79–92%.

Confusion (rows: true; columns: the model's; diagonal walls omitted, 62 ends):

| True \ answer | N | E | S | W |
|---|---|---|---|---|
| N | **515** | 4 | · | 2 |
| E | 1 | **458** | 4 | · |
| S | · | 2 | **566** | 4 |
| W | 4 | 1 | 1 | **457** |

What the tables show:
- **When the model finds a connection, it almost always puts it on the right wall.**
- **Misses:** 22 are 90° off, 14 are 45° off (all on a diagonal wall) and 1 is 180° off.
- **Misses come in pairs.** Of the 36 wrong ends whose other end is also scored, 34 have both ends wrong: they move together to another wall the two rooms share. The model puts the doorway on the wrong shared wall, rather than contradicting itself.
- **Open connections are harder** (96.0% vs. 98.7% for doors). With no door drawn, the opening can span more than one wall.
- **It reads doors, not just room positions.**
  - Guessing the direction from where the neighbour's centre lies, using the true outlines, is right 91.1% of the time on the same 1,951 room-to-room connection ends; the model is right 98.6%.
  - The model is right on 168 where that guess is wrong, and wrong on 21 where it's right (exact McNemar, p < 0.001).
- **Its connections are consistent:** where a connection is listed on both rooms, the two walls face each other (north–south, east–west) in 99.4% of the model's connections (1,433), and in 100% of the true ones.

**What the model doesn't learn: where along the wall the door is.**
- The training answers say which wall each connection is on, and in which order connections come along a room's walls (neighbour order, 99% right).
- They don't say where along the wall the door is, how wide it is or which way it swings, although CubiCasa draws every door.
- So the model locates doors only to the wall. Distances measured through doorways, or a door's exact position for navigation, would need door positions in the answer format and a new training run.

Files: `scripts/direction_stats.py --split test --model gpu4b_best` writes `runs/test/directions_gpu4b_best.csv` (one row per connection end) and `reports/directions_test_gpu4b_best.json`.

## Before vs. after training

The same Qwen3.5-4B before fine-tuning, with the same prompt, image size and 6,500-token limit. The main comparison is on the **150 held-out test images** (75 plans × 2 styles), which neither model saw or was tuned on. The validation comparison is at the end for reference; it tells the same story.

**Grading.** The main tables use the region grade, with the untrained answers **format repaired**: two mechanical fixes before grading (a bare list of rooms is wrapped as `{"rooms": [...]}`, and flat coordinate lists are paired into `[x, y]` points). The question is whether the model understands the plan, not whether it follows the output format. The trained model's answers need no repair (its 3 cut-off answers still score zero). Each region-grade table is followed by its one-to-one counterpart, and the strict grade (answers exactly as written) comes last.

**Training is what made the model able to do the task.** Even with its format repaired, the untrained model writes plausible rooms with sensible types but can't place them:
- It gets credit for 112 of 1,824 true rooms (6.1%), against 1,527 (84%) after training.
- 48 of its 1,638 connections count as right (the trained model: 1,265 of 1,547).
- For half of the true rooms, its closest room overlaps them by 9% or less.

### Paired comparison on test (region grade, format repaired)

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 93% | 98% | +5 pts [+1, +9] | 9 / 139 / 2 | 0.065 (exact McNemar) |
| Room precision | 0.11 | 0.91 | +0.80 [+0.75, +0.84] | 145 / 4 / 1 | < 0.001 |
| Room recall | 0.09 | 0.89 | +0.80 [+0.75, +0.84] | 143 / 7 / 0 | < 0.001 |
| Rooms found (F1) | 0.10 | 0.90 | +0.80 [+0.75, +0.84] | 145 / 4 / 1 | < 0.001 |
| Room type correct, n = 49 | 30% | 67% | +37 pts [+26, +47] | 37 / 4 / 8 | < 0.001 |
| Connection precision | 0.05 | 0.82 | +0.77 [+0.72, +0.82] | 144 / 4 / 2 | < 0.001 |
| Connection recall | 0.05 | 0.79 | +0.74 [+0.70, +0.79] | 145 / 5 / 0 | < 0.001 |
| Connections (F1) | 0.05 | 0.80 | +0.76 [+0.71, +0.80] | 146 / 4 / 0 | < 0.001 |

- **Valid JSON is not significantly different** once the format is repaired (93% vs. 98%). The rest of the gap is about content.
- **One image goes the other way on rooms:** the untrained model gets more room credit than the trained model there. On connections the trained model is never worse.
- **Room type** is compared on the 49 images where both models got credit for a room with a known type; treat it as indicative.

**How it was computed:**
- **Pairing:** each image gives one difference, trained minus untrained.
- **Tests:** a two-sided Wilcoxon signed-rank test on per-image scores, and an exact McNemar test for valid JSON (a yes/no outcome).
- **Multiple comparisons:** Holm correction across the tested metrics in each table.
- **Confidence intervals:** a bootstrap of the mean difference, 10,000 resamples. It resamples *plans*, not images, because each plan appears in both styles.

**By plan size and style, test (region grade, format repaired; untrained → trained):**

| Difficulty | Style | Valid JSON | Room F1 | Connection F1 |
|---|---|---|---|---|
| small | clean | 96% → 100% | 0.18 → 0.95 | 0.11 → 0.88 |
| small | original | 100% → 100% | 0.18 → 0.94 | 0.08 → 0.86 |
| medium | clean | 92% → 100% | 0.06 → 0.95 | 0.02 → 0.88 |
| medium | original | 92% → 100% | 0.05 → 0.92 | 0.03 → 0.86 |
| large | clean | 92% → 92% | 0.07 → 0.82 | 0.02 → 0.70 |
| large | original | 88% → 96% | 0.03 → 0.81 | 0.02 → 0.66 |

### Secondary: one-to-one grade on test (format repaired)

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 93% | 98% | +5 pts [+1, +9] | 9 / 139 / 2 | 0.131 (exact McNemar) |
| Room precision | 0.09 | 0.88 | +0.79 [+0.74, +0.83] | 146 / 4 / 0 | < 0.001 |
| Room recall | 0.06 | 0.82 | +0.76 [+0.72, +0.81] | 145 / 5 / 0 | < 0.001 |
| Rooms found (F1) | 0.07 | 0.85 | +0.78 [+0.73, +0.81] | 146 / 4 / 0 | < 0.001 |
| Room shape overlap (IoU), n = 48 | 0.61 | 0.91 | +0.30 [+0.27, +0.33] | 48 / 0 / 0 | < 0.001 |
| Room type correct, n = 41 | 29% | 69% | +41 pts [+27, +54] | 31 / 3 / 7 | < 0.001 |
| Connections (F1) | 0.008 | 0.66 | +0.65 [+0.59, +0.70] | 145 / 5 / 0 | < 0.001 |
| Door vs. open correct, n = 10 | 60% | 99% | +39 pts [+18, +63] | 6 / 4 / 0 | 0.094 |
| Side direction correct, n = 10 | 75% | 99% | +24 pts [+2, +50] | 4 / 6 / 0 | 0.131 |

Door vs. open and direction can only be compared on the 10 images where the untrained model matched any connection, and neighbour order not at all.

| Difficulty | Style | Valid JSON | Room F1 | Connection F1 |
|---|---|---|---|---|
| small | clean | 96% → 100% | 0.14 → 0.87 | 0.01 → 0.69 |
| small | original | 100% → 100% | 0.12 → 0.85 | 0.02 → 0.68 |
| medium | clean | 92% → 100% | 0.05 → 0.89 | 0.01 → 0.71 |
| medium | original | 92% → 100% | 0.04 → 0.90 | 0.00 → 0.76 |
| large | clean | 92% → 92% | 0.04 → 0.77 | 0.00 → 0.55 |
| large | original | 88% → 96% | 0.03 → 0.78 | 0.01 → 0.55 |

### Strict grading on test (answers graded exactly as written)

Without the repair, 67 of 150 untrained answers fail on format or never finish:

| Untrained answer format | Images |
|---|---|
| Well-formed | 83 |
| Bare list of rooms, without the `{"rooms": ...}` wrapper | 38 |
| Polygons as flat number lists instead of `[x, y]` pairs | 21 |
| Cut off at 6,500 tokens | 8 |

Region grade, strict:

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 65% | 98% | +33 pts [+25, +41] | 52 / 96 / 2 | < 0.001 (exact McNemar) |
| Room precision | 0.08 | 0.91 | +0.83 [+0.79, +0.87] | 144 / 5 / 1 | < 0.001 |
| Room recall | 0.05 | 0.89 | +0.83 [+0.79, +0.87] | 146 / 4 / 0 | < 0.001 |
| Rooms found (F1) | 0.06 | 0.90 | +0.84 [+0.80, +0.87] | 147 / 3 / 0 | < 0.001 |
| Room type correct, n = 33 | 32% | 65% | +33 pts [+17, +47] | 24 / 3 / 6 | < 0.001 |
| Connection precision | 0.04 | 0.82 | +0.78 [+0.73, +0.83] | 144 / 4 / 2 | < 0.001 |
| Connection recall | 0.03 | 0.79 | +0.77 [+0.72, +0.81] | 146 / 4 / 0 | < 0.001 |
| Connections (F1) | 0.03 | 0.80 | +0.78 [+0.73, +0.82] | 146 / 4 / 0 | < 0.001 |

One-to-one, strict:

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 65% | 98% | +33 pts [+25, +41] | 52 / 96 / 2 | < 0.001 (exact McNemar) |
| Room precision | 0.06 | 0.88 | +0.82 [+0.77, +0.86] | 145 / 4 / 1 | < 0.001 |
| Room recall | 0.03 | 0.82 | +0.79 [+0.75, +0.83] | 147 / 3 / 0 | < 0.001 |
| Rooms found (F1) | 0.04 | 0.85 | +0.81 [+0.77, +0.84] | 147 / 3 / 0 | < 0.001 |
| Room shape overlap (IoU), n = 31 | 0.60 | 0.92 | +0.32 [+0.29, +0.35] | 31 / 0 / 0 | < 0.001 |
| Room type correct, n = 26 | 33% | 68% | +36 pts [+16, +54] | 18 / 3 / 5 | 0.005 |
| Connections (F1) | 0.003 | 0.66 | +0.65 [+0.60, +0.71] | 145 / 5 / 0 | < 0.001 |
| Door vs. open correct, n = 5 | 50% | 100% | +50 pts [+10, +90] | 3 / 2 / 0 | 0.500 |
| Side direction correct, n = 5 | 60% | 99% | +39 pts [+0, +79] | 2 / 3 / 0 | 0.500 |

### For reference: validation (not held out*)

Validation loss chose the trained model's checkpoint (the final step won, so the choice changed nothing), which is why test above is the main comparison.

**Region grade, format repaired:** the untrained model gets credit for 47 of 736 rooms, against 645 after training.

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 95% | 100% | +5 pts [+0, +12] | 3 / 57 / 0 | 0.250 (exact McNemar) |
| Room precision | 0.12 | 0.94 | +0.82 [+0.77, +0.86] | 59 / 0 / 1 | < 0.001 |
| Room recall | 0.09 | 0.89 | +0.80 [+0.74, +0.84] | 59 / 1 / 0 | < 0.001 |
| Rooms found (F1) | 0.10 | 0.91 | +0.81 [+0.76, +0.85] | 59 / 0 / 1 | < 0.001 |
| Room type correct, n = 28 | 30% | 77% | +47 pts [+32, +61] | 22 / 4 / 2 | < 0.001 |
| Connection precision | 0.05 | 0.83 | +0.78 [+0.71, +0.84] | 59 / 0 / 1 | < 0.001 |
| Connection recall | 0.06 | 0.79 | +0.73 [+0.66, +0.79] | 59 / 0 / 1 | < 0.001 |
| Connections (F1) | 0.05 | 0.81 | +0.75 [+0.69, +0.81] | 59 / 0 / 1 | < 0.001 |

| Difficulty | Style | Valid JSON | Room F1 | Connection F1 |
|---|---|---|---|---|
| small | clean | 90% → 100% | 0.16 → 0.94 | 0.12 → 0.87 |
| small | original | 100% → 100% | 0.16 → 0.94 | 0.07 → 0.84 |
| medium | clean | 100% → 100% | 0.11 → 0.92 | 0.05 → 0.81 |
| medium | original | 90% → 100% | 0.10 → 0.89 | 0.04 → 0.80 |
| large | clean | 90% → 100% | 0.01 → 0.92 | 0.00 → 0.82 |
| large | original | 100% → 100% | 0.06 → 0.85 | 0.03 → 0.68 |

**One-to-one, format repaired:**

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 95% | 100% | +5 pts [+0, +12] | 3 / 57 / 0 | 0.500 (exact McNemar) |
| Room precision | 0.09 | 0.91 | +0.82 [+0.79, +0.85] | 60 / 0 / 0 | < 0.001 |
| Room recall | 0.06 | 0.84 | +0.78 [+0.74, +0.82] | 60 / 0 / 0 | < 0.001 |
| Rooms found (F1) | 0.07 | 0.87 | +0.80 [+0.77, +0.83] | 60 / 0 / 0 | < 0.001 |
| Room shape overlap (IoU), n = 24 | 0.60 | 0.91 | +0.31 [+0.28, +0.34] | 24 / 0 / 0 | < 0.001 |
| Room type correct, n = 24 | 28% | 75% | +46 pts [+29, +61] | 18 / 4 / 2 | 0.001 |
| Connections (F1) | 0.007 | 0.67 | +0.67 [+0.59, +0.74] | 59 / 1 / 0 | < 0.001 |
| Door vs. open correct, n = 5 | 60% | 93% | +33 pts [+0, +63] | 3 / 1 / 1 | 0.500 |
| Side direction correct, n = 4 | 50% | 98% | +48 pts | 3 / 1 / 0 | – |

**Strict:** untrained answer formats were 27 well-formed, 22 bare lists, 8 flat polygons, 2 invalid JSON, 1 cut off.

Region grade, strict:

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 53% | 100% | +47 pts [+35, +58] | 28 / 32 / 0 | < 0.001 (exact McNemar) |
| Room precision | 0.08 | 0.94 | +0.86 [+0.80, +0.91] | 58 / 1 / 1 | < 0.001 |
| Room recall | 0.05 | 0.89 | +0.84 [+0.78, +0.88] | 59 / 1 / 0 | < 0.001 |
| Rooms found (F1) | 0.05 | 0.91 | +0.85 [+0.81, +0.90] | 59 / 0 / 1 | < 0.001 |
| Room type correct, n = 14 | 43% | 88% | +45 pts [+18, +68] | 9 / 4 / 1 | 0.009 |
| Connection precision | 0.03 | 0.83 | +0.81 [+0.74, +0.87] | 59 / 0 / 1 | < 0.001 |
| Connection recall | 0.02 | 0.79 | +0.76 [+0.70, +0.83] | 59 / 0 / 1 | < 0.001 |
| Connections (F1) | 0.02 | 0.81 | +0.78 [+0.71, +0.84] | 59 / 0 / 1 | < 0.001 |

One-to-one, strict:

| Metric | Untrained | Trained | Difference [95% CI] | Images better / same / worse | p (Holm) |
|---|---|---|---|---|---|
| Valid JSON answer | 53% | 100% | +47 pts [+35, +58] | 28 / 32 / 0 | < 0.001 (exact McNemar) |
| Room precision | 0.06 | 0.91 | +0.86 [+0.81, +0.90] | 59 / 0 / 1 | < 0.001 |
| Room recall | 0.03 | 0.84 | +0.82 [+0.78, +0.86] | 60 / 0 / 0 | < 0.001 |
| Rooms found (F1) | 0.03 | 0.87 | +0.84 [+0.81, +0.87] | 60 / 0 / 0 | < 0.001 |
| Room shape overlap (IoU), n = 11 | 0.59 | 0.90 | +0.32 [+0.26, +0.36] | 11 / 0 / 0 | 0.002 |
| Room type correct, n = 11 | 45% | 88% | +42 pts [+12, +71] | 6 / 4 / 1 | 0.031 |
| Connections (F1) | 0.00 | 0.67 | +0.67 [+0.60, +0.74] | 59 / 1 / 0 | < 0.001 |

## A frontier model for comparison: GPT-5.5 (pilot, 15 images)

**Setup:**
- **Images:** 15 held-out test images, chosen to cover plan complexity.
  - 5 come from a first pilot: one per size and style, each with the median room count of its group.
  - 10 more come from ten equal bins of room count (5 to 25 rooms), with styles alternating.
- **Prompt and grading:** the same system and user prompt, image size (1,024 px) and grader as for Qwen3.5-4B.
- **Model settings:** GPT-5.5 via OpenRouter, pinned to OpenAI, with data collection denied. Medium reasoning, temperature 0, output capped at 24,000 tokens.
- **Spending:** sent one image at a time, with the spend checked against the approved cap after each ($5 for each batch).

**Results** (mean over the 15 images):

| | GPT-5.5 | Trained Qwen3.5-4B | Untrained Qwen3.5-4B (format repaired) |
|---|---|---|---|
| Valid JSON, format as asked | 15 of 15 | 15 of 15 | |
| Rooms F1 (region grade) | 0.66 | 0.87 | 0.05 |
| Room types correct | 68% | 81% | –† |
| Connections F1 (region grade) | 0.52 | 0.80 | 0.03 |
| Rooms F1 (one-to-one) | 0.59 | 0.80 | 0.03 |
| Room shape overlap (IoU) | 0.78 | 0.88 | 0.56† |
| Connections F1 (one-to-one) | 0.29 | 0.61 | 0.00 |
| Side direction correct | 99% | 99% | – |
| True rooms credited (of 175) | 109 | 151 | 5 |

† From the 5 rooms the untrained model got credit for; not meaningful.

Paired, per image (Wilcoxon; not corrected for multiple tests, and with 15 images the p-values show direction only):

| | GPT better / same / worse | Mean difference | p |
|---|---|---|---|
| Rooms F1 vs trained | 2 / 1 / 12 | −0.22 | 0.008 |
| Connections F1 vs trained | 2 / 0 / 13 | −0.28 | 0.005 |
| Rooms F1 vs untrained | 14 / 1 / 0 | +0.61 | 0.001 |
| Connections F1 vs untrained | 14 / 1 / 0 | +0.49 | 0.001 |

By plan complexity (rooms F1 / connections F1, region grade):

| Plans | Images | GPT-5.5 | Trained | Untrained | GPT cost per image |
|---|---|---|---|---|---|
| 4–8 rooms | 5 | 0.74 / 0.63 | 0.87 / 0.85 | 0.12 / 0.09 | $0.20 |
| 9–14 rooms | 6 | 0.63 / 0.47 | 0.89 / 0.82 | 0.02 / 0.00 | $0.23 |
| 15+ rooms | 4 | 0.60 / 0.47 | 0.84 / 0.71 | 0.00 / 0.00 | $0.20 |

Per image (rooms F1 and connections F1, GPT-5.5 / trained):

| Test image | Plan | Rooms | Rooms F1 | Connections F1 | GPT reasoning tokens | GPT cost |
|---|---|---|---|---|---|---|
| 18 | small, original | 5 | 0.73 / 1.00 | 0.83 / 1.00 | 3,106 | $0.12 |
| 19 | small, original | 6 | 0.55 / 0.91 | 0.36 / 1.00 | 5,629 | $0.19 |
| 38 | small, clean | 6 | 1.00 / 0.91 | 1.00 / 0.91 | 8,741 | $0.29 |
| 44 | small, clean | 6 | 0.74 / 0.55 | 0.67 / 0.40 | 5,126 | $0.17 |
| 16 | small, original | 7 | 0.69 / 1.00 | 0.29 / 0.93 | 6,214 | $0.21 |
| 78 | medium, clean | 9 | 0.94 / 0.94 | 0.82 / 0.93 | 7,768 | $0.26 |
| 56 | medium, original | 10 | 0.84 / 1.00 | 0.44 / 0.93 | 6,732 | $0.23 |
| 54 | medium, original | 11 | 0.00 / 0.52 | 0.00 / 0.21 | 5,030 | $0.18 |
| 79 | medium, clean | 11 | 0.21 / 0.90 | 0.10 / 0.88 | 7,201 | $0.24 |
| 94 | medium, clean | 12 | 0.92 / 1.00 | 0.91 / 1.00 | 5,235 | $0.20 |
| 64 | medium, original | 13 | 0.85 / 1.00 | 0.52 / 0.97 | 7,541 | $0.27 |
| 137 | large, clean | 16 | 0.83 / 0.90 | 0.75 / 0.77 | 5,696 | $0.22 |
| 116 | large, original | 18 | 0.50 / 0.81 | 0.44 / 0.73 | 3,601 | $0.19 |
| 101 | large, original | 20 | 0.31 / 0.77 | 0.07 / 0.59 | 3,890 | $0.17 |
| 134 | large, clean | 25 | 0.74 / 0.89 | 0.60 / 0.76 | 5,876 | $0.23 |

What the tables show:
- **GPT-5.5 follows the format perfectly:** all 15 answers were valid JSON in the required format, with none cut off and no repair needed.
- **It finds and places rooms less well than the trained 4B model.** The trained model is better on 12 of 15 images for rooms and 13 of 15 for connections. GPT-5.5 is ahead on 2 small plans (images 38 and 44).
- **The rooms it matches overlap their true outlines less closely** (IoU 0.78 against 0.88). Its connections lose more under one-to-one matching (0.29) than under the region grade (0.52), which suggests more merged or split rooms.
- **On some plans it misses badly:** image 54 scored zero (no room placed on a true one), and image 79 scored 0.21.
- **It's far ahead of the untrained 4B model,** and where it finds a connection, its direction is as reliable (99%).
- **The gap holds at every complexity level.**
- **Cost:** $3.18 for the 15 images ($0.12–0.29 each, mostly hidden reasoning, about 5,800 tokens per image). The full test set would be about $32; not run.

**Examples** (pictures in `reports/gpu_4b_results/`; ground truth coloured for GPT-5.5):

**Example 1. Close: GPT-5.5 finds nearly every room and connection** (test image 94; GPT-5.5 0.92 / 0.91, trained 1.00 / 1.00). Both models struggle with room types on this clean drawing: the trained model labels most rooms just "room".

![ground truth](gpu_4b_results/test_00094_gt_gpt55.jpg) ![GPT-5.5](gpu_4b_results/test_00094_gpt55.jpg) ![trained](gpu_4b_results/test_00094_gptcmp_trained.jpg)

**Example 2. A miss** (test image 79; GPT-5.5 0.21 / 0.10, trained 0.90 / 0.88). GPT-5.5 gets the top two rooms, then squeezes the rest into a strip and leaves half the flat empty.

![ground truth](gpu_4b_results/test_00079_gt_gpt55.jpg) ![GPT-5.5](gpu_4b_results/test_00079_gpt55.jpg) ![trained](gpu_4b_results/test_00079_gptcmp_trained.jpg)

**Example 3. A large plan: GPT-5.5 falls behind on connections** (test image 101, 20 rooms; GPT-5.5 0.31 / 0.07, trained 0.77 / 0.59).

![ground truth](gpu_4b_results/test_00101_gt_gpt55.jpg) ![GPT-5.5](gpu_4b_results/test_00101_gpt55.jpg) ![trained](gpu_4b_results/test_00101_gptcmp_trained.jpg)

Files: `scripts/openrouter_run.py` (the runs), `runs/test/out_gpt55_pilot*.csv` and their `.costs.csv`, and `scripts/gpt55_pilot_eval.py`, which writes `runs/test/graded_gpt55_pilot.csv` and `reports/gpt55_pilot.json`. Budget and cost details: `reports/openrouter_gpt55_estimate.md`.

## Corridors first: splitting plans by hallway (CubiCasa test)

**Idea.** Draft in two steps:
1. **Step 1:** outline the corridors as rectangular segments, and split the plan into the regions between them.
2. **Step 2:** the trained model drafts each region (cropped with a strip of its corridor), and the answers are stitched back into one plan. An answer room lying mostly on a known corridor becomes that corridor, and a room seen in two crops is kept once.

Cutting along corridors should split fewer rooms and hide fewer connections than a grid (see "Crop test"), because the connections across a cut are mostly room-to-corridor, and step 1 already knows the corridors.

**Test:**
- **Plans:** 10 held-out test plans with an interior corridor at least 30% of the plan's length, one image per plan, styles alternating.
- **Step 1:** stood in for by the true corridor outlines, which makes this an **upper bound** for hand-drawn or automatic corridors.
- **Comparison:** the same model (4-bit-matched merge, Mac) on the whole plan and on stitched 2×2 tiles.
- **Grading:** every method is graded as a whole plan against the ground truth, with connections to the outside removed on both sides, since crops can't tell a cut edge from the outside.
- **"Without corridors"** also removes the true corridor rooms, and answer rooms lying on them. It measures the other rooms, which the corridors don't give away.

**Results** (mean over the 10 plans, region grade; one-to-one in the last columns):

| Rooms scored | Method | Rooms F1 | Types correct | Connections F1 | Rooms F1 (1:1) | Connections F1 (1:1) | True rooms credited |
|---|---|---|---|---|---|---|---|
| all rooms | Whole plan | 0.80 | 61% | 0.61 | 0.76 | 0.42 | 140/182 |
| all rooms | 2×2 tiles, stitched | 0.81 | 57% | 0.57 | 0.77 | 0.44 | 141/182 |
| all rooms | **Hallway split** | 0.91 | 62% | 0.78 | 0.89 | 0.65 | 162/182 |
| without corridors | Whole plan | 0.81 | 61% | 0.54 | 0.78 | 0.43 | 128/165 |
| without corridors | 2×2 tiles, stitched | 0.80 | 56% | 0.53 | 0.78 | 0.45 | 126/165 |
| without corridors | **Hallway split** | 0.90 | 60% | 0.68 | 0.88 | 0.61 | 145/165 |

Plans where the hallway split is better / same / worse (10 plans, direction only):

| Rooms scored | Against | Metric | Better / same / worse | Mean difference |
|---|---|---|---|---|
| all rooms | whole | rooms F1 | 9 / 0 / 1 | +0.11 |
| all rooms | whole | connections F1 | 8 / 0 / 2 | +0.17 |
| all rooms | tiles | rooms F1 | 9 / 1 / 0 | +0.10 |
| all rooms | tiles | connections F1 | 8 / 0 / 2 | +0.21 |
| without corridors | whole | rooms F1 | 8 / 1 / 1 | +0.08 |
| without corridors | whole | connections F1 | 7 / 0 / 3 | +0.14 |
| without corridors | tiles | rooms F1 | 8 / 1 / 1 | +0.09 |
| without corridors | tiles | connections F1 | 9 / 0 / 1 | +0.15 |

Per plan (rooms F1 / connections F1):

| Plan | Size, style | Rooms | Corridors | Regions | Whole plan | 2×2 tiles | Hallway split |
|---|---|---|---|---|---|---|---|
| cc055 | medium, original | 13 | 2 | 4 | 0.76 / 0.50 | 0.84 / 0.59 | 0.92 / 0.78 |
| cc069 | medium, original | 12 | 1 | 4 | 0.92 / 0.76 | 0.77 / 0.80 | 0.97 / 0.95 |
| cc104 | large, original | 17 | 1 | 3 | 0.88 / 0.71 | 0.97 / 0.81 | 0.97 / 0.96 |
| cc108 | large, original | 14 | 2 | 3 | 0.56 / 0.50 | 0.67 / 0.32 | 0.89 / 0.90 |
| cc114 | large, original | 21 | 2 | 4 | 0.72 / 0.65 | 0.85 / 0.50 | 0.95 / 0.86 |
| cc115 | large, original | 22 | 1 | 5 | 0.73 / 0.38 | 0.78 / 0.44 | 0.79 / 0.63 |
| cc125 | large, clean | 22 | 2 | 4 | 0.74 / 0.23 | 0.61 / 0.16 | 0.83 / 0.70 |
| cc137 | large, clean | 16 | 2 | 6 | 0.90 / 0.80 | 0.90 / 0.76 | 0.91 / 0.67 |
| cc138 | large, clean | 16 | 1 | 4 | 0.97 / 0.97 | 0.86 / 0.56 | 0.94 / 0.71 |
| cc142 | large, clean | 29 | 3 | 4 | 0.81 / 0.57 | 0.85 / 0.76 | 0.91 / 0.60 |

What the tables show:
- **Splitting by hallway beat both the whole plan and the 2×2 tiles:** rooms F1 0.91 against 0.80 and 0.81; connections F1 0.78 against 0.61 and 0.57.
- **The gain isn't just the corridors given away:** with them removed, the other rooms score 0.90 against 0.81, and their connections 0.68 against 0.54.
- **It helps most where the whole-plan answer adds extra rooms or connects rooms wrongly** (examples 1 and 2).
- **It can also lose.** On a clean drawing without text labels (example 3), the crops called every room just "room" and missed some connections: each crop sees less of the flat, as in the crop test. Over the 10 plans, type accuracy is about the same as the whole plan's (62% against 61%).
- **Caveat:** these are 10 residential plans with the true corridors. They show what the approach can give when the corridors are right. The school plans use hand-drawn corridors (`hitl/corridors/`).

**Examples** (pictures in `reports/gpu_4b_results/`, made by the HTML generator). Each example shows: step 1 (corridors in orange, region crops outlined), the ground truth coloured for the hallway split, then the whole-plan, tiles and hallway-split answers. Colours are as in "How answers are graded".

**Example 1. Big gain on a two-unit plan: each crop holds one unit around its hall** (test image 108, 14 rooms; rooms F1 / connections F1: whole plan 0.56 / 0.50, 2×2 tiles, stitched 0.67 / 0.32, hallway split 0.89 / 0.90)

![corridors and region crops](gpu_4b_results/hall_cc108_regions.jpg) ![ground truth](gpu_4b_results/test_00108_gt_hall_hallway.jpg)
![whole plan](gpu_4b_results/test_00108_hall_whole.jpg) ![2x2 tiles](gpu_4b_results/test_00108_hall_tiles.jpg) ![hallway split](gpu_4b_results/test_00108_hall_hallway.jpg)

**Example 2. Connections recovered: the whole-plan answer finds most rooms but connects them wrongly** (test image 125, 22 rooms; rooms F1 / connections F1: whole plan 0.74 / 0.23, 2×2 tiles, stitched 0.61 / 0.16, hallway split 0.83 / 0.70)

![corridors and region crops](gpu_4b_results/hall_cc125_regions.jpg) ![ground truth](gpu_4b_results/test_00125_gt_hall_hallway.jpg)
![whole plan](gpu_4b_results/test_00125_hall_whole.jpg) ![2x2 tiles](gpu_4b_results/test_00125_hall_tiles.jpg) ![hallway split](gpu_4b_results/test_00125_hall_hallway.jpg)

**Example 3. A loss on a clean drawing: the crops call every room just “room” and miss some connections** (test image 138, 16 rooms; rooms F1 / connections F1: whole plan 0.97 / 0.97, 2×2 tiles, stitched 0.86 / 0.56, hallway split 0.94 / 0.71)

![corridors and region crops](gpu_4b_results/hall_cc138_regions.jpg) ![ground truth](gpu_4b_results/test_00138_gt_hall_hallway.jpg)
![whole plan](gpu_4b_results/test_00138_hall_whole.jpg) ![2x2 tiles](gpu_4b_results/test_00138_hall_tiles.jpg) ![hallway split](gpu_4b_results/test_00138_hall_hallway.jpg)

Files: `scripts/corridor_pipeline.py` (regions, crops, stitching); `scripts/hallway_test.py` (build, then grade after drafting on the Mac), which writes `reports/hallway_test.json`, `runs/hallway_test/scores.csv` and the stitched answers in `runs/hallway_test/answers/`.

## Crop test: whole plan or tiles?

**Question.** Would the model draft a plan better if it saw it in pieces? This matters for the correction tool, where real plans are often larger and denser than CubiCasa's.

**Setup:**
- **Plans:** 10 held-out test plans: 6 large (14–34 rooms) and 4 medium (9–13 rooms). Each is a different plan, with both styles mixed.
- **Tiles:** each plan was cut into 2×2 and 3×3 tiles, with neighbouring tiles overlapping by 15%. Each grid was run two ways:
  - **as cut:** fewer rooms per image, same detail;
  - **enlarged** to 1,024 px: fewer rooms and more detail.
- **Zoom** is the detail per room relative to the whole plan, as the model sees it after shrinking to 1,024 px.
  - ×1 for the whole plan and for tiles as cut: CubiCasa images are already 1,024 px, so cutting alone adds no detail.
  - ×1.85 for 2×2 tiles enlarged, ×2.7 for 3×3 tiles enlarged.
  - On a large scan, tiles as cut would also zoom in.
- **Model:** the trained model ran all 260 tiles on the 3080, exactly as in the benchmark. The whole-plan answers are its test-set answers.

**Scoring.** The ground truth is clipped to each tile:
- A room at least half inside the tile is expected there, cut to the tile edge.
- A smaller sliver is ignored, in the ground truth and in the answer.
- A connection counts when both rooms are expected and the doorway is inside the tile.
- Connections to the outside are left out, since a tile's edge isn't the building's outside. The whole-plan row here leaves them out too.
- Counts are pooled over all tiles, under the region grade.

**Results (all 10 plans):**

| Grid | Zoom | Tiles | Rooms F1 | Types correct | Connections F1 | Plan's rooms found in some tile | Plan's connections inside some tile | Cut off | Minutes (3080) |
|---|---|---|---|---|---|---|---|---|---|
| **Whole plan** | ×1 | 10 | **0.81** | **70%** | **0.70** | **82%** | 100% | 1 | 22 |
| 2×2 | ×1 | 40 | 0.73 | 48% | 0.57 | 82% | 72% | 0 | 22 |
| 2×2 enlarged | ×1.85 | 40 | 0.72 | 53% | 0.57 | 75% | 72% | 1 | 25 |
| 3×3 | ×1 | 90 | 0.59 | 44% | 0.38 | 71% | 53% | 2 | 36 |
| 3×3 enlarged | ×2.7 | 90 | 0.70 | 39% | 0.51 | 79% | 53% | 1 | 29 |

By plan size (rooms F1 / connections F1):

| Grid | Zoom | Large (6 plans) | Medium (4 plans) |
|---|---|---|---|
| **Whole plan** | ×1 | **0.75** / **0.62** | **0.94** / **0.88** |
| 2×2 | ×1 | 0.69 / 0.52 | 0.88 / 0.79 |
| 2×2 enlarged | ×1.85 | 0.69 / 0.56 | 0.78 / 0.62 |
| 3×3 | ×1 | 0.59 / 0.43 | 0.62 / 0.14 |
| 3×3 enlarged | ×2.7 | 0.69 / 0.51 | 0.74 / 0.45 |

Plans better / same / worse than the whole plan:

| Grid | Zoom | Rooms F1 | Types correct | Connections F1 |
|---|---|---|---|---|
| 2×2 | ×1 | 1 / 1 / 8 | 1 / 1 / 8 | 4 / 0 / 6 |
| 2×2 enlarged | ×1.85 | 2 / 0 / 8 | 1 / 0 / 9 | 5 / 0 / 5 |
| 3×3 | ×1 | 2 / 0 / 8 | 1 / 1 / 8 | 1 / 1 / 8 |
| 3×3 enlarged | ×2.7 | 1 / 0 / 9 | 1 / 0 / 9 | 2 / 0 / 8 |

With 10 plans these counts show direction only, so there are no significance tests.

What the tables show:
- **On CubiCasa-sized plans, the whole plan is best** on rooms, types and connections, for large and medium plans alike.
- **Room types suffer most:** 70% correct on whole plans, 39–53% on tiles. With most of the flat cut away, the model loses context; in one tile a living room becomes "room", in another "garage".
- **Cuts hide connections.** Only 72% (2×2) and 53% (3×3) of a plan's connections lie whole inside any tile. Those can't be recovered from the tiles at all, on top of the lower F1 for the connections that are visible.
- **Zoom helps small tiles, not large ones.** Enlarging 3×3 tiles (zoom ×2.7) lifts rooms from 0.59 to 0.70 and connections from 0.38 to 0.51. Enlarging 2×2 tiles (zoom ×1.85) changes little. Neither beats the whole plan.
- **3×3 tiles are too small for some rooms:** 8 rooms are never even half inside any tile.
- **The exception is a plan too big for one answer.** The largest plan (cc105, 34 rooms) looped and was cut off as a whole, scoring 0. Its 2×2 tiles found 47% of its rooms, and its enlarged 3×3 tiles 56%.

**For the correction tool:**
- Draft whole plans.
- Cut a plan only if its whole-plan answer runs out of room, and then into as few pieces as needed.
- These results are for CubiCasa plans at 1,024 px. Real, higher-resolution scans may behave differently, so the annotation zoom test in `tools/annotator/HITL_FOLDERS.md` is still worth running on 2–3 of your own plans.

**Files:**
- `scripts/crop_test.py build` makes the tiles and the 3080 archive; `import` scores the returned answers.
- Pooled results: `reports/crop_test.json`.
- Per tile and per plan: `runs/crop_test/zoom_test/zoom_scores.csv` and `zoom_summary.csv`.

## Possible next steps (not started; each needs your go-ahead)

1. **Fix looping at inference.** Add a repetition penalty or n-gram stop and re-run only the 3 cut-off test images. Costs a few minutes on the 3080; no retraining.
2. **Calibrate confidence on clean renders.** Options include training clean-style rooms toward lower confidence, or calibrating after the fact on validation. This changes what is trained, so I'd ask first.
3. **A second epoch.** ~27 h on the 3080. Validation loss suggests only a small gain.
4. **Paid frontier baselines** (Phase 4): a 15-image GPT-5.5 pilot is done (see above). The full test set (about $32) and any other models are still waiting for your go-ahead.
5. **Teach door positions.** Add each door's position along its wall (and possibly its width) to the answer format, taken from CubiCasa's door rectangles, then retrain (about 27 h per epoch on the 3080). Needs a format decision: buildLang has no syntax for it, so it would go in the JSON, or as a comment in buildLang. This changes what is trained, so it needs your go-ahead.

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
- **Connection directions:** `python scripts/direction_stats.py --split test --model gpu4b_best` (also `--split val`, `--model gpu4b_base_lenient`).
- **Rebuild the pages:** `python scripts/compare_models.py --split val && python scripts/compare_models.py --split test && python scripts/grade_regions.py && python scripts/make_results_html.py && python scripts/make_inspector_html.py`.

Data: CubiCasa5K (Kalervo et al., 2019), CC BY-NC 4.0, research use only.

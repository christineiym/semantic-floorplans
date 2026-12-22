# Parser validation on real CubiCasa5K (Phase 2)

**Status:** Checkpoint A done. Christine's decisions were applied on 2026-12-22; see the next section. The parser runs on all 5,000 samples with no failures, and the ground truth matches the images in every overlay I checked.

## Decisions applied (2026-12-22)

| # | Decision | What changed |
|---|---|---|
| 1 | Exclude the 48 flagged samples | [exclusions.csv](exclusions.csv). `run_benchmark.py generate` skips them by default (`--exclude none` keeps them), and they're recorded in `skipped.json`. |
| 2 | Drop doors that open onto unannotated rooms | A door with no room on one face, outside any `Wall External`, is dropped with a warning: 228 doors in the kept samples. The rule applies only on floors that have external walls marked. `parse_svg(drop_unannotated_exterior=False)` restores the old behaviour. |
| 3 | `Door None` becomes an open edge | 2,339 leafless doorways are now `\|x` links. A leafless doorway to the outside is written `\|exterior` (13 edges in 800 plans), and buildLang parses it. |
| 4 | Class mappings | Den → `living`, Alcove → `bedroom`, Attic and Basement → `storage`, Garbage → `utility`. Other unmapped classes stay `room`. |
| 5 | `unknown` type, plus the model's visual type with a confidence | See below. |
| 6 | Difficulty bins at the terciles | ≤8, 9–13, ≥14 rooms. |

**How decision 5 works:**
- **Ground truth:** `Undefined` becomes `unknown`.
- **Model output:** the prompt offers only the 14 visual types (`schema.VISUAL_TYPES`, which excludes `unknown`). It asks for the model's best visual identification of every space, plus a `type_confidence` from 0 to 1.
- **Scoring:**
  - `type_acc` skips rooms that are `unknown` in ground truth.
  - `type_brier` measures calibration on known rooms (0 is perfect; always answering 0.5 scores 0.25).
  - `type_conf_mean` gives the mean confidence on known rooms.
  - `type_conf_coverage` gives the share of predicted rooms with a usable confidence. Values outside 0–1 count as unusable; there's no percentage rescaling.
- **Records:** `grade` writes `rooms_<model>.csv`, one row per matched room with the ground-truth type, the model's visual type, its confidence and the IoU. The rows where `gt_type` is `unknown` are the model's identification of the Undefined spaces.
- **Oracle:** answers with confidence 1.0 for known rooms, and type `unknown` with confidence 0 for unknown ones. On a real smoke set, `oracle:0` scores 1.0 on every metric, with a Brier score of 0.

**After the decisions** (4,952 kept samples):
- 59,728 rooms
- 46,501 door edges, 15,407 open edges, 4,733 exterior doors
- 29.4% of plans with no exterior door (entered through an annotated porch or terrace)
- 7.9% of plans with an isolated room (up from 7.1%: some rooms' only door led into an unannotated room)

**Type distribution of the raw spaces**, before obstacle drops:

| Type | Count |
|---|---|
| unknown | 10,788 |
| bedroom | 8,100 |
| outdoor | 7,771 |
| bathroom | 7,222 |
| entry | 5,837 |
| storage | 4,941 |
| kitchen | 4,515 |
| living | 4,233 |
| room | 4,029 |
| utility | 1,477 |
| dining | 946 |
| garage | 680 |
| hallway | 170 |
| elevator | 5 |
| stairs | 0 |

## Summary

- **Alignment is fine.** SVG coordinates match `F1_scaled.png` in all 40 overlays. No `transform` or `viewBox` correction was needed.
- **Multi-floor sheets work.** 1,021 samples have two or more storeys. All storeys are drawn side by side in one image: `F1_scaled.png` and `F2_scaled.png` are byte-identical in 1,013 of them, and slightly different renders of the same sheet in the other 8. The parser's `<g class="Floor">` grouping is correct, and the F1 image shows every floor.
- **Four parser bugs fixed**, each with a regression test (now 53 tests):
  1. **Polygon cleanup crashed 5 samples.** Real outlines with a sub-pixel slit became self-intersecting after collinear vertices were dropped, and shapely raised a `TopologyException`.
  2. **Near-square doors were probed along the wall.** In a wall as thick as the door is wide, the door rectangle is square, and its "long axis" was a coin flip. The probes then ran along the wall instead of through it. The parent `Wall` now sets the direction. This recovered 65 doors in 44 samples.
  3. **Side 0 depended on sub-degree skew.** In L-shaped rooms, a 0.1–0.7° annotation skew could beat the "topmost side" tie-break. Sides within 3° now count as tied.
  4. **Obstacles were annotated as Undefined spaces and became rooms.** Kitchen islands, low walls and chimneys drawn as Undefined spaces nested inside other rooms (408 dropped), and tiny unconnected Undefined spaces like shafts and voids (476 dropped).
- **Two detectors added** for annotation gaps, where rooms are visible in the image but missing from the ground truth:
  - `orphan_wall_share`: the share of wall length with no annotated room nearby.
  - A warning for exterior doors that aren't set in a `Wall External`.
- **48 samples excluded** (36 train, 7 val, 5 test), listed in [exclusions.csv](exclusions.csv).
- **Difficulty bins rebalanced** to the room-count terciles. Details below.

## Numbers, before and after

All 5,000 samples. The "after" column excludes the 48 proposed exclusions.

| | First run | After fixes and exclusions |
|---|---|---|
| Samples that fail to parse | 5 | 0 |
| Samples / rooms / door edges / open edges | 4,995 / 61,287 / 49,555 / – | 4,952 / 59,731 / 48,949 / 13,190 |
| Samples with an overlap warning | 10.2% (763 pairs) | 2.3% (192) |
| Samples with an isolated room (no edges) | 15.2% (1,201 rooms) | 7.1% (491) |
| Doors dropped: no room on either face | 172 | 35 |
| Doors dropped: same room on both faces | 210 | 205 |
| Exterior doors not in an external wall | – | 234 in 4.2% of samples |
| Samples with no exterior door | 27.6% | 27.7% (legitimate, see below) |
| Rooms that are clockwise, with side 0 most north-facing | – | 100% of 61,287 (`scripts/check_sides.py`) |

**What the remaining warnings are:**

- **Overlaps (2.3%).** Mostly a real room nested in another space, such as a storage shed standing on a terrace. No edge is inferred between them.
- **Isolated rooms (7.1%).**
  - Mostly larger Undefined spaces (265).
  - Outdoor areas (106) and garages (72) whose door isn't annotated.
- **No exterior door (27.7%).** I checked 300 of these plans. In 297, every outside door opens onto an annotated porch, terrace or carport, so the exterior is reached through an `outdoor` node. That's correct, not a bug.
- **"Same room on both faces" doors.** One room polygon also covers a small room behind the door that wasn't annotated. Dropping the door is correct.

## Parameters settled

The defaults held up, so no parameter changed:
- `touch_tol=3`
- `min_open_len=20`
- `probe_offsets=(4, 10, 20, 35)`
- `simplify_tol=2`

I tested sensitivity on 300 samples (785 open edges):
- Tightening barely changes anything: `min_open_len=30` or `touch_tol=2` each remove only 5 edges.
- Loosening only adds spurious edges: `min_open_len=10` adds 42 and `touch_tol=5` adds 47. All 12 that I inspected were corner contacts or touches across a thin wall, not real openings.

New parameters, with the values chosen:
- `NORTH_TIE_DEG = 3.0` in `topology.py`: side-0 tie band.
- `door_axes(square_ratio=1.5)` in `cubicasa.py`: below this length-to-thickness ratio, a door takes its direction from its parent wall.
- `nested_max_frac=0.10`: drop an Undefined space that lies at least 90% inside another space and is under 10% of its area.
- `isolated_max_frac=0.02`: drop an unconnected Undefined space under 2% of the plan's area.
- `orphan_wall_share(reach=25)`: exclusion cutoff at a share above 0.2.

## Exclusions (48)

| Reason | Count | How it's detected |
|---|---|---|
| Doors open onto rooms that aren't annotated | 35 | 3 or more exterior doors not set in a `Wall External` |
| No rooms annotated at all | 8 | 0 nodes |
| Partly annotated sheet: a second storey or a second plan is drawn but has no rooms | 5 | orphan-wall share above 0.2 |

**Choosing the orphan-wall cutoff.** I looked at samples across the whole score range:
- Below 0.2, the main unit is fully annotated. At most a neighbour's party walls are drawn.
- Above 0.2, every sample was a partial sheet.

The first version measured wall *area*, and it flagged sheets with very thick walls. It now weights by wall *length* and counts a wall as covered if any room is within 25 px. With that change, 96% of samples score 0.02 or less.

**Borderline case.** `high_quality_architectural/11023` scores 0.13. It's a 2-room plan whose bathroom isn't annotated, and I left it in.

## Annotation noise the parser can't fix

These are in the ground truth as CubiCasa drew it. Each is a decision or a known limitation, not a bug.

1. **Doors into unannotated rooms become `exterior`.**
   - 234 doors in 4.2% of the kept samples (overlay 05).
   - The new warning `opens onto no room but is not in an external wall; kept as exterior` marks every one.
2. **Sliding doors without a `Door` element become `open` edges** (overlay 18).
   - 940 sliding doors *are* annotated as doors, so this is occasional, and the plan shows a gap in the wall there.
3. **Neighbouring units appear in the image** but aren't annotated, which is common in architectural drawings (overlay 04).
   - The model has to learn which unit is the subject.
   - This can't be fixed without cropping, and the 5 worst cases are excluded.
4. **`Undefined` is a grab bag**: 11,005 instances, the most common class.
   - It covers hallways, stairwells, saunas, even full bathrooms (one is labelled "KPH 9.0").
   - Its NameLabel just says "UNDEFINED", so its type can't be recovered from the annotation.
5. **Mirrored source images.** Some plans have mirror-image text. The SVG matches the image, so the geometry is fine.
6. **One image is larger than 89 MP.** PIL prints a DecompressionBomb warning for it. This is harmless, and the image gets downscaled when rendered.

## Room types

The parser sees 35 Space classes. Below are the unmapped ones, with the plans' own Finnish name labels and a proposed type. Today, all of these become `room`.

| Class | Count | Typical label | Proposed |
|---|---|---|---|
| Undefined | 11,005 | "UNDEFINED" | `room` (see decision 5) |
| UserDefined | 1,856 | free text: PH/KHH, WC/PH, LÄMM, LASITETTU, K+RUOK | `room` |
| Room | 1,855 | H, AH, TUPA, OLESKELU | `room` |
| Den | 306 | TH (takkahuone, fireplace room) | `living` |
| Alcove | 164 | ALKOVI (sleeping alcove) | `bedroom` |
| Office | 135 | TYÖH (study) | `room` |
| Attic | 93 | ULLAKKO, VINTTI | `storage` |
| RecreationRoom | 84 | ASK (hobby room) | `room` |
| Basement | 51 | KELLARI (cellar) | `storage` |
| Library | 42 | KIRJASTO | `room` |
| SwimmingPool, RetailSpace, Garbage, ExerciseRoom, Bar | 7, 7, 3, 2, 1 | | `room`, except Garbage → `utility` |

There's no `HallWay` or `StairWell` class anywhere in the data. Hallways and stairs are almost all inside `Undefined`, and `Hall` appears only 172 times. So the `hallway` and `stairs` types will be rare unless decision 5 changes that.

## Difficulty bins

The current bins (≤5, 6–10, ≥11 rooms) would leave the test split with only 32 small plans. `generate` caps every bin to the smallest one, so the whole test set would rest on that pool of 32. I changed `generator.DIFFICULTY_BINS` to the terciles, as the plan allows:

| Split | ≤8 rooms | 9–13 rooms | ≥14 rooms |
|---|---|---|---|
| train | 1,558 | 1,191 | 1,415 |
| val | 149 | 115 | 129 |
| test | 136 | 115 | 144 |

The README is updated to match. The change is easy to revert if you prefer the old bins.

## Representative overlays

Each overlay shows the room polygons, with side 0 drawn thick. Edges are drawn room → opening → room: solid lines are doors, dashed lines are open connections, and red marks the exterior. The images are under `reports/overlays/`, which is kept out of git because they contain dataset images.

1. [01_small_high_quality_14892.png](overlays/01_small_high_quality_14892.png): a clean studio. The double closet doors correctly give two edges.
2. [12_medium_colorful_1794.png](overlays/12_medium_colorful_1794.png): a typical apartment, with open kitchen–living and entry–living connections.
3. [21_large_high_quality_architectural_10560.png](overlays/21_large_high_quality_architectural_10560.png): a large house with garage, terraces and a hallway hub.
4. [25_large_high_quality_architectural_8304.png](overlays/25_large_high_quality_architectural_8304.png): a two-storey sheet with both floors side by side.
5. [30_worst_high_quality_architectural_10768.png](overlays/30_worst_high_quality_architectural_10768.png): an open-plan space where nested obstacle "rooms" are now dropped.
6. [05_small_high_quality_architectural_5082.png](overlays/05_small_high_quality_architectural_5082.png): **noise.** The WC isn't annotated, so the living room gets a false second exterior door.
7. [18_medium_high_quality_8678.png](overlays/18_medium_high_quality_8678.png): **noise.** A sliding door without a `Door` element becomes an open bedroom–kitchen edge.
8. [31_worst_colorful_3895.png](overlays/31_worst_colorful_3895.png): **excluded.** Three storeys are drawn, but only the basement is annotated.

## Decisions as asked at Checkpoint A (all resolved above)

1. **Exclusions.** Drop the 48 samples in `proposed_exclusions.csv` from every split? *I recommend yes.*
2. **The other doors into unannotated rooms** (234 doors in 4.2% of kept samples): keep them as `exterior`, drop the edge, or label them something like `unknown`?
   - *I recommend dropping the edge.* A wrong `exterior` teaches the model to put exits where there are none, while a missing edge only lowers recall a little.
3. **`Door None`** (2,339 doorways with no door leaf): keep them as `door`, or map them to open (`|x`)?
   - *I lean toward `open`.* That matches buildLang's meaning of `|`, and the image shows no door.
4. **Class mappings:** accept the table above?
5. **Undefined spaces:** keep `Undefined` as the generic `room` type, or add an `unknown` type that `type_acc` skips?
   - *I recommend `unknown` and skipping it in `type_acc`.* Otherwise the model is graded on guessing an arbitrary label for hallways and saunas.
6. **Difficulty bins:** keep the new terciles? *I recommend yes.*


## How to reproduce

```bash
source .venv/bin/activate
python scripts/parse_report.py --root data/cubicasa5k --out data/parse_stats.csv   # about 16 s on 12 cores
python scripts/check_sides.py  --root data/cubicasa5k
python -m floorgraph.viz data/cubicasa5k/high_quality/14892 overlay.png
pytest tests   # 62 passed
```

## Addendum (Phase 3, 2026-12-22): rooms outside the image, and misalignment

The full check of the training records found room coordinates outside 0–1000 in 1,750 records, from 210 samples. Two causes:

- **Overhang.** The annotation lines up, but a terrace, garage or extra room runs past the image edge, or lies wholly outside it.
  - **Fix:** room polygons are now clipped to the image, and a room less than half visible is dropped, with a warning. A model can't output what it can't see.
  - **Scale:** 189 rooms clipped, 113 dropped. Test: `test_rooms_are_clipped_to_the_image`.
- **Misalignment.** The whole annotation is shifted relative to the image.
  - **Detection:** a new check, `scripts/check_alignment.py`, slides each sample's wall outlines ±24 px over the image's ink. The best match sits within 3 px of zero offset in 4,908 of 5,000 samples.
  - **Excluded:** samples whose best match is at least 8 px away and whose zero-offset match is below 0.75 of the best. That's 6 train samples (4884, 5687, 10392, 20107, 5756, 8002), and I confirmed each by eye.
  - **Not misaligned:** sheets with a large offset but a ratio of 0.78 or more, like 6699, 4064 and 1740. Their walls sit on the ink, and the shift is just line width. Saturated scans, where everything is ink, can't be judged by this test and aren't counted as misaligned.
- **One more exclusion follows from clipping:** validation sample 5625 now has 5 doors leading into rooms that were dropped as off-image.

**The exclusion list is now 55** (42 train, 8 val, 5 test): the 48 approved at Checkpoint A, plus 6 misaligned, plus 5625. `scripts/make_exclusions.py` rebuilds it from `data/parse_stats.csv` and `data/alignment.csv`.

**Spikes from slivers.** A hand check of training records found rooms with a fake side lying on top of another.
- **Cause:** real outlines with doubled edges a fraction of a pixel apart (the room in `high_quality_architectural/14120` has one 0.19 px thick and 221 px long). Douglas–Peucker can't drop such a sliver when the ring starts at its tip, because it always keeps a ring's first point.
- **Scale:** 2,112 rooms (3.5%) had spikes like this.
- **Fix:** `clean_polygon` now applies a 2 px morphological opening, removes vertices where the outline doubles back, and treats a space that is entirely a sliver as degenerate (326 one-pixel-wide "rooms" dropped).
- **Result:** 4 rooms with spikes remain out of 59,232. Tests: `test_sliver_spike_is_removed`, `test_opening_keeps_real_corners_and_small_rooms`, `test_sliver_space_is_degenerate`.

**Augmentation consistency** (`scripts/check_augment.py`, 200 real plans × 4 transforms):
- Rooms, edges and edge kinds are identical in every case.
- Clockwise neighbour order is preserved in all 9,260 rooms (reversed for the mirror, as it should be).
- In 8 rooms (0.09%), the side directions differ by one short extra side. Douglas–Peucker depends on where a ring starts, so a 3 px step in a wall can survive in one orientation and not another. That's a few pixels of geometry per affected room, and I left it alone.

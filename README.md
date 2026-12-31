# floorgraph-bench

A benchmark that asks a VLM to turn a CubiCasa5K floor plan into a buildLang-style semantic graph. It's built on [sightline](https://github.com/christineiym/sightline): the generator, model, and grader are all sightline subclasses.

**What the model has to produce:** every walkable space becomes a node with a polygon. Doors and wall-less openings become edges. Each room's boundary is split into ordered sides, and the openings on each side are listed in order. This is the same structure as a buildLang room declaration, plus polygons and a compass direction for each side. Lengths are not included yet.

```json
{"rooms": [
  {"id": "hallway_1", "type": "hallway", "type_confidence": 0.9,
   "polygon": [[60, 340], [940, 340], [940, 420], [60, 420]],
   "sides": [
     {"dir": "N", "links": ["bedroom_1", "|kitchen_1"]},
     {"dir": "E", "links": []},
     {"dir": "S", "links": ["bedroom_2", "bathroom_1"]},
     {"dir": "W", "links": ["exterior"]}]}
]}
```

The same graph emitted as buildLang (it parses with `polaris-maps/buildLang`):

```
hallway_1 {
    bedroom_1, |kitchen_1;  // N
    ;  // E
    bedroom_2, bathroom_1;  // S
    exterior;  // W
}
```

## Conventions

- **Coordinates:** integers from 0 to 1000 on both axes, measured from the image's top-left corner.
- **Polygons:** vertices run clockwise as seen on the image. Vertex 0 is the start of the most north-facing edge, where image-up is north. Ties go to the topmost edge, then the leftmost. Side *i* runs from vertex *i* to vertex *i+1*.
- **`dir`:** the outward-facing direction of the side, on an 8-way compass.
- **`links`:** each opening on the side, listed in clockwise walking order.
  - `|x` means an open connection with no wall and no door, the same as buildLang's `|`.
  - `exterior` means a door to the outside, and `|exterior` means a doorway to the outside with no door. A door counts as exterior only if it sits in a wall CubiCasa marks as external; a door that opens onto a room the annotator left out is dropped.
  - A CubiCasa `Door None` (a doorway with no door leaf) is an open connection, `|x`.
- **Room types:** CubiCasa's space classes are folded into 14 visual types plus `unknown`, defined in `schema.CUBICASA_TYPE_MAP`.
  - `Hall` and `HallWay` become `hallway`; `Entry` and `DraughtLobby` become `entry`.
  - `OpenToBelow`, `Skylights`, `Below150cm` and `Elevated` are dropped because they aren't walkable.
  - CubiCasa's `Undefined` spaces carry no name, and in practice they are hallways, stairs, saunas or bathrooms. Ground truth calls them `unknown`.
  - Undefined spaces that are obstacles drawn as spaces (kitchen islands and chimneys nested in a room, or tiny unconnected shafts) are dropped.
- **`type` and `type_confidence`:** models answer with their visual identification of every space, one of `schema.VISUAL_TYPES` (never `unknown`), and a confidence from 0 to 1. `type_acc` skips rooms that are `unknown` in ground truth, and `rooms_<model>.csv` records what the model thought they were.

## How the ground truth is built (`cubicasa.py`)

`model.svg` is read the same way CubiCasa's `floortrans/loaders/house.py` reads it:

- `Space <Class>` polygons are the rooms.
- `Wall` and `Railing` polygons are barriers.
- `Door` polygons are the openings in the walls.

Edges are found in two ways:

- **Door edges:** the parser probes a short distance out of both faces of each door rectangle. The room found on each side is an endpoint. If a face has no room within the probe range, that end is the exterior.
- **Open edges:** two rooms whose boundaries touch along at least `min_open_len` px (default 20) that isn't covered by a wall or railing.

Each opening is then attached to the nearest side of each room it joins and ordered along that side. Storeys are grouped by an ancestor `<g class="Floor">`. With more than one storey, each room gets a `floor` field and the `.bl` file gets one `floor` block per storey.

## Layout

```
src/floorgraph/
  schema.py      graph dataclasses, type map, task (model I/O) format
  topology.py    polygon cleanup, clockwise sides, compass directions, opening -> side
  cubicasa.py    model.svg -> FloorGraph
  buildlang.py   task JSON -> .bl
  render.py      "clean" render style (walls + door swings redrawn from the SVG)
  generator.py   CubiCasaGenerator(sightline Generator)
  models.py      OpenRouterModel (token/cost log), OracleModel (noisy ground truth)
  grader.py      FloorGraphGrader(sightline Grader)
  prompts.py     system / user prompt
  sft.py         fine-tuning JSONL export
  synth.py       synthetic samples in CubiCasa's on-disk format (test fixtures)
  viz.py         overlay a parsed graph on its image, for checking the parser
scripts/run_benchmark.py   synth | generate | run | grade | sft
tools/validate_buildlang.sh  parse .bl files with the real buildLang parser
tests/
```

## Running

```bash
pip install -e ../sightline"[ollama,openai]"   # see note on sightline extras below
pip install -e ".[test]"

# point at a CubiCasa5K root (the folder with train.txt / val.txt / test.txt)
python scripts/run_benchmark.py generate --root /data/cubicasa5k --split test --reps 25 --out runs/test
export OPENROUTER_API_KEY=...
python scripts/run_benchmark.py run   --out runs/test --model openrouter:qwen/qwen2.5-vl-72b-instruct
python scripts/run_benchmark.py grade --out runs/test --model openrouter:qwen/qwen2.5-vl-72b-instruct
```

Each command writes the following into `runs/test/`:

| File | Contents |
|---|---|
| `items.csv` | One row per ground-truth room, in sightline's row-per-object convention. |
| `images/` | The rendered input images. |
| `gt/NNNNN.json` | The ground-truth answer in task format. |
| `gt/NNNNN.graph.json` | The full graph in pixel coordinates. |
| `gt/NNNNN.bl` | The ground truth as buildLang. |
| `out_<model>.csv` | Raw model responses (sightline's output format). |
| `usage_<model>.jsonl` | Tokens and cost per request (OpenRouter only). |
| `graded_<model>.csv` | Metrics for each image. |
| `summary_<model>.csv` | Metrics averaged by difficulty × render style. |
| `rooms_<model>.csv` | One row per matched room: ground-truth type, the model's visual type, `type_confidence` and IoU. |
| `cutoff_<model>.csv` | Answers cut off before the JSON closed (token cap hit, usually a repetition loop), in full. They get no credit: graded as empty answers, flagged in `graded_<model>.csv` as `cut_off`. |
| `pred_<model>/` | Each prediction as JSON and as `.bl`. |

Generation options:

- `--difficulties small,medium,large` (≤8, 9–13, ≥14 rooms: the room-count terciles of real CubiCasa5K)
- `--styles original,clean`
- `--exclude reports/exclusions.csv` (the default) leaves out the 48 samples that Phase 2 found unusable; pass `--exclude none` to keep them.

The same CubiCasa sample is used for both render styles, so the style comparison is paired.

**Fine-tuning data:**

```bash
python scripts/run_benchmark.py export-train --root data/cubicasa5k --split train --out runs/train
python scripts/run_benchmark.py sft --out runs/train --max-tokens 6144 --tokenizer <Qwen3.5 tokenizer folder or hub id>
python scripts/check_sft.py runs/train/sft.jsonl
```

- `export-train` walks every non-excluded sample of the split, unlike `generate`, which caps each bin to the smallest one. It renders each sample in every style and every augmentation. The augmentations are rotation by 90°, 180° and 270°, and a left–right mirror, all applied to `model.svg` (the image is transformed to match), and the result is parsed again. Labels are therefore always recomputed from the transformed geometry, never carried over.
- `sft` writes `messages` + `images` JSONL, which LLaMA-Factory and ms-swift accept.
  - The targets add `type_confidence`: 1.0 for annotated types, and 0.3 for rooms that are `unknown` in ground truth. Those train as generic `room`s, with their ids renamed to match.
  - `--max-tokens` drops records whose prompt + image + answer would exceed the limit; they're listed in `sft.jsonl.dropped.json`. Truncating them would teach the model to stop mid-JSON.
- Room polygons are clipped to the image, and a room less than half visible is dropped.
- See [reports/training_data.md](reports/training_data.md) for the numbers.

**Checking the parser on real data:** `python -m floorgraph.viz <sample folder> overlay.png`.

## Grading targets and approaches

**What is graded,** for each plan:
1. **Rooms:** polygons, found and placed.
2. **Room types,** with the model's `type_confidence`.
3. **Connections:** which rooms connect, to each other and to the outside, and whether each is a door or open.
4. **Sides:** the compass direction of the side each connection is on, and the clockwise order of neighbours around each room.

**Grades.** The region grade is the primary (official) grade; the one-to-one grade is reported next to it as a secondary table. The grader writes both into every `graded_*.csv`.

| Grade | Question | How | Where |
|---|---|---|---|
| **Region grade** (primary) | Does the answer describe the same spaces and connections, allowing open-plan spaces to be drawn as one room (or one room as two)? | Rooms are grouped by location: a true and an answer room are linked when one covers ≥ 60% of the other, and a group is kept if it overlaps with IoU ≥ 0.5. Both graphs are merged group by group and compared as room pairs, so correctly drawn neighbours keep their connections. Open connections hidden inside a merge are excused; doors hidden inside one count as missed. Rooms merged across a wall or door get no credit. No graph matching is needed. | `src/floorgraph/regions.py` (`region_*` columns) |
| **One-to-one** (secondary) | Did it produce exactly the true rooms? | Rooms are matched one-to-one by polygon IoU (Hungarian, IoU ≥ 0.5), and everything else is scored through that matching. It's the only source of shape overlap, door vs. open, side direction and neighbour order. | `src/floorgraph/grader.py` |
| **Format repaired** | Did it understand the plan, whatever the output format? | Two mechanical fixes before grading: a bare list of rooms is wrapped as `{"rooms": [...]}`, and flat coordinate lists are paired into points. Applied to models that weren't trained on the format; the strict version (answers as written) is reported too. | `scripts/compare_models.py` |
| **Shape diagnostics** | Where are rooms drawn, and how do the misses fail? | For every true room: its best overlap with any answer room, the wall distance of found rooms, and what happened to missed rooms (merged, split, too large, too small, misplaced, missing, cut off). | `scripts/shape_stats.py` |

In both grades, cut-off answers score zero.

**Model comparisons** are paired by image:
- **Tests:** Wilcoxon signed-rank, or exact McNemar for yes/no outcomes, with Holm correction across metrics.
- **Confidence intervals:** a bootstrap of the mean difference that resamples plans, because each plan appears in both drawing styles.

Only the test split is held out. The validation split chose the fine-tuned model's checkpoint, so its results are reported separately and marked "not held out".

## Metrics (`grader.py`)

The `region_*` metrics come from the region grade (above). The others use the one-to-one matching: rooms are matched to ground truth by polygon IoU (Hungarian matching, IoU ≥ 0.5), so room names don't matter, and all other metrics are computed through that matching.

| Metric | What it measures |
|---|---|
| `region_precision/recall/f1` | **Primary.** Rooms credited under the region grade: found one-to-one, or part of an open-plan merge or split. |
| `region_type_acc` | **Primary.** Type right for credited rooms whose ground-truth type isn't `unknown`. |
| `region_edge_precision/recall/f1` | **Primary.** Connections between regions; doors hidden inside a merge count as missed, open ones are excused. |
| `edge_f1_set`, `n_merge`, `n_split`, `n_internal_door`, … | Diagnostics: one-to-one connections counted as pairs (the region grade's baseline), and counts of merges, splits and hidden doors. |
| `room_precision/recall/f1`, `room_miou` | Room detection, and polygon quality of matched rooms. |
| `type_acc` | Node type, over matched rooms whose ground-truth type isn't `unknown`. |
| `type_brier`, `type_conf_mean`, `type_conf_coverage` | Calibration of `type_confidence` on those rooms, as (confidence − correct)²; the mean confidence; and the share of predicted rooms that gave a usable confidence. |
| `cut_off` | Share of answers cut off mid-JSON. These score zero; there is no partial salvage. |
| `edge_precision/recall/f1` | Connectivity between matched rooms and the exterior. Door vs. open is ignored here. A pair joined by two doors counts as two edges. |
| `edge_kind_acc` | Door vs. open, over correctly found connections. |
| `dir_acc`, `dir_acc_45` | Side direction of each correctly found connection: exact, or within 45°. |
| `order_acc` | Clockwise order of neighbors around each room: the share of neighbor triples whose cyclic order matches ground truth. It doesn't depend on which side the listing starts from. |
| `side_count_abs_err`, `link_symmetry`, `parse_ok` | Diagnostics. |

A connection only needs to be listed by one of the two rooms it joins to count. Direction and order are only scored for neighbors that appear exactly once around a room, so pairs joined by two doors are skipped for those two metrics.

## Status

- **Tests:** `pytest tests` (88 tests, including regressions built from real CubiCasa5K annotations in `tests/test_real_regressions.py`).
  - On 40 random synthetic layouts (including two-storey ones), the parser recovers exactly the connectivity each layout was built with.
  - A hand-built plan checks side order, directions and buildLang text.
  - The grader scores 1.0 for perfect answers and isn't affected by renaming rooms. It catches reversed order, and its scores fall as the oracle's noise goes up.
- **Real data:** validated on all 5,000 CubiCasa5K samples (Phase 2). See [reports/parser_validation.md](reports/parser_validation.md) for the fixes, the settled parameters, the annotation noise that remains, and the proposed exclusions. `scripts/parse_report.py` writes per-sample stats, including `orphan_wall` (partly annotated sheets) and a warning for exterior doors that aren't set in an external wall.
- **Choice to revisit:** hallways are nodes with ordered sides (as in buildLang), not edges.

## sightline notes found while building this

- **Hard dependency on both extras.** `sightline.models` imports `ollama` and `openai` in the class bodies, so `from sightline.models import Model` fails unless both are installed. Moving those imports into `__init__` would make the extras truly optional.
- **Row multiplication with random characteristics.** In `Generator.generate_image_metadata`, each image-scoped *random* characteristic draws `expected_total` values. The code then takes the product and loops over all of them for every systematic combination. With 2 systematic values, 3 reps and 1 random characteristic, it produced 36 rows instead of 6. `CubiCasaGenerator` uses no image-scoped random characteristics, so it isn't affected.

## License

The code is MIT-licensed (see [LICENSE](LICENSE)). CubiCasa5K is CC BY-NC 4.0, so the data and everything derived from it (rendered images, ground truth, fine-tuning data, trained weights) are for **non-commercial research use only** and must cite Kalervo et al. 2019. See [NOTICE](NOTICE).

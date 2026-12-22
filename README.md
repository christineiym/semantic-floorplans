# floorgraph-bench

A benchmark that asks a VLM to turn a CubiCasa5K floor plan into a buildLang-style semantic graph. It's built on [sightline](https://github.com/christineiym/sightline): the generator, model, and grader are all sightline subclasses.

**What the model has to produce:** every walkable space becomes a node with a polygon. Doors and wall-less openings become edges. Each room's boundary is split into ordered sides, and the openings on each side are listed in order. This is the same structure as a buildLang room declaration, plus polygons and a compass direction for each side. Lengths are not included yet.

```json
{"rooms": [
  {"id": "hallway_1", "type": "hallway",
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
  - `exterior` means a door to the outside.
- **Room types:** CubiCasa's ~60 space classes are folded into 15 types, defined in `schema.CUBICASA_TYPE_MAP`. `Hall` and `HallWay` become `hallway`; `Entry` and `DraughtLobby` become `entry`. `OpenToBelow`, `Skylights`, `Below150cm` and `Elevated` are dropped because they aren't walkable.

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
| `pred_<model>/` | Each prediction as JSON and as `.bl`. |

Generation options:

- `--difficulties small,medium,large` (≤8, 9–13, ≥14 rooms: the room-count terciles of real CubiCasa5K)
- `--styles original,clean`

The same CubiCasa sample is used for both render styles, so the style comparison is paired.

**Fine-tuning data:** run `generate --split train --styles original --reps 100000 --out runs/train`, then `sft --out runs/train`. This writes `messages` + `images` JSONL, which LLaMA-Factory and ms-swift accept.

**Checking the parser on real data:** `python -m floorgraph.viz <sample folder> overlay.png`.

## Metrics (`grader.py`)

Rooms are matched to ground truth by polygon IoU (Hungarian matching, IoU ≥ 0.5), so room names don't matter. All other metrics are computed through that matching.

| Metric | What it measures |
|---|---|
| `room_precision/recall/f1`, `room_miou` | Room detection, and polygon quality of matched rooms. |
| `type_acc` | Node type, over matched rooms. |
| `edge_precision/recall/f1` | Connectivity between matched rooms and the exterior. Door vs. open is ignored here. A pair joined by two doors counts as two edges. |
| `edge_kind_acc` | Door vs. open, over correctly found connections. |
| `dir_acc`, `dir_acc_45` | Side direction of each correctly found connection: exact, or within 45°. |
| `order_acc` | Clockwise order of neighbors around each room: the share of neighbor triples whose cyclic order matches ground truth. It doesn't depend on which side the listing starts from. |
| `side_count_abs_err`, `link_symmetry`, `parse_ok` | Diagnostics. |

A connection only needs to be listed by one of the two rooms it joins to count. Direction and order are only scored for neighbors that appear exactly once around a room, so pairs joined by two doors are skipped for those two metrics.

## Status

- **Tests:** `pytest tests` (53 tests, including regressions built from real CubiCasa5K annotations in `tests/test_real_regressions.py`).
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

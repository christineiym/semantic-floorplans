"""
sightline Generator over CubiCasa5K (or anything laid out like it).

"Generating" here means: pick samples from a split, render each at the requested
style and size, and write the ground-truth graph next to it. Characteristics:

  systematic  difficulty    small / medium / large (by number of rooms)
              render_style  original (CubiCasa's F1_scaled.png) / clean (walls + doors redrawn from the SVG)
  default     max_side      longest image side in pixels

The same CubiCasa sample is reused across render styles for a given difficulty and
repetition, so style comparisons are paired.

Output CSV: one row per ground-truth room (sightline's one-row-per-object
convention), with image-level columns repeated. Use id_column="img_index" and
image_column="image_path" with Model.run_test.
"""
from __future__ import annotations

import json
import os
import random

from PIL import Image

from sightline.characteristics import CategoricalCharacteristic, DiscreteRangeCharacteristic
from sightline.generators import Generator, FIELD_DEFAULT, FIELD_SYSTEMATIC, FIELD_RANDOM, SCOPE_IMAGE

from floorgraph.buildlang import task_to_buildlang
from floorgraph.cubicasa import parse_sample
from floorgraph.render import render_svg
from floorgraph.schema import FloorGraph

# Room-count terciles of real CubiCasa5K after parser validation (Phase 2): about a third of each split per bin.
DIFFICULTY_BINS = {"small": (1, 8), "medium": (9, 13), "large": (14, 10_000)}


def write_example(svg_path: str, png_path: str, g: FloorGraph, *, style: str, max_side: int, image_path: str,
                  gt_path: str, building: str, transpose=None) -> str:
    """Render one input image and write its ground truth (task JSON, full graph, .bl).

    style "original" downsizes CubiCasa's PNG; "clean" redraws walls and doors from the SVG.
    `transpose` (a PIL Image.Transpose) is applied to the original PNG after downsizing, for
    augmented samples whose SVG (and so `g`) was already transformed; the clean style renders
    from the transformed SVG directly and ignores it.
    """
    if style == "clean":
        render_svg(svg_path, int(g.width), int(g.height), image_path, max_side=max_side)
    else:
        with Image.open(png_path) as im:
            im = im.convert("RGB")
            s = max_side / max(im.size)
            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
            if transpose is not None:
                im = im.transpose(transpose)
            im.save(image_path)
    task = g.to_task()
    with open(gt_path, "w") as fh:
        json.dump(task, fh)
    with open(gt_path.replace(".json", ".graph.json"), "w") as fh:
        fh.write(g.to_json())
    with open(gt_path.replace(".json", ".bl"), "w") as fh:
        fh.write(task_to_buildlang(task, building=building))
    return image_path


def difficulty_of(n_rooms: int, bins=None) -> str | None:
    bins = bins or DIFFICULTY_BINS
    return next((k for k, (lo, hi) in bins.items() if lo <= n_rooms <= hi), None)


def default_characteristics():
    return {
        FIELD_DEFAULT: [DiscreteRangeCharacteristic("max_side", 512, 2048, 256, default=1024, scope=SCOPE_IMAGE)],
        FIELD_SYSTEMATIC: [
            CategoricalCharacteristic("difficulty", list(DIFFICULTY_BINS), default="medium", scope=SCOPE_IMAGE),
            CategoricalCharacteristic("render_style", ["original", "clean"], default="original", scope=SCOPE_IMAGE),
        ],
        FIELD_RANDOM: [],
    }


class CubiCasaGenerator(Generator):
    def __init__(self, data_root: str, split: str = "test", seed: int = 0, bins=DIFFICULTY_BINS,
                 limit: int | None = None, parse_kwargs: dict | None = None, verbose: bool = True,
                 exclude=None):
        """`exclude`: sample folders to leave out (as in the split files, e.g. "/high_quality/1448/"),
        such as the list in reports/exclusions.csv. They are recorded in `skipped`."""
        self.data_root = data_root
        self.split = split
        self.bins = bins
        self.parse_kwargs = parse_kwargs or {}
        self._out_dir = None
        self._cursor: dict = {}
        self.graphs: dict[str, FloorGraph] = {}
        self.pool: dict[str, list[str]] = {b: [] for b in bins}
        self.skipped: list[tuple[str, str]] = []

        with open(os.path.join(data_root, f"{split}.txt")) as fh:
            folders = [l.strip() for l in fh if l.strip()]
        if limit:
            folders = folders[:limit]
        excluded = {"/" + str(e).strip("/") + "/" for e in (exclude or ())}
        for rel in folders:
            if "/" + rel.strip("/") + "/" in excluded:
                self.skipped.append((rel, "excluded"))
                continue
            folder = os.path.join(data_root, rel.strip("/"))
            try:
                g = parse_sample(folder, **self.parse_kwargs)
            except Exception as e:  # keep going on odd annotations
                self.skipped.append((rel, repr(e)))
                continue
            n = len(g.nodes)
            b = next((k for k, (lo, hi) in bins.items() if lo <= n <= hi), None)
            if b is None:
                self.skipped.append((rel, f"{n} rooms outside bins"))
                continue
            self.graphs[rel] = g
            self.pool[b].append(rel)
        rng = random.Random(seed)
        for b in self.pool:
            rng.shuffle(self.pool[b])
        if verbose:
            sizes = {b: len(v) for b, v in self.pool.items()}
            print(f"{split}: {sum(sizes.values())} samples {sizes}, skipped {len(self.skipped)}")

    # sightline entry point; remember out_dir so rows can carry file paths
    def generate_dataset(self, out_dir: str, out_csv: str, pair: bool = False, repetitions_per_combination: int = 5,
                         characteristics=None, step=None, n=None):
        characteristics = characteristics or default_characteristics()
        if step is None:
            step = [1] * len(characteristics[FIELD_SYSTEMATIC])
        self._out_dir = os.path.abspath(out_dir)
        self._cursor = {}
        os.makedirs(os.path.join(self._out_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(self._out_dir, "gt"), exist_ok=True)
        return super().generate_dataset(out_dir, out_csv, pair, repetitions_per_combination, characteristics, step, n)

    def generate_contents(self, pair, constants, random_characteristics):
        diff = constants.get("difficulty", "medium")
        style = constants.get("render_style", "original")
        key = (diff, style)
        k = self._cursor.get(key, 0)
        self._cursor[key] = k + 1
        pool = self.pool.get(diff, [])
        if not pool:
            raise ValueError(f"no samples in difficulty bin '{diff}' for split '{self.split}'")
        rel = pool[k % len(pool)]
        g = self.graphs[rel]
        task = g.to_task()
        base = constants["base_filename"]
        image_path = os.path.join(self._out_dir, "images", f"{base}.png")
        gt_path = os.path.join(self._out_dir, "gt", f"{base}.json")
        image_level = {
            "img_index": constants["img_index"], "base_filename": base,
            "difficulty": diff, "render_style": style, "max_side": constants.get("max_side", 1024),
            "split": self.split, "sample_id": rel, "reused_sample": k >= len(pool),
            "image_path": image_path, "gt_path": gt_path,
            "n_rooms": len(g.nodes), "n_edges": len(g.edges), "n_floors": len(g.floors),
        }
        rows = []
        for r in task["rooms"]:
            rows.append({**image_level, "room_id": r["id"], "room_type": r["type"],
                         "polygon": json.dumps(r["polygon"]), "sides": json.dumps(r["sides"])})
        return rows, random_characteristics

    def generate_image(self, out_dir, pair=False, object_info=None, **info):
        if object_info:  # sightline passes image-level constants separately from the per-room rows
            info = {**info, **object_info[0]}
        rel = info["sample_id"]
        folder = os.path.join(self.data_root, rel.strip("/"))
        g = self.graphs.get(rel) or parse_sample(folder, **self.parse_kwargs)
        max_side = int(float(info.get("max_side", 1024)))
        image_path, gt_path = info["image_path"], info["gt_path"]
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        os.makedirs(os.path.dirname(gt_path), exist_ok=True)

        write_example(os.path.join(folder, "model.svg"), os.path.join(folder, "F1_scaled.png"), g,
                      style=info.get("render_style", "original"), max_side=max_side, image_path=image_path,
                      gt_path=gt_path, building=f"sample_{info['base_filename']}")
        return image_path

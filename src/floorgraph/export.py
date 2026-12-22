"""
Training-set export: every usable sample in a split, in every render style and
augmentation, written with the same files and items.csv columns as `generate`
(so sft.py works unchanged), plus an `augment` column.

`generate` caps repetitions to the smallest difficulty bin, which suits a balanced
test set; for training we want every sample, so this walks the split directly.

    python scripts/run_benchmark.py export-train --root data/cubicasa5k --split train --out runs/train
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import traceback
from multiprocessing import Pool

import pandas as pd

from floorgraph.augment import IDENTITY, TRANSFORMS, transform_svg, transpose_of
from floorgraph.cubicasa import image_size, parse_svg
from floorgraph.generator import difficulty_of, write_example

DEFAULT_AUGMENTS = (IDENTITY, "r90", "r180", "r270", "mx")
DEFAULT_STYLES = ("original", "clean")


def _read_split(root: str, split: str) -> list[str]:
    with open(os.path.join(root, f"{split}.txt")) as fh:
        return [l.strip() for l in fh.read().splitlines() if l.strip()]


def _export_sample(job) -> tuple[list[dict], list[tuple[str, str]]]:
    """All augmentations x styles of one sample. Returns (items.csv rows, skipped)."""
    (root, rel, sample_idx, split, out_dir, augments, styles, max_side, parse_kwargs) = job
    folder = os.path.join(root, rel.strip("/"))
    svg, png = os.path.join(folder, "model.svg"), os.path.join(folder, "F1_scaled.png")
    rows, skipped = [], []
    per_sample = len(augments) * len(styles)
    tmp = tempfile.mkdtemp(prefix="fg_aug_")
    try:
        W, H = image_size(png)
        for v, aug in enumerate(augments):
            try:
                if aug == IDENTITY:
                    src, W2, H2 = svg, W, H
                else:
                    src = os.path.join(tmp, f"{aug}.svg")
                    W2, H2 = transform_svg(svg, src, W, H, aug)
                g = parse_svg(src, W2, H2, **parse_kwargs)
                g.source = f"{rel}#{aug}"
                if not g.nodes:
                    skipped.append((f"{rel}#{aug}", "no rooms"))
                    continue
                diff = difficulty_of(len(g.nodes))
                for s, style in enumerate(styles):
                    idx = sample_idx * per_sample + v * len(styles) + s
                    base = f"{idx:06d}"
                    image_path = os.path.join(out_dir, "images", f"{base}.png")
                    gt_path = os.path.join(out_dir, "gt", f"{base}.json")
                    write_example(src, png, g, style=style, max_side=max_side, image_path=image_path,
                                  gt_path=gt_path, building=f"sample_{base}", transpose=transpose_of(aug))
                    image_level = {
                        "img_index": idx, "base_filename": base, "difficulty": diff, "render_style": style,
                        "max_side": max_side, "split": split, "sample_id": rel, "reused_sample": False,
                        "image_path": image_path, "gt_path": gt_path,
                        "n_rooms": len(g.nodes), "n_edges": len(g.edges), "n_floors": len(g.floors),
                        "augment": aug,
                    }
                    for r in g.to_task()["rooms"]:
                        rows.append({**image_level, "room_id": r["id"], "room_type": r["type"],
                                     "polygon": json.dumps(r["polygon"]), "sides": json.dumps(r["sides"])})
            except Exception as e:  # noqa: BLE001 -- record and keep going
                skipped.append((f"{rel}#{aug}", f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2)}"))
    except Exception as e:  # noqa: BLE001
        skipped.append((rel, f"{type(e).__name__}: {e}"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return rows, skipped


def export_train(root: str, split: str, out_dir: str, *, augments=DEFAULT_AUGMENTS, styles=DEFAULT_STYLES,
                 max_side: int = 1024, exclude=(), limit: int | None = None, workers: int | None = None,
                 parse_kwargs: dict | None = None, verbose: bool = True) -> pd.DataFrame:
    unknown = [a for a in augments if a != IDENTITY and a not in TRANSFORMS]
    if unknown:
        raise ValueError(f"unknown augmentations {unknown}; choose from {[IDENTITY, *TRANSFORMS]}")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "gt"), exist_ok=True)
    excluded = {"/" + str(e).strip("/") + "/" for e in exclude}
    rels = _read_split(root, split)
    skipped = [(r, "excluded") for r in rels if "/" + r.strip("/") + "/" in excluded]
    rels = [r for r in rels if "/" + r.strip("/") + "/" not in excluded]
    if limit:
        rels = rels[:limit]
    jobs = [(root, rel, i, split, out_dir, tuple(augments), tuple(styles), max_side, parse_kwargs or {})
            for i, rel in enumerate(rels)]
    rows = []
    with Pool(workers or os.cpu_count()) as pool:
        for k, (r, s) in enumerate(pool.imap(_export_sample, jobs, chunksize=4)):
            rows += r
            skipped += s
            if verbose and (k + 1) % 250 == 0:
                print(f"  {k + 1}/{len(jobs)} samples", flush=True)
    df = pd.DataFrame(rows).sort_values(["img_index"], kind="stable")
    df.to_csv(os.path.join(out_dir, "items.csv"), index=False)
    with open(os.path.join(out_dir, "skipped.json"), "w") as fh:
        json.dump(skipped, fh, indent=1)
    if verbose:
        n_img = df["img_index"].nunique() if len(df) else 0
        print(f"{split}: {len(rels)} samples -> {n_img} images ({len(augments)} augmentations x {len(styles)} styles), "
              f"skipped {len(skipped)} -> {out_dir}")
    return df

"""Run the CubiCasa parser on every sample in every split and write per-sample stats.

    python scripts/parse_report.py --root data/cubicasa5k --out data/parse_stats.csv

One row per sample: node/edge counts, exterior doors, floors, warnings by kind,
isolated rooms, the raw Space classes seen in model.svg, the share of walls with
no annotated room nearby (partly annotated sheets), and any exception.
"""
from __future__ import annotations

import argparse
import os
import re
import time
import traceback
from collections import Counter
from multiprocessing import Pool

import pandas as pd

from floorgraph.cubicasa import parse_sample, orphan_wall_share
from floorgraph.schema import EXTERIOR, DOOR, OPEN

SPLITS = ("train", "val", "test")
_SPACE = re.compile(r'class="Space ([^"\s]+)')

WARNING_KINDS = {
    "warn_door_no_room": "touches no room",
    "warn_door_same_room": "on both faces",
    "warn_overlap": "overlap; no open edge",
    "warn_degenerate": "skipped degenerate space",
    "warn_exterior_not_external_wall": "not in an external wall",
}


def read_split(root: str, split: str) -> list[str]:
    # The split files have no trailing newline: splitlines() handles that, `while read` does not.
    with open(os.path.join(root, f"{split}.txt")) as f:
        return [l.strip() for l in f.read().splitlines() if l.strip()]


def stats_for(args) -> dict:
    root, split, rel = args
    folder = os.path.join(root, rel.strip("/"))
    row = {"split": split, "sample": rel}
    try:
        with open(os.path.join(folder, "model.svg"), encoding="utf-8", errors="replace") as f:
            row["space_classes"] = ";".join(_SPACE.findall(f.read()))
    except OSError as e:
        row["space_classes"] = ""
    try:
        row["orphan_wall"] = round(orphan_wall_share(os.path.join(folder, "model.svg")), 4)
    except Exception:  # noqa: BLE001
        row["orphan_wall"] = float("nan")
    t0 = time.perf_counter()
    try:
        g = parse_sample(folder)
    except Exception as e:  # noqa: BLE001 -- we want every failure in the report
        row.update(exception=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3))
        row["seconds"] = round(time.perf_counter() - t0, 3)
        return row
    row["seconds"] = round(time.perf_counter() - t0, 3)
    kinds = Counter(e.kind for e in g.edges)
    linked = {e.a for e in g.edges} | {e.b for e in g.edges}
    row.update(
        width=g.width, height=g.height,
        n_nodes=len(g.nodes),
        n_edges=len(g.edges),
        n_door=kinds.get(DOOR, 0),
        n_open=kinds.get(OPEN, 0),
        n_exterior_doors=sum(1 for e in g.edges if EXTERIOR in (e.a, e.b)),
        n_floors=len(g.floors),
        n_isolated=sum(1 for n in g.nodes if n.id not in linked),
        isolated_types=";".join(n.type for n in g.nodes if n.id not in linked),
        n_warnings=len(g.warnings),
        exception="",
    )
    for col, needle in WARNING_KINDS.items():
        row[col] = sum(needle in w for w in g.warnings)
    row["warnings"] = " | ".join(g.warnings)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/parse_stats.csv")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="only the first N samples per split (for quick runs)")
    a = ap.parse_args()

    jobs = []
    for split in SPLITS:
        rels = read_split(a.root, split)
        if a.limit:
            rels = rels[:a.limit]
        jobs += [(a.root, split, r) for r in rels]

    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(stats_for, jobs, chunksize=8)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    failed = (df["exception"].fillna("") != "").sum()
    print(f"{len(df)} samples in {time.time() - t0:.0f}s, {failed} failed -> {a.out}")


if __name__ == "__main__":
    main()

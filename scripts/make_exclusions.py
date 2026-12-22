"""Rebuild reports/exclusions.csv from the parser stats and the alignment check.

    python scripts/parse_report.py   --root data/cubicasa5k --out data/parse_stats.csv
    python scripts/check_alignment.py --root data/cubicasa5k --out data/alignment.csv
    python scripts/make_exclusions.py

Criteria (Phase 2, approved at Checkpoint A on 2026-12-22; the misalignment rule was added in
Phase 3 after the training-data check found rooms outside the image):
  - no rooms annotated
  - partly annotated sheet: orphan-wall share > 0.2
  - 3 or more doors open onto rooms that are not annotated
  - misaligned annotation: wall outlines match the image ink best >= 8 px away (at 1024 px) and
    the zero-offset match is < 0.75 of the best
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="data/parse_stats.csv")
    ap.add_argument("--alignment", default="data/alignment.csv")
    ap.add_argument("--out", default="reports/exclusions.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.stats).merge(pd.read_csv(a.alignment)[["sample", "best_dx", "best_dy", "peak_ratio"]],
                                   on="sample", how="left")
    off = np.hypot(d.best_dx, d.best_dy)
    rows = []
    for r, o in zip(d.itertuples(), off):
        rs = []
        if r.n_nodes == 0:
            rs.append("no rooms annotated")
        elif r.orphan_wall > 0.2:
            rs.append(f"partly annotated sheet (orphan-wall share {r.orphan_wall:.2f})")
        if r.warn_exterior_not_external_wall >= 3:
            rs.append(f"{int(r.warn_exterior_not_external_wall)} doors open onto unannotated rooms")
        if o >= 8 and r.peak_ratio < 0.75:
            rs.append(f"misaligned annotation (best wall match {int(r.best_dx)},{int(r.best_dy)} px away, "
                      f"zero-offset match {r.peak_ratio:.2f} of best)")
        if rs:
            rows.append((r.split, r.sample, int(r.n_nodes), round(r.orphan_wall, 3),
                         int(r.warn_exterior_not_external_wall), "; ".join(rs)))
    ex = pd.DataFrame(rows, columns=["split", "sample", "n_nodes", "orphan_wall", "doors_into_unannotated", "reason"])
    ex = ex.sort_values(["split", "sample"])
    ex.to_csv(a.out, index=False)
    kinds = ex.reason.str.extract(r"^(no rooms|partly|\d+ doors|misaligned)")[0].str.replace(r"\d+ doors", "doors", regex=True)
    print(f"{len(ex)} excluded {ex.split.value_counts().to_dict()}; first reason: {kinds.value_counts().to_dict()}")


if __name__ == "__main__":
    main()

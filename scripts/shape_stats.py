"""Where rooms are drawn: per-room shape statistics for one graded model on one split.

    python scripts/shape_stats.py --split test --model gpu4b_best      # prints a summary

For every ground-truth room: its size, its best overlap with any answer room, whether the official
matching (Hungarian, IoU >= 0.5) paired it, and, if not, what happened to it:

  merged      an answer room covers most of it and also most of another true room (rooms drawn as one)
  split       two or more answer rooms each cover part of it
  too large   one answer room covers most of it but is much bigger, without taking in another room
  too small   an answer room sits mostly inside it but covers too little of it
  misplaced   the best answer room overlaps it partly (IoU 0.2-0.5) but none of the above applies
  missing     no answer room overlaps it meaningfully
  no answer   the image has no usable answer at all (cut off, or unreadable)

For matched rooms it also measures how far the drawn walls are from the true walls: the mean distance
between the two outlines, as a percentage of the image's longer side. Used by make_results_html.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from floorgraph.grader import _poly, match_rooms  # noqa: E402

COVER = 0.6      # "covers most of": intersection / true-room area
PART = 0.2       # "covers part of", for splits
BIGGER = 1.5     # answer room at least this many times the true room's area counts as "much bigger"
OUTCOMES = ["matched", "merged", "split", "too large", "too small", "misplaced", "missing", "no answer"]


def _load(path):
    if not os.path.exists(path):
        return {"rooms": []}
    with open(path) as fh:
        t = json.load(fh)
    return t if isinstance(t, dict) and isinstance(t.get("rooms"), list) else {"rooms": []}


def _boundary_dist(a, b, sx, sy, n=200):
    """Symmetric mean distance between two outlines, in pixels (coordinates are 0..1000 per axis)."""
    from shapely.affinity import scale
    a, b = scale(a, sx, sy, origin=(0, 0)), scale(b, sx, sy, origin=(0, 0))
    ea, eb = a.exterior if a.geom_type == "Polygon" else a.convex_hull.exterior, \
        b.exterior if b.geom_type == "Polygon" else b.convex_hull.exterior

    def one_way(e, other):
        L = e.length
        return np.mean([other.distance(e.interpolate(t * L)) for t in np.linspace(0, 1, n, endpoint=False)])
    return 0.5 * (one_way(ea, eb) + one_way(eb, ea))


def analyse(split: str, slug: str) -> pd.DataFrame:
    items = pd.read_csv(os.path.join(ROOT, "runs", split, "items.csv")).drop_duplicates("img_index").set_index("img_index")
    rows = []
    for idx, it in items.iterrows():
        gt = _load(os.path.join(ROOT, "runs", split, "gt", f"{idx:05d}.json"))
        pred = _load(os.path.join(ROOT, "runs", split, f"pred_{slug}", f"{idx:05d}.json"))
        with Image.open(os.path.join(ROOT, "runs", split, "images", f"{idx:05d}.png")) as im:
            W, H = im.size
        sx, sy, long_side = W / 1000, H / 1000, max(W, H)
        G = [(r, _poly(r["polygon"])) for r in gt["rooms"]]
        P = []
        for r in pred["rooms"]:
            try:
                p = _poly(r["polygon"])
            except Exception:
                continue
            if not p.is_empty and p.area > 0:
                P.append((r, p))
        try:
            match, iou_of = match_rooms({"rooms": [r for r, _ in P]}, gt)
        except Exception:
            match, iou_of = {}, {}
        gt_to_pred = {g: p for p, g in match.items()}
        pred_by_id = {r["id"]: p for r, p in P}
        plan_area = sum(g.area for _, g in G) or 1.0
        # cover[i][j] = area(P_i ∩ G_j) / area(G_j)
        cover = np.zeros((len(P), len(G)))
        inter = np.zeros((len(P), len(G)))
        for i, (_, p) in enumerate(P):
            for j, (_, g) in enumerate(G):
                if g.area > 0 and p.intersects(g):
                    a = p.intersection(g).area
                    inter[i, j], cover[i, j] = a, a / g.area
        for j, (gr, g) in enumerate(G):
            ious = [inter[i, j] / (p.area + g.area - inter[i, j]) if inter[i, j] else 0.0 for i, (_, p) in enumerate(P)]
            best = max(ious, default=0.0)
            rec = {"img_index": idx, "sample_id": it.sample_id, "render_style": it.render_style, "difficulty": it.difficulty,
                   "gt_id": gr["id"], "gt_type": gr["type"], "area_share": g.area / plan_area,
                   "best_iou": best, "iou": None, "wall_err_pct": None, "outcome": None}
            if gr["id"] in gt_to_pred:
                pid = gt_to_pred[gr["id"]]
                rec["iou"] = iou_of[pid]
                rec["outcome"] = "matched"
                rec["wall_err_pct"] = 100 * _boundary_dist(pred_by_id[pid], g, sx, sy) / long_side
            elif not P:
                rec["outcome"] = "no answer"
            else:
                big = [i for i in range(len(P)) if cover[i, j] >= COVER]
                merged = [i for i in big if any(cover[i, k] >= COVER for k in range(len(G)) if k != j)]
                parts = [i for i in range(len(P)) if cover[i, j] >= PART]
                inside = [i for i in range(len(P)) if inter[i, j] / P[i][1].area >= COVER]
                if merged:
                    rec["outcome"] = "merged"
                elif len(parts) >= 2:
                    rec["outcome"] = "split"
                elif any(P[i][1].area >= BIGGER * g.area for i in big):
                    rec["outcome"] = "too large"
                elif inside:
                    rec["outcome"] = "too small"
                elif best >= 0.2:
                    rec["outcome"] = "misplaced"
                else:
                    rec["outcome"] = "missing"
            rows.append(rec)
    return pd.DataFrame(rows)


def cached(split: str, slug: str) -> pd.DataFrame:
    """analyse() with a cache next to the graded files, rebuilt when the predictions are newer."""
    path = os.path.join(ROOT, "runs", split, f"shapes_{slug}.csv")
    src = os.path.join(ROOT, "runs", split, f"graded_{slug}.csv")
    if os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(src):
        return pd.read_csv(path)
    df = analyse(split, slug)
    df.to_csv(path, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="gpu4b_best")
    a = ap.parse_args()
    df = cached(a.split, a.model)
    print(f"{len(df)} true rooms; outcome counts:")
    print(df.outcome.value_counts().reindex(OUTCOMES).fillna(0).astype(int).to_string())
    m = df[df.outcome == "matched"]
    if len(m):
        print(f"matched: median IoU {m.iou.median():.3f}, median wall error {m.wall_err_pct.median():.2f}% of long side")
    print(pd.crosstab(df.render_style, df.outcome, normalize="index").reindex(columns=OUTCOMES).round(3))


if __name__ == "__main__":
    main()


def _edges(task):
    """{sorted (a, b): 'open' | 'door'} between rooms, from the sides' links."""
    out = {}
    for r in task.get("rooms", []):
        for s in r.get("sides", []):
            for l in s.get("links", []):
                b = l.lstrip("|")
                if b != "exterior":
                    out.setdefault(tuple(sorted((r["id"], b))), "open" if l.startswith("|") else "door")
    return out


def merged_pairs(split: str, slug: str) -> pd.DataFrame:
    """One row per pair of true rooms that a single answer room covers (each >= COVER of its area),
    with how the ground truth connects the pair: open, door, or not connected."""
    items = pd.read_csv(os.path.join(ROOT, "runs", split, "items.csv")).drop_duplicates("img_index").set_index("img_index")
    rows = []
    for idx, it in items.iterrows():
        gt = _load(os.path.join(ROOT, "runs", split, "gt", f"{idx:05d}.json"))
        pred = _load(os.path.join(ROOT, "runs", split, f"pred_{slug}", f"{idx:05d}.json"))
        E = _edges(gt)
        G = [(r["id"], r["type"], _poly(r["polygon"])) for r in gt["rooms"]]
        for pr in pred["rooms"]:
            try:
                p = _poly(pr["polygon"])
            except Exception:
                continue
            if p.is_empty:
                continue
            cov = [(gid, t) for gid, t, g in G if g.area and p.intersects(g) and p.intersection(g).area / g.area >= COVER]
            for i in range(len(cov)):
                for j in range(i + 1, len(cov)):
                    (a, ta), (b, tb) = sorted((cov[i], cov[j]))
                    rows.append({"img_index": idx, "render_style": it.render_style, "pred_id": pr["id"], "group_size": len(cov),
                                 "a": a, "b": b, "types": " + ".join(sorted((ta, tb))),
                                 "connection": E.get((a, b), "not connected")})
    return pd.DataFrame(rows, columns=["img_index", "render_style", "pred_id", "group_size", "a", "b", "types", "connection"])

"""How well does a model get connection directions (the compass direction of the wall a connection is on)?

    python scripts/direction_stats.py --split test --model gpu4b_best

Ground truth: each CubiCasa door rectangle sits in a wall; the parser (src/floorgraph/cubicasa.py) finds the two
rooms on its faces and puts the link on the side of each room that contains the door (open connections: on the
shared wall). So every ground-truth link carries the direction of the wall its door/opening is in.

Scored exactly like the grader's dir_acc: rooms matched one-to-one (IoU >= 0.5), neighbours that appear exactly once
around the room in both answer and ground truth (pairs with two doors are skipped); the outside counts as a neighbour.
For each such connection end: true direction, answer direction, how far apart (0, 45, 90, 135, 180 degrees).

Also:
  * facing: for connections listed on both rooms, whether the two walls face each other (N-S, E-W, ...), in the
    answer and in the ground truth;
  * centre rule: the direction you'd guess from where the neighbour's centre lies relative to the room's centre
    (nearest of N/E/S/W), applied to the true outlines: how much a purely positional guess gets right.
Writes runs/<split>/directions_<model>.csv (one row per connection end) and reports/directions_<split>_<model>.json.
"""
import argparse
import json
import math
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from floorgraph.grader import EXTERIOR, _link_target, _sequence, match_rooms, validate_task  # noqa: E402
from floorgraph.topology import compass_diff  # noqa: E402

OPP = {"N": "S", "S": "N", "E": "W", "W": "E", "NE": "SW", "SW": "NE", "NW": "SE", "SE": "NW"}
B = 10_000


def centroid(poly):
    a = cx = cy = 0.0
    for i in range(len(poly)):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % len(poly)]
        c = x0 * y1 - x1 * y0
        a, cx, cy = a + c, cx + (x0 + x1) * c, cy + (y0 + y1) * c
    if abs(a) < 1e-9:
        return np.mean([p[0] for p in poly]), np.mean([p[1] for p in poly])
    return cx / (3 * a), cy / (3 * a)


def centre_rule(room, nb):
    (x0, y0), (x1, y1) = centroid(room["polygon"]), centroid(nb["polygon"])
    dx, dy = x1 - x0, y0 - y1  # screen y grows downward; north is up
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "N" if dy > 0 else "S"


def link_kinds(room):
    out = {}
    for s in room["sides"]:
        for l in s["links"]:
            t, k = _link_target(l)
            out.setdefault(t, k)
    return out


def facing(task):
    """For each room-room connection listed once on both rooms: do the two walls face each other?"""
    by = {r["id"]: r for r in task["rooms"]}
    res = []
    for r in task["rooms"]:
        seq = _sequence(r)
        cnt = Counter(n for n, _ in seq)
        for n, d in seq:
            if n == EXTERIOR or n not in by or cnt[n] != 1 or r["id"] > n:
                continue
            other = [(m, e) for m, e in _sequence(by[n]) if m == r["id"]]
            if len(other) == 1:
                res.append(OPP.get(d) == other[0][1])
    return res


def cluster_ci(ok, clusters, rng):
    df = pd.DataFrame({"ok": ok, "c": clusters}).groupby("c").ok.agg(["sum", "count"])
    s, n = df["sum"].to_numpy(), df["count"].to_numpy()
    idx = rng.integers(0, len(df), size=(B, len(df)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="gpu4b_best")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    items = pd.read_csv(os.path.join(ROOT, "runs", a.split, "items.csv")).drop_duplicates("img_index")
    pdir = os.path.join(ROOT, "runs", a.split, f"pred_{a.model}")
    rows, face_p, face_g = [], [], []
    for _, it in items.iterrows():
        gt = json.load(open(it.gt_path))
        gt = {"rooms": gt["rooms"]}
        pp = os.path.join(pdir, f"{int(it.base_filename):05d}.json" if str(it.base_filename).isdigit() else f"{it.base_filename}.json")
        pred = validate_task(json.load(open(pp)))[0] if os.path.exists(pp) else {"rooms": []}
        face_g += [(it.img_index, f) for f in facing(gt)]
        face_p += [(it.img_index, f) for f in facing(pred)]
        match, _ = match_rooms(pred, gt)
        gby, pby = {r["id"]: r for r in gt["rooms"]}, {r["id"]: r for r in pred["rooms"]}
        rename = lambda x: EXTERIOR if x == EXTERIOR else match.get(x)  # noqa: E731
        for pid, gid in match.items():
            gseq = _sequence(gby[gid])
            pseq = [(rename(n), d) for n, d in _sequence(pby[pid])]
            gc, pc = Counter(n for n, _ in gseq), Counter(n for n, _ in pseq if n is not None)
            common = [n for n in gc if gc[n] == 1 and pc.get(n) == 1]
            gd, pd_ = dict(gseq), {n: d for n, d in pseq if n in common}
            kinds = link_kinds(gby[gid])
            for n in common:
                g, p = gd[n], pd_[n]
                rows.append({"img_index": int(it.img_index), "sample_id": it.sample_id, "difficulty": it.difficulty,
                             "render_style": it.render_style, "room": gid, "room_type": gby[gid].get("type"), "neighbour": n,
                             "target": "outside" if n == EXTERIOR else "room", "kind": kinds.get(n, "door"),
                             "true_dir": g, "answer_dir": p, "correct": g == p,
                             "degrees_off": 45 * compass_diff(p, g) if (p and g) else None,
                             "centre_rule": centre_rule(gby[gid], gby[n]) if n != EXTERIOR else None})
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(ROOT, "runs", a.split, f"directions_{a.model}.csv"), index=False)
    if D.empty:
        raise SystemExit("no scored connections")

    def acc(d):
        return {"n": int(len(d)), "acc": float(d.correct.mean()) if len(d) else None,
                "ci": cluster_ci(d.correct.to_numpy(float), d.sample_id.to_numpy(), rng) if len(d) >= 20 else None}

    dirs4 = ["N", "E", "S", "W"]
    res = {"model": a.model, "split": a.split, "images": int(D.img_index.nunique()), "overall": acc(D),
           "within_45": float((D.degrees_off <= 45).mean()),
           "degrees_off": {str(k): int(v) for k, v in D.degrees_off.value_counts().sort_index().items()},
           "by_true_dir": {d: acc(D[D.true_dir == d]) for d in sorted(D.true_dir.unique(), key=lambda x: (len(x), x))},
           "confusion": {g: {p: int(((D.true_dir == g) & (D.answer_dir == p)).sum()) for p in sorted(D.answer_dir.unique(), key=lambda x: (len(x), x))}
                         for g in sorted(D.true_dir.unique(), key=lambda x: (len(x), x))},
           "by_target_kind": {f"{t}, {k}": acc(D[(D.target == t) & (D.kind == k)]) for t in ("room", "outside") for k in ("door", "open")
                              if ((D.target == t) & (D.kind == k)).any()},
           "by_difficulty": {d: acc(D[D.difficulty == d]) for d in ("small", "medium", "large")},
           "by_style": {s: acc(D[D.render_style == s]) for s in ("original", "clean")},
           "true_dir_share": {d: float((D.true_dir == d).mean()) for d in dirs4},
           "diagonal_true": int((~D.true_dir.isin(dirs4)).sum())}
    R = D[(D.target == "room") & D.true_dir.isin(dirs4)]
    res["centre_rule"] = {"n": int(len(R)), "acc_true_outlines": float((R.centre_rule == R.true_dir).mean()),
                          "model_acc_same_connections": float(R.correct.mean()),
                          "model_right_rule_wrong": int((R.correct & (R.centre_rule != R.true_dir)).sum()),
                          "model_wrong_rule_right": int((~R.correct & (R.centre_rule == R.true_dir)).sum())}
    fg, fp = [f for _, f in face_g], [f for _, f in face_p]
    res["facing"] = {"truth": {"n": len(fg), "share": float(np.mean(fg)) if fg else None},
                     "answer": {"n": len(fp), "share": float(np.mean(fp)) if fp else None}}
    # by room type (largest groups)
    top = D.room_type.value_counts().head(10).index
    res["by_room_type"] = {t: acc(D[D.room_type == t]) for t in top}
    out = os.path.join(ROOT, "reports", f"directions_{a.split}_{a.model}.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("images", "overall", "within_45", "degrees_off", "by_true_dir", "by_target_kind",
                                          "by_difficulty", "by_style", "centre_rule", "facing", "diagonal_true")}, indent=1, default=float))
    print("confusion (rows = true, cols = answer):")
    print(pd.DataFrame(res["confusion"]).T.to_string())


if __name__ == "__main__":
    main()

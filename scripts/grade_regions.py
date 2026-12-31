"""Region grade for graded models: credit for merged / split rooms (see src/floorgraph/regions.py).

    python scripts/grade_regions.py                                  # trained vs. untrained (format repaired), val and test
    python scripts/grade_regions.py --split test --models gpu4b_best

Reads the answers the official grader already parsed (runs/<split>/pred_<model>/<id>.json; cut-off answers
are empty there, as in the official grade) and writes:
  runs/<split>/regions_<model>.csv        one row per image
  reports/regions_<split>.json            means, pooled counts and paired tests, read by make_results_html.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from floorgraph.regions import COVER, REGION_IOU, grade_regions  # noqa: E402
from compare_models import cluster_bootstrap, holm  # noqa: E402

SUM_COLS = ["n_gt_rooms", "n_pred_rooms", "n_gt_matched", "n_gt_covered", "n_gt_credited", "n_pred_credited",
            "n_one_to_one", "n_merge", "n_merge_open", "n_split", "n_split_open", "n_complex", "n_complex_open",
            "n_gt_in_merge", "n_gt_in_merge_open", "n_gt_in_split", "n_gt_in_complex",
            "n_internal_open", "n_internal_door", "n_internal_pred_door", "n_set_gt_edges", "n_set_pred_edges", "n_set_edge_tp",
            "n_region_gt_edges", "n_region_pred_edges", "n_region_edge_tp"]
MEANS = ["room_f1", "region_f1", "type_acc", "region_type_acc", "edge_f1", "edge_f1_set", "region_edge_f1"]


def _load(path):
    if not os.path.exists(path):
        return {"rooms": []}
    with open(path) as fh:
        return json.load(fh)


def grade_model(split, slug):
    items = pd.read_csv(os.path.join(ROOT, "runs", split, "items.csv")).drop_duplicates("img_index")
    graded = pd.read_csv(os.path.join(ROOT, "runs", split, f"graded_{slug}.csv")).set_index("img_index")
    rows = []
    for it in items.itertuples():
        gt = _load(os.path.join(ROOT, "runs", split, "gt", f"{it.img_index:05d}.json"))
        pred = _load(os.path.join(ROOT, "runs", split, f"pred_{slug}", f"{it.img_index:05d}.json"))
        m = grade_regions(pred, gt)
        g = graded.loc[it.img_index]
        rows.append({"img_index": it.img_index, "sample_id": it.sample_id, "difficulty": it.difficulty,
                     "render_style": it.render_style, "cut_off": g.get("cut_off", 0),
                     "room_f1": g.room_f1, "type_acc": g.type_acc, "edge_f1": g.edge_f1, **m})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "runs", split, f"regions_{slug}.csv"), index=False)
    return df


def paired(x, y, clusters, rng):
    """Mean of y - x with a plan-level bootstrap CI and a Wilcoxon p-value, over images where both exist."""
    ok = x.notna() & y.notna()
    d = (y[ok] - x[ok]).to_numpy(float)
    out = {"n": int(ok.sum()), "mean_x": float(x[ok].mean()), "mean_y": float(y[ok].mean()), "diff": float(d.mean()),
           "better": int((d > 0).sum()), "same": int((d == 0).sum()), "worse": int((d < 0).sum())}
    out["ci"] = cluster_bootstrap(d, clusters[ok].to_numpy(), rng)
    out["p"] = float(wilcoxon(y[ok], x[ok]).pvalue) if (d != 0).any() else 1.0
    return out


def summarise(split, dfs, rng):
    res = {"split": split, "cover": COVER, "region_iou": REGION_IOU, "models": {}}
    for slug, df in dfs.items():
        tot = {c: int(df[c].sum()) for c in SUM_COLS}
        res["models"][slug] = {"means": {c: float(df[c].mean()) for c in MEANS}, "totals": tot,
                               "by_style": {s: {c: float(g[c].mean()) for c in MEANS} for s, g in df.groupby("render_style")},
                               "by_difficulty": {s: {c: float(g[c].mean()) for c in MEANS} for s, g in df.groupby("difficulty")}}
        # within-model: how much the region grade recovers over the same set comparison on one-to-one matches
        w = {"edge": paired(df.edge_f1_set, df.region_edge_f1, df.sample_id, rng),
             "rooms": paired(df.room_f1, df.region_f1, df.sample_id, rng)}
        ps = holm(np.array([v["p"] for v in w.values()]))
        for v, p in zip(w.values(), ps):
            v["p_holm"] = float(p)
        res["models"][slug]["recovered"] = w
    slugs = list(dfs)
    if len(slugs) == 2:
        a, b = slugs  # a = trained, b = baseline
        A, B = dfs[a].set_index("img_index"), dfs[b].set_index("img_index")
        common = A.index.intersection(B.index)
        A, B = A.loc[common], B.loc[common]
        cmp_ = {m: paired(B[m], A[m], A.sample_id, rng) for m in ("region_f1", "region_type_acc", "region_edge_f1")}
        ps = holm(np.array([v["p"] for v in cmp_.values()]))
        for v, p in zip(cmp_.values(), ps):
            v["p_holm"] = float(p)
        res["comparison"] = {"a": a, "b": b, "metrics": cmp_}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["val", "test"])
    ap.add_argument("--models", nargs="+", default=["gpu4b_best", "gpu4b_base_lenient"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for split in a.split:
        rng = np.random.default_rng(a.seed)
        dfs = {s: grade_model(split, s) for s in a.models
               if os.path.exists(os.path.join(ROOT, "runs", split, f"graded_{s}.csv"))}
        res = summarise(split, dfs, rng)
        path = os.path.join(ROOT, "reports", f"regions_{split}.json")
        with open(path, "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"== {split} -> {path}")
        for slug, r in res["models"].items():
            mm, t = r["means"], r["totals"]
            print(f"  {slug}: room F1 {mm['room_f1']:.3f} -> region F1 {mm['region_f1']:.3f}; "
                  f"edge F1 official {mm['edge_f1']:.3f}, set {mm['edge_f1_set']:.3f}, region {mm['region_edge_f1']:.3f}; types {mm['type_acc']:.3f} -> {mm['region_type_acc']:.3f}")
            print(f"    regions: {t['n_one_to_one']} one-to-one, {t['n_merge']} merges ({t['n_merge_open']} open-plan, "
                  f"{t['n_gt_in_merge']} true rooms, {t['n_gt_in_merge_open']} in open-plan ones), {t['n_split']} splits "
                  f"({t['n_split_open']} open), {t['n_complex']} complex; internal connections {t['n_internal_open']} open (excused) / "
                  f"{t['n_internal_door']} door (missed); answer doors inside a true room {t['n_internal_pred_door']}")
            print(f"    true rooms: matched {t['n_gt_matched']}, credited {t['n_gt_credited']}, covered at any granularity "
                  f"{t['n_gt_covered']} of {t['n_gt_rooms']}")
            for k, v in r["recovered"].items():
                print(f"    recovered {k}: {v['mean_x']:.3f} -> {v['mean_y']:.3f} ({v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]), "
                      f"better/same/worse {v['better']}/{v['same']}/{v['worse']}, p_holm {v['p_holm']:.2g}")
        if "comparison" in res:
            for k, v in res["comparison"]["metrics"].items():
                print(f"  {res['comparison']['a']} vs {res['comparison']['b']} {k}: {v['mean_x']:.3f} -> {v['mean_y']:.3f} "
                      f"(n={v['n']}, {v['diff']:+.3f}), p_holm {v['p_holm']:.2g}")


if __name__ == "__main__":
    main()

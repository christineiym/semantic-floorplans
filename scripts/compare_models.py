"""Compare two graded models on the same images: paired tests, bootstrap intervals, failure types.

    python scripts/compare_models.py                     # trained (gpu4b_best) vs. untrained (gpu4b_base) on val
    python scripts/compare_models.py --split test        # the same on the held-out test set

Also writes a "lenient" re-grade of the second model, which repairs two format mistakes before grading
(a bare list of rooms instead of {"rooms": [...]}, and polygons written as flat number lists), to show
how much of its score is lost to format alone. The strict grade stays the official one.

Outputs: reports/compare_<a>_vs_<b>_<split>.json (read by make_results_html.py and make_inspector_html.py)
and runs/<split>/out_<b>_lenient.csv plus its graded files.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from floorgraph.grader import is_cut_off  # noqa: E402

# primary: region grade (rooms grouped by location; see src/floorgraph/regions.py)
METRICS_REGION = [("parse_ok", "Valid JSON answer"), ("region_precision", "Room precision"), ("region_recall", "Room recall"),
                  ("region_f1", "Rooms found (F1)"), ("region_type_acc", "Room type correct"),
                  ("region_edge_precision", "Connection precision"), ("region_edge_recall", "Connection recall"),
                  ("region_edge_f1", "Connections (F1)")]
# secondary: one-to-one matching (also the only source of shape overlap, door/open, direction and order)
METRICS = [("parse_ok", "Valid JSON answer"), ("room_precision", "Room precision"), ("room_recall", "Room recall"),
           ("room_f1", "Rooms found (F1)"), ("room_miou", "Room shape overlap (IoU)"), ("type_acc", "Room type correct"),
           ("edge_f1", "Connections (F1)"), ("edge_kind_acc", "Door vs. open correct"), ("dir_acc", "Side direction correct"),
           ("order_acc", "Neighbour order correct")]
B = 10_000


# ------------------------------------------------------------------ lenient re-parse

def _first_json(raw: str):
    s = re.sub(r"```(?:json)?", "", raw)
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        return None, "no JSON"
    st = min(starts)
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(s[st:])
        return obj, None
    except json.JSONDecodeError as e:
        return None, f"invalid JSON ({e.msg})"


def _fix_poly(p):
    if not isinstance(p, list):
        return p
    flat = []
    for v in p:
        if isinstance(v, (list, tuple)):
            flat.extend(v)
        else:
            flat.append(v)
    if len(flat) % 2 or not all(isinstance(v, (int, float)) for v in flat):
        return p
    return [[flat[i], flat[i + 1]] for i in range(0, len(flat), 2)]


def classify_and_repair(raw: str, finish: str | None):
    """(category, repaired JSON string or None). Categories describe the strict-grade outcome."""
    if is_cut_off(raw, finish):
        return "cut off", None
    obj, err = _first_json(raw)
    if obj is None:
        return err if err == "no JSON" else "invalid JSON syntax", None
    cat = "ok"
    if isinstance(obj, list):
        obj, cat = {"rooms": obj}, "bare list of rooms (no {\"rooms\": ...} wrapper)"
    if not isinstance(obj, dict) or not isinstance(obj.get("rooms"), list):
        return "JSON without a rooms list", None
    flat = 0
    for r in obj["rooms"]:
        if isinstance(r, dict) and "polygon" in r:
            fixed = _fix_poly(r["polygon"])
            if fixed != r["polygon"]:
                flat += 1
                r["polygon"] = fixed
    if flat and cat == "ok":
        cat = "polygons as flat number lists"
    return cat, json.dumps(obj)


# ------------------------------------------------------------------ statistics

def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def cluster_bootstrap(diff, clusters, rng):
    """95% CI for the mean paired difference, resampling plans (each plan appears in both styles)."""
    df = pd.DataFrame({"d": diff, "c": clusters})
    groups = [g.d.to_numpy() for _, g in df.groupby("c")]
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    idx = rng.integers(0, len(groups), size=(B, len(groups)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(split, a, b, rng):
    """Paired comparison under both gradings: rows (region grade) and rows_one (one-to-one)."""
    out = _compare(split, a, b, rng, METRICS_REGION)
    one = _compare(split, a, b, rng, METRICS)
    out["rows_one"] = one["rows"]
    return out


def _compare(split, a, b, rng, metrics):
    ga = pd.read_csv(os.path.join(ROOT, "runs", split, f"graded_{a}.csv")).set_index("img_index")
    gb = pd.read_csv(os.path.join(ROOT, "runs", split, f"graded_{b}.csv")).set_index("img_index")
    common = ga.index.intersection(gb.index)
    ga, gb = ga.loc[common], gb.loc[common]
    rows = []
    for m, name in metrics:
        x, y = gb[m], ga[m]  # x = second model (baseline), y = first model (trained)
        ok = x.notna() & y.notna()
        xs, ys = x[ok].to_numpy(float), y[ok].to_numpy(float)
        d = ys - xs
        row = {"metric": m, "name": name, "n": int(ok.sum()), "mean_b": float(x.mean()) if x.notna().any() else None,
               "n_b": int(x.notna().sum()), "mean_a": float(y.mean()), "n_a": int(y.notna().sum()),
               "mean_b_paired": float(xs.mean()) if len(xs) else None, "mean_a_paired": float(ys.mean()) if len(ys) else None,
               "diff": float(d.mean()) if len(d) else None,
               "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum())}
        if len(d) >= 5:
            row["ci"] = cluster_bootstrap(d, ga.loc[ok[ok].index, "sample_id"].to_numpy(), rng)
            if m == "parse_ok":
                n_dis = row["wins"] + row["losses"]
                row["test"] = "exact McNemar"
                row["p"] = float(binomtest(row["wins"], n_dis, 0.5).pvalue) if n_dis else 1.0
            elif (d != 0).sum() >= 1:
                row["test"] = "Wilcoxon signed-rank"
                row["p"] = float(wilcoxon(ys, xs, zero_method="wilcox", alternative="two-sided").pvalue)
            else:
                row["test"], row["p"] = "Wilcoxon signed-rank", 1.0
            # effect size: matched-pairs rank-biserial correlation
            nz = d[d != 0]
            if len(nz):
                from scipy.stats import rankdata
                rk = rankdata(np.abs(nz))
                row["rank_biserial"] = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum())
        rows.append(row)
    tested = [r for r in rows if "p" in r]
    for r, padj in zip(tested, holm(np.array([r["p"] for r in tested]))):
        r["p_holm"] = float(padj)
    # pooled room-level counts
    pooled = {}
    for lab, g in (("a", ga), ("b", gb)):
        tp = (g.room_recall * g.n_gt_rooms).sum()
        pooled[lab] = {"gt_rooms": int(g.n_gt_rooms.sum()), "pred_rooms": int(g.n_pred_rooms.sum()), "matched": int(round(tp)),
                       "gt_edges": int(g.n_gt_edges.sum()), "pred_edges": int(g.n_pred_edges.sum()), "edge_tp": int(g.n_edge_tp.sum()),
                       "credited": int(g.n_gt_credited.sum()), "region_gt_edges": int(g.n_region_gt_edges.sum()),
                       "region_pred_edges": int(g.n_region_pred_edges.sum()), "region_edge_tp": int(g.n_region_edge_tp.sum())}
    # by style and difficulty
    strata = []
    for (dif, sty), _ in ga.groupby(["difficulty", "render_style"]):
        sel = (ga.difficulty == dif) & (ga.render_style == sty)
        strata.append({"difficulty": dif, "style": sty, "n": int(sel.sum()),
                       **{f"{m}_{k}": (float(g.loc[sel, m].mean()) if g.loc[sel, m].notna().any() else None)
                          for m in ("region_f1", "region_edge_f1", "room_f1", "type_acc", "edge_f1", "parse_ok") for k, g in (("a", ga), ("b", gb))}})
    return {"n_images": int(len(common)), "n_plans": int(ga.sample_id.nunique()), "rows": rows, "pooled": pooled, "strata": strata}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="gpu4b_best", help="first model (the trained one)")
    ap.add_argument("--b", default="gpu4b_base", help="second model (the baseline)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out_b = pd.read_csv(os.path.join(ROOT, "runs", a.split, f"out_{a.b}.csv"))
    cats, repaired = [], []
    for r in out_b.itertuples():
        raw = "" if pd.isna(r.raw_response) else str(r.raw_response)
        cat, fixed = classify_and_repair(raw, getattr(r, "finish_reason", None))
        cats.append({"id": int(r.id), "category": cat})
        repaired.append(fixed if fixed is not None else raw)
    len_slug = f"{a.b}_lenient"
    lo = out_b.copy()
    lo["raw_response"] = repaired
    lo.to_csv(os.path.join(ROOT, "runs", a.split, f"out_{len_slug}.csv"), index=False)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_benchmark.py"), "grade", "--out",
                    os.path.join(ROOT, "runs", a.split), "--model", len_slug], check=True, stdout=subprocess.DEVNULL)
    # also classify the trained model's answers, for the same table
    out_a = pd.read_csv(os.path.join(ROOT, "runs", a.split, f"out_{a.a}.csv"))
    cats_a = [classify_and_repair("" if pd.isna(r.raw_response) else str(r.raw_response), getattr(r, "finish_reason", None))[0]
              for r in out_a.itertuples()]
    res = {"a": a.a, "b": a.b, "split": a.split, "bootstrap": B, "seed": a.seed,
           "strict": compare(a.split, a.a, a.b, rng), "lenient": compare(a.split, a.a, len_slug, rng),
           "format_b": pd.Series([c["category"] for c in cats]).value_counts().to_dict(),
           "format_a": pd.Series(cats_a).value_counts().to_dict(),
           "format_b_by_id": {c["id"]: c["category"] for c in cats}}
    path = os.path.join(ROOT, "reports", f"compare_{a.a}_vs_{a.b}_{a.split}.json")
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"wrote {path}")
    print("format of", a.b, res["format_b"])
    print("format of", a.a, res["format_a"])
    for mode in ("strict", "lenient"):
        print(f"\n== {mode}: {a.a} vs {a.b} ({res[mode]['n_images']} images, {res[mode]['n_plans']} plans)")
        for r in res[mode]["rows"] + [{"name": "-- one-to-one --", "n": 0, "mean_b_paired": None, "mean_a_paired": None, "diff": None,
                                       "wins": 0, "ties": 0, "losses": 0}] + res[mode]["rows_one"]:
            ci = r.get("ci")
            print(f"{r['name']:28s} n={r['n']:2d}  base {r['mean_b_paired'] if r['mean_b_paired'] is not None else float('nan'):.3f}  "
                  f"trained {r['mean_a_paired'] if r['mean_a_paired'] is not None else float('nan'):.3f}  "
                  f"diff {r['diff'] if r['diff'] is not None else float('nan'):+.3f}  "
                  f"CI {('[%.3f, %.3f]' % ci) if ci else '-':18s} W/T/L {r['wins']}/{r['ties']}/{r['losses']}  "
                  f"p {r.get('p', float('nan')):.2g}  holm {r.get('p_holm', float('nan')):.2g}  rb {r.get('rank_biserial', float('nan')):.2f}")
        print("pooled", res[mode]["pooled"])


if __name__ == "__main__":
    main()

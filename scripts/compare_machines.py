"""Compare the same model run on the Mac (MLX, bf16) and on the 3080 (transformers, 4-bit) on one split.

    python scripts/compare_machines.py --split test

Pairs (Mac vs. 3080): trained (mac_merged vs gpu4b_best), untrained strict (mac_base vs gpu4b_base),
untrained format-repaired (mac_base_lenient vs gpu4b_base_lenient; made by compare_models.py), trained with the
4-bit-matched merge (mac_merged_nf4 vs gpu4b_best), and the two Mac merges against each other (in that pair "3080"
in column names means the plain bf16 merge).
Writes reports/machines_<split>.json and runs/<split>/machines_<pair>.csv (per image, with text similarity).
"""
import argparse
import difflib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from compare_models import compare  # noqa: E402
from floorgraph.grader import is_cut_off  # noqa: E402

PAIRS = [("trained", "mac_merged", "gpu4b_best"), ("untrained_strict", "mac_base", "gpu4b_base"),
         ("untrained_lenient", "mac_base_lenient", "gpu4b_base_lenient"),
         # trained model merged into an NF4-rounded base (scripts/merge_adapter.py --match-4bit); the last pair is Mac vs Mac
         ("trained_nf4", "mac_merged_nf4", "gpu4b_best"), ("nf4_vs_bf16_merge", "mac_merged_nf4", "mac_merged")]


def per_image(split, mac, ref):
    d = os.path.join(ROOT, "runs", split)
    om = pd.read_csv(f"{d}/out_{mac}.csv").drop_duplicates("id", keep="last").set_index("id")
    orf = pd.read_csv(f"{d}/out_{ref}.csv").drop_duplicates("id", keep="last").set_index("id")
    gm = pd.read_csv(f"{d}/graded_{mac}.csv").set_index("img_index")
    gr = pd.read_csv(f"{d}/graded_{ref}.csv").set_index("img_index")
    rows = []
    for i in gm.index.intersection(gr.index):
        a, b = str(om.loc[i, "raw_response"]), str(orf.loc[i, "raw_response"])
        rows.append({"img": i, "difficulty": gm.loc[i, "difficulty"], "style": gm.loc[i, "render_style"],
                     "n_gt_rooms": int(gm.loc[i, "n_gt_rooms"]), "identical": a == b,
                     "text_similarity": difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(),
                     "tokens_mac": int(om.loc[i, "generation_tokens"]), "tokens_3080": int(orf.loc[i, "generation_tokens"]),
                     "cut_mac": bool(is_cut_off(a, om.loc[i].get("finish_reason"))),
                     "cut_3080": bool(is_cut_off(b, orf.loc[i].get("finish_reason"))),
                     **{f"{m}_{s}": g.loc[i, m] for m in ("parse_ok", "region_f1", "region_edge_f1", "region_type_acc", "room_f1", "edge_f1")
                        for s, g in (("mac", gm), ("3080", gr))}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = {}
    for name, mac, ref in PAIRS:
        if not all(os.path.exists(os.path.join(ROOT, "runs", a.split, f"graded_{m}.csv")) for m in (mac, ref)):
            print(f"skip {name}: not graded"); continue
        res = compare(a.split, mac, ref, rng)  # "a" = Mac, "b" = 3080; diff = Mac - 3080
        df = per_image(a.split, mac, ref)
        df.to_csv(os.path.join(ROOT, "runs", a.split, f"machines_{name}.csv"), index=False)
        df["d_room"] = df.region_f1_mac - df.region_f1_3080
        df["d_edge"] = df.region_edge_f1_mac - df.region_edge_f1_3080
        by_size = df.groupby("difficulty").agg(n=("img", "size"), sim=("text_similarity", "mean"),
                                               room_mac=("region_f1_mac", "mean"), room_3080=("region_f1_3080", "mean"),
                                               edge_mac=("region_edge_f1_mac", "mean"), edge_3080=("region_edge_f1_3080", "mean"),
                                               tok_mac=("tokens_mac", "mean"), tok_3080=("tokens_3080", "mean"),
                                               cut_mac=("cut_mac", "sum"), cut_3080=("cut_3080", "sum"))
        res["machine"] = {
            "identical": int(df.identical.sum()), "text_similarity_mean": float(df.text_similarity.mean()),
            "cut_mac": int(df.cut_mac.sum()), "cut_3080": int(df.cut_3080.sum()),
            "by_size": json.loads(by_size.reset_index().to_json(orient="records")),
            "corr_sim_absdiff_edge": float(np.corrcoef(df.text_similarity, df.d_edge.abs())[0, 1]),
            "big_diffs": json.loads(df.loc[df.d_edge.abs() >= 0.3, ["img", "difficulty", "style", "text_similarity", "cut_mac", "cut_3080",
                                                                      "region_f1_mac", "region_f1_3080", "region_edge_f1_mac",
                                                                      "region_edge_f1_3080"]].to_json(orient="records")),
        }
        out[name] = res
        print(f"\n== {name}: {mac} (Mac) vs {ref} (3080)")
        for r in res["rows"] + [{"name": "-- one-to-one --"}] + res["rows_one"]:
            if "n" not in r:
                print(r["name"]); continue
            ci = f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" if "ci" in r else "-"
            print(f"  {r['name']:26s} n={r['n']:3d} mac {r['mean_a_paired'] or 0:.3f} 3080 {r['mean_b_paired'] or 0:.3f} "
                  f"diff {r['diff'] or 0:+.3f} {ci:18s} M/T/3 {r['wins']}/{r['ties']}/{r['losses']} p {r.get('p', float('nan')):.3g} "
                  f"holm {r.get('p_holm', float('nan')):.3g}")
        print("  ", {k: v for k, v in res["machine"].items() if k not in ("by_size", "big_diffs")})
        print(by_size.round(3).to_string())
        print("  big connection diffs (|d| >= 0.3):", len(res["machine"]["big_diffs"]))
    with open(os.path.join(ROOT, "reports", f"machines_{a.split}.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()

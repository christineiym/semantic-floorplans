"""Grade the GPT-5.5 pilot answers (scripts/openrouter_run.py) and compare them with the trained and untrained Qwen3.5-4B
on the same test images.

    python scripts/gpt55_pilot_eval.py

Reads runs/test/out_gpt55_pilot*.csv (and their .costs.csv). GPT-5.5 answers are graded as written and, like the
untrained model in the main report, format repaired (they never needed it in the pilot). Comparison models come from
the existing graded files: gpu4b_best (trained) and gpu4b_base_lenient (untrained, format repaired).
Writes runs/test/graded_gpt55_pilot.csv and reports/gpt55_pilot.json.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from compare_models import classify_and_repair  # noqa: E402
from floorgraph.grader import grade_pair, validate_task  # noqa: E402
from floorgraph.regions import grade_regions  # noqa: E402
from sightline.graders import Grader  # noqa: E402

KEYS = ["region_f1", "region_type_acc", "region_edge_f1", "room_f1", "room_miou", "edge_f1", "dir_acc"]


def main():
    items = pd.read_csv(os.path.join(ROOT, "runs", "test", "items.csv")).drop_duplicates("img_index").set_index("img_index")
    outs = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "runs", "test", "out_gpt55_pilot*.csv"))) if ".costs." not in f]
    costs = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "runs", "test", "out_gpt55_pilot*.csv.costs.csv")))]
    O = pd.concat(outs).drop_duplicates("id", keep="last").set_index("id")
    C = pd.concat(costs).drop_duplicates("id", keep="last").set_index("id")
    tr = pd.read_csv(os.path.join(ROOT, "runs", "test", "graded_gpu4b_best.csv")).set_index("img_index")
    un = pd.read_csv(os.path.join(ROOT, "runs", "test", "graded_gpu4b_base_lenient.csv")).set_index("img_index")
    rows = []
    for i, r in O.iterrows():
        gt = validate_task(json.load(open(items.loc[i, "gt_path"])))[0]
        raw = "" if pd.isna(r.raw_response) else str(r.raw_response)
        fmt, fixed = classify_and_repair(raw, r.finish_reason)
        task = validate_task(json.loads(fixed) if fixed else (Grader.response_to_JSON_object(raw) or {}))[0]
        m, rm = grade_pair(task, gt), grade_regions(task, gt)
        row = {"img_index": int(i), "difficulty": items.loc[i, "difficulty"], "style": items.loc[i, "render_style"],
               "n_rooms": int(items.loc[i, "n_rooms"]), "n_edges": int(items.loc[i, "n_edges"]), "format": fmt,
               "answer_rooms": len(task["rooms"]), "cost": float(C.loc[i, "cost"]), "seconds": float(C.loc[i, "seconds"]),
               "output_tokens": int(C.loc[i, "completion_tokens"]), "reasoning_tokens": int(C.loc[i, "reasoning_tokens"]),
               "credited": rm["n_gt_credited"]}
        for k in KEYS:
            row[f"gpt_{k}"] = rm.get(k, m.get(k, np.nan)) if k.startswith("region") else m.get(k, np.nan)
            row[f"trained_{k}"] = tr.loc[i, k] if k in tr.columns else np.nan
            row[f"untrained_{k}"] = un.loc[i, k] if k in un.columns else np.nan
        row["trained_credited"], row["untrained_credited"] = int(tr.loc[i, "n_gt_credited"]), int(un.loc[i, "n_gt_credited"])
        rows.append(row)
    D = pd.DataFrame(rows).sort_values(["n_rooms", "img_index"])
    D.to_csv(os.path.join(ROOT, "runs", "test", "graded_gpt55_pilot.csv"), index=False)
    D["complexity"] = pd.cut(D.n_rooms, [0, 8, 14, 100], labels=["4-8 rooms", "9-14 rooms", "15+ rooms"])
    means = {f"{who}_{k}": float(D[f"{who}_{k}"].mean()) for who in ("gpt", "trained", "untrained") for k in KEYS}
    tests = {}
    for k in ("region_f1", "region_edge_f1", "room_f1"):
        for other in ("trained", "untrained"):
            d = (D[f"gpt_{k}"] - D[f"{other}_{k}"]).to_numpy()
            ok = ~np.isnan(d)
            tests[f"{k}_vs_{other}"] = {"gpt_better": int((d[ok] > 0).sum()), "same": int((d[ok] == 0).sum()), "gpt_worse": int((d[ok] < 0).sum()),
                                        "mean_diff": float(d[ok].mean()),
                                        "p": float(wilcoxon(d[ok]).pvalue) if (d[ok] != 0).sum() >= 1 else 1.0}
    by = D.groupby("complexity", observed=True).agg(images=("img_index", "size"), rooms=("n_rooms", "mean"), cost=("cost", "mean"),
                                                     reasoning=("reasoning_tokens", "mean"),
                                                     gpt_rooms=("gpt_region_f1", "mean"), trained_rooms=("trained_region_f1", "mean"),
                                                     untrained_rooms=("untrained_region_f1", "mean"),
                                                     gpt_conn=("gpt_region_edge_f1", "mean"), trained_conn=("trained_region_edge_f1", "mean"),
                                                     untrained_conn=("untrained_region_edge_f1", "mean")).reset_index()
    res = {"images": len(D), "ids": D.img_index.tolist(), "cost_total": float(D.cost.sum()), "cost_mean": float(D.cost.mean()),
           "cost_min": float(D.cost.min()), "cost_max": float(D.cost.max()), "reasoning_mean": float(D.reasoning_tokens.mean()),
           "output_mean": float(D.output_tokens.mean()), "seconds_mean": float(D.seconds.mean()),
           "formats": D.format.value_counts().to_dict(), "credited": {w: int(D[c].sum()) for w, c in
                                                                      (("gpt", "credited"), ("trained", "trained_credited"), ("untrained", "untrained_credited"))},
           "true_rooms": int(D.n_rooms.sum()), "means": means, "tests": tests,
           "by_complexity": json.loads(by.to_json(orient="records")), "per_image": json.loads(D.drop(columns="complexity").to_json(orient="records")),
           "full_test_projection": float(D.cost.mean() * 150)}
    json.dump(res, open(os.path.join(ROOT, "reports", "gpt55_pilot.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 250)
    print(D[["img_index", "difficulty", "style", "n_rooms", "format", "answer_rooms", "cost", "gpt_region_f1", "trained_region_f1",
             "untrained_region_f1", "gpt_region_edge_f1", "trained_region_edge_f1", "gpt_room_miou", "gpt_region_type_acc"]].round(2).to_string(index=False))
    print(by.round(3).to_string(index=False))
    print(json.dumps({k: res[k] for k in ("cost_total", "cost_mean", "formats", "credited", "true_rooms", "tests", "full_test_projection")}, indent=1))
    print({k: round(v, 3) for k, v in means.items()})


if __name__ == "__main__":
    main()

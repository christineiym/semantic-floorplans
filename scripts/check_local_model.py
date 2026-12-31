"""Compare the merged MLX model's answers on the Mac with the original (3080) answers on the same images.

    python scripts/check_local_model.py --mac runs/val/out_mac_merged.csv --ref runs/val/out_gpu4b_best.csv --split val

For each image: both answers graded against ground truth, plus how similar the two raw answers are.
"""
import argparse
import difflib
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from floorgraph.grader import grade_pair, is_cut_off, validate_task  # noqa: E402
from sightline.graders import Grader  # noqa: E402
import json  # noqa: E402

KEYS = ["room_f1", "room_miou", "type_acc", "edge_f1", "dir_acc"]


def score(raw, finish, gt):
    raw = "" if pd.isna(raw) else str(raw)
    task, _ = validate_task(Grader.response_to_JSON_object(raw) if raw and not is_cut_off(raw, finish) else {})
    return grade_pair(task, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mac", default="runs/val/out_mac_merged.csv")
    ap.add_argument("--ref", default="runs/val/out_gpu4b_best.csv")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    mac = pd.read_csv(os.path.join(ROOT, a.mac)).drop_duplicates("id", keep="last").set_index("id")
    ref = pd.read_csv(os.path.join(ROOT, a.ref)).drop_duplicates("id", keep="last").set_index("id")
    items = pd.read_csv(os.path.join(ROOT, "runs", a.split, "items.csv")).drop_duplicates("img_index").set_index("img_index")
    rows = []
    for i in mac.index:
        gt = json.load(open(items.loc[i, "gt_path"]))
        sm = score(mac.loc[i, "raw_response"], mac.loc[i].get("finish_reason"), gt)
        sr = score(ref.loc[i, "raw_response"], ref.loc[i].get("finish_reason"), gt)
        sim = difflib.SequenceMatcher(None, str(mac.loc[i, "raw_response"]), str(ref.loc[i, "raw_response"]), autojunk=False).ratio()
        rows.append({"img": i, "difficulty": items.loc[i, "difficulty"], "style": items.loc[i, "render_style"],
                     "identical": str(mac.loc[i, "raw_response"]) == str(ref.loc[i, "raw_response"]), "text_similarity": round(sim, 3),
                     "tokens_mac": int(mac.loc[i, "generation_tokens"]), "tokens_3080": int(ref.loc[i, "generation_tokens"]),
                     **{f"{k}_mac": sm[k] for k in KEYS}, **{f"{k}_3080": sr[k] for k in KEYS}})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df[["img", "difficulty", "style", "identical", "text_similarity", "tokens_mac", "tokens_3080"] +
             [f"{k}_{s}" for k in ("room_f1", "type_acc", "edge_f1") for s in ("mac", "3080")]].round(3).to_string(index=False))
    print("\nmeans (Mac vs 3080):")
    for k in KEYS:
        print(f"  {k:10s} {np.nanmean(df[k + '_mac']):.3f}  vs  {np.nanmean(df[k + '_3080']):.3f}")
    print(f"  identical answers: {df.identical.sum()} of {len(df)}; mean text similarity {df.text_similarity.mean():.3f}")
    df.to_csv(os.path.join(ROOT, "runs", a.split, "check_mac_vs_3080.csv"), index=False)


if __name__ == "__main__":
    main()

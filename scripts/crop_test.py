"""Crop test on CubiCasa test plans: does cutting a plan into tiles give better drafts? Run on the 3080.

    python scripts/crop_test.py build     # tiles + references here, archive for the 3080 in dist/
    # ... on the 3080: unpack, ./crop_test.sh, copy preds/crop_test.csv back to runs/crop_test/ ...
    python scripts/crop_test.py import    # answers -> drafts, then the zoom report

Plans: large and medium test images, distinct plans, both styles (--large / --medium). Grids: 2x2 and 3x3 as cut
(fewer rooms per image, same detail, since CubiCasa images are already 1,024 px) and 2x2up / 3x3up (enlarged to
1,024 px: more detail too). The whole plan (1x1) is not re-run: its answer is the trained model's 3080 test answer
(runs/test/out_gpu4b_best.csv), produced by the same setup.

The reference for every tile is the plan's ground truth (converted to the annotator's format), clipped by
tools/annotator/zoom_report.py exactly as a hand correction would be. Everything stays under runs/crop_test/
(gitignored); the archive goes to dist/ (gitignored).
"""
import argparse
import csv
import io
import json
import os
import sys
import tarfile
import time

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from convert import from_task  # noqa: E402
from make_crops import cut, write_index  # noqa: E402

OUT = os.path.join(ROOT, "runs", "crop_test")
TREE = os.path.join(OUT, "zoom_test")
GRIDS = [("2x2", False), ("3x3", False), ("2x2", True), ("3x3", True)]

RUN_SH = r"""#!/usr/bin/env bash
# Crop test: the trained model (best checkpoint, 4-bit, same as the benchmark) on every tile in crop_test/.
# Runs in the background and resumes where it stopped. Progress: ./status.sh   Stop: ./stop.sh predict
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p preds
if [ -f preds/predict.pid ] && kill -0 "$(cat preds/predict.pid)" 2>/dev/null; then
  echo "A prediction is already running (process $(cat preds/predict.pid)). See ./status.sh"; exit 1; fi
if [ -f runs/lora_4b/train.pid ] && kill -0 "$(cat runs/lora_4b/train.pid)" 2>/dev/null; then
  echo "Training is running; the GPU can't do both."; exit 1; fi
AD=runs/lora_4b/best_val_loss
[ -f "$AD/adapter_config.json" ] || { echo "No checkpoint at $AD"; exit 1; }
[ -f data/prompts.json ] || { echo "data/prompts.json missing: unpack this in the training folder"; exit 1; }
cat > preds/_crop_job.sh <<JOB
#!/usr/bin/env bash
cd "$(pwd)"
echo "[crop test] started \$(date)"
.venv/bin/python -u predict.py --adapter $AD --items crop_test/items.csv --out preds/crop_test.csv "\$@" \
  && echo "[crop test] done \$(date)" || { echo "[crop test] FAILED \$(date)"; exit 1; }
JOB
chmod +x preds/_crop_job.sh
if command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep:idle --who=floorplan --why=check true >/dev/null 2>&1; then
  RUN=(systemd-inhibit --what=sleep:idle --who=floorplan-crop --why="crop test" preds/_crop_job.sh "$@")
else RUN=(preds/_crop_job.sh "$@"); fi
nohup setsid "${RUN[@]}" >> preds/crop_test.log 2>&1 < /dev/null &
echo $! > preds/predict.pid
echo "Crop test started in the background (process $(cat preds/predict.pid)): __N__ tiles."
echo "Log: preds/crop_test.log    Progress: ./status.sh    Stop: ./stop.sh predict"
"""


def pick(items, difficulty, n):
    """n images of distinct plans, half per style, spread over room counts (largest included)."""
    d = items[items.difficulty == difficulty].sort_values(["n_rooms", "img_index"], ascending=[False, True])
    chosen, plans = [], set()
    for style in ("original", "clean"):
        cand = d[(d.render_style == style) & ~d.sample_id.isin(plans)]
        k = n // 2 + (n % 2 if style == "original" else 0)
        idx = np.unique(np.linspace(0, len(cand) - 1, k).round().astype(int))
        for _, r in cand.iloc[idx].iterrows():
            chosen.append(r)
            plans.add(r.sample_id)
    return chosen


def build(a):
    items = pd.read_csv(os.path.join(ROOT, "runs", "test", "items.csv")).drop_duplicates("img_index")
    best = pd.read_csv(os.path.join(ROOT, "runs", "test", "out_gpu4b_best.csv")).drop_duplicates("id", keep="last").set_index("id")
    chosen = pick(items, "large", a.large) + pick(items, "medium", a.medium)
    os.makedirs(TREE, exist_ok=True)
    rows, plans = [], []
    for r in chosen:
        plan = f"cc{int(r.img_index):03d}"
        W, H = Image.open(r.image_path).size
        src = os.path.join(OUT, "originals", f"{plan}.png")
        os.makedirs(os.path.dirname(src), exist_ok=True)
        Image.open(r.image_path).save(src)
        # whole plan: reference (ground truth, editable format) and the existing 3080 answer as its draft
        whole = os.path.join(TREE, plan, "1x1")
        write_index(whole, [cut(src, "1x1", 0.0, whole)])
        ann = os.path.join(whole, "annotations")
        os.makedirs(ann, exist_ok=True)
        with open(os.path.join(ann, f"{plan}__1x1.edit.json"), "w") as fh:
            json.dump({**from_task(json.load(open(r.gt_path)), W, H), "status": "done", "source": "CubiCasa ground truth"}, fh)
        b = best.loc[int(r.img_index)]
        with open(os.path.join(ann, f"{plan}__1x1.draft.json"), "w") as fh:
            json.dump({"image": f"{plan}__1x1.png", "model": "gpu4b_best (3080 test run)", "raw": b.raw_response, "task": None,
                       "finish_reason": b.finish_reason, "generation_tokens": int(b.generation_tokens),
                       "seconds": round(float(b.end_time) - float(b.start_time), 1)}, fh)
        plans.append({"plan": plan, "img_index": int(r.img_index), "difficulty": r.difficulty, "style": r.render_style,
                      "n_rooms": int(r.n_rooms), "sample_id": r.sample_id})
        # tiles
        for grid, up in GRIDS:
            gdir = os.path.join(TREE, plan, grid + ("up" if up else ""))
            e = cut(src, grid, a.overlap, gdir, up)
            write_index(gdir, [e])
            for t in e["tiles"]:
                rows.append({"img_index": len(rows), "image": f"images/{t['image']}", "tile": t["image"],
                             "folder": os.path.relpath(gdir, TREE)})
    pd.DataFrame(plans).to_csv(os.path.join(OUT, "plans.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "tiles_index.csv"), index=False)
    # archive: crop_test/items.csv + crop_test/images/*.png + crop_test.sh, unpacked in the training folder
    os.makedirs(a.dist, exist_ok=True)
    tar_path = os.path.join(a.dist, "floorplan_crop_test.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        def add_bytes(name, data, mode=0o644):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), int(time.time()), mode
            tf.addfile(ti, io.BytesIO(data))
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["img_index", "image"])
        for r in rows:
            w.writerow([r["img_index"], r["image"]])
        add_bytes("crop_test/items.csv", buf.getvalue().encode())
        for r in rows:
            tf.add(os.path.join(TREE, r["folder"], r["tile"]), arcname=f"crop_test/{r['image']}")
        add_bytes("crop_test.sh", RUN_SH.replace("__N__", str(len(rows))).encode(), 0o755)
    print(f"{len(plans)} plans ({a.large} large, {a.medium} medium), {len(rows)} tiles")
    print(pd.DataFrame(plans).to_string(index=False))
    print(f"archive: {tar_path} ({os.path.getsize(tar_path) / 1e6:.1f} MB)")


def do_import(a):
    idx = pd.read_csv(os.path.join(OUT, "tiles_index.csv")).set_index("img_index")
    preds = pd.read_csv(a.preds).drop_duplicates("id", keep="last")
    n = 0
    for _, p in preds.iterrows():
        t = idx.loc[int(p.id)]
        ann = os.path.join(TREE, t.folder, "annotations")
        os.makedirs(ann, exist_ok=True)
        with open(os.path.join(ann, os.path.splitext(t.tile)[0] + ".draft.json"), "w") as fh:
            json.dump({"image": t.tile, "model": "gpu4b_best (3080, crop test)", "raw": p.raw_response, "task": None,
                       "finish_reason": p.finish_reason, "generation_tokens": int(p.generation_tokens),
                       "seconds": round(float(p.end_time) - float(p.start_time), 1)}, fh)
        n += 1
    print(f"imported {n} of {len(idx)} tile answers")
    import subprocess
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "annotator", "zoom_report.py"), "--root", TREE], check=True)
    # across plans: mean per grid and plan size
    S = pd.read_csv(os.path.join(TREE, "zoom_summary.csv")).merge(pd.read_csv(os.path.join(OUT, "plans.csv")), on="plan")
    cols = ["rooms_found_whole_plan", "region_f1", "region_type_acc", "region_edge_f1", "room_f1", "edge_f1", "cut_off", "minutes"]
    G = S.groupby(["difficulty", "grid"])[cols].mean().round(3)
    G.insert(0, "plans", S.groupby(["difficulty", "grid"]).size())
    G.to_csv(os.path.join(OUT, "crop_summary.csv"))
    print("\nMean over plans, per plan size and grid:")
    print(G.to_string())
    print("\nPooled over tiles (reports/crop_test.json):")
    summarize()


def _f1(p, r):
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def pooled(d):
    """Pool counts over tiles: rooms and connections (region grade), types, one-to-one connections."""
    rp = d.n_pred_credited.sum() / max(d.n_pred_rooms.sum(), 1)
    rr = d.n_gt_credited.sum() / max(d.n_ref_rooms.sum(), 1)
    ep = d.n_region_edge_tp.sum() / max(d.n_region_pred_edges.sum(), 1)
    er = d.n_region_edge_tp.sum() / max(d.n_region_gt_edges.sum(), 1)
    op = d.n_edge_tp.sum() / max(d.n_pred_edges.sum(), 1)
    orr = d.n_edge_tp.sum() / max(d.n_gt_edges.sum(), 1)
    return {"tiles": int(len(d)), "ref_rooms_in_tiles": int(d.n_ref_rooms.sum()), "answer_rooms": int(d.n_pred_rooms.sum()),
            "room_precision": rp, "room_recall": rr, "room_f1": _f1(rp, rr),
            "type_acc": d.n_type_ok.sum() / max(d.n_type_known.sum(), 1),
            "conn_precision": ep, "conn_recall": er, "conn_f1": _f1(ep, er), "conn_f1_one_to_one": _f1(op, orr),
            "ref_conns_in_tiles": int(d.n_region_gt_edges.sum()), "cut_off": int(d.cut_off.sum()),
            "minutes": float(d.seconds.sum() / 60), "tokens": int(d.tokens.sum())}


def conns_seen(plan):
    """Share of the plan's room-to-room connections that lie whole inside at least one tile, per grid."""
    from zoom_report import clip_reference
    ref = json.load(open(os.path.join(TREE, plan, "1x1", "annotations", f"{plan}__1x1.edit.json")))
    allc = {frozenset((c["a"], c["b"])) for c in ref["connections"] if c["b"] != "exterior"}
    out = {}
    for grid in sorted(os.listdir(os.path.join(TREE, plan))):
        tj = os.path.join(TREE, plan, grid, "tiles.json")
        if not os.path.exists(tj):
            continue
        e = json.load(open(tj))[0]
        seen = set()
        for t in e["tiles"]:
            gt, _ = clip_reference(ref, *e["source_size"], t["box"])
            for r in gt["rooms"]:
                for sd in r["sides"]:
                    for l in sd["links"]:
                        if l.lstrip("|") != "exterior":
                            seen.add(frozenset((r["id"], l.lstrip("|"))))
        out[grid] = len(seen & allc) / max(len(allc), 1)
    return out


def summarize():
    T = pd.read_csv(os.path.join(TREE, "zoom_scores.csv"))
    P = pd.read_csv(os.path.join(OUT, "plans.csv"))
    S = pd.read_csv(os.path.join(TREE, "zoom_summary.csv"))
    T = T.merge(P[["plan", "difficulty"]], on="plan")
    T = T[T.has_draft]
    seen = {p: conns_seen(p) for p in P.plan}
    res = {"plans": json.loads(P.to_json(orient="records")), "groups": [], "per_plan": []}
    for dif in ["large", "medium", "all"]:
        sel = T if dif == "all" else T[T.difficulty == dif]
        for grid in ["1x1", "2x2", "2x2up", "3x3", "3x3up"]:
            d = sel[sel.grid == grid]
            ss = S[(S.grid == grid) & S.plan.isin(d.plan.unique())]
            res["groups"].append({"difficulty": dif, "grid": grid, "plans": int(d.plan.nunique()), "zoom": float(d.zoom.mean()), **pooled(d),
                                  "rooms_found_whole_plan": float(ss.rooms_found_whole_plan.mean()),
                                  "rooms_never_whole": int(ss.rooms_never_whole.sum()),
                                  "conns_inside_a_tile": float(np.mean([seen[p][grid] for p in d.plan.unique()]))})
    for (plan, grid), d in T.groupby(["plan", "grid"]):
        ss = S[(S.plan == plan) & (S.grid == grid)].iloc[0]
        res["per_plan"].append({"plan": plan, "grid": grid, **pooled(d), "rooms_found_whole_plan": float(ss.rooms_found_whole_plan),
                                "rooms_never_whole": int(ss.rooms_never_whole)})
    pp = pd.DataFrame(res["per_plan"])
    wl = []
    for grid in ["2x2", "2x2up", "3x3", "3x3up"]:
        a = pp[pp.grid == grid].set_index("plan")
        b = pp[pp.grid == "1x1"].set_index("plan").loc[a.index]
        row = {"grid": grid}
        for k in ("room_f1", "conn_f1", "rooms_found_whole_plan", "type_acc"):
            dd = (a[k] - b[k]).round(6)
            row[k] = [int((dd > 0).sum()), int((dd == 0).sum()), int((dd < 0).sum())]
        wl.append(row)
    res["vs_whole_plan"] = wl
    with open(os.path.join(ROOT, "reports", "crop_test.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    G = pd.DataFrame(res["groups"])
    pd.set_option("display.width", 250)
    print(G[["difficulty", "grid", "zoom", "plans", "tiles", "room_f1", "room_precision", "room_recall", "type_acc", "conn_f1",
             "conn_f1_one_to_one", "rooms_found_whole_plan", "rooms_never_whole", "conns_inside_a_tile", "cut_off",
             "minutes", "tokens"]].round(3).to_string(index=False))
    print("\nplans better / same / worse than the whole plan:")
    print(pd.DataFrame(wl).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--large", type=int, default=6)
    b.add_argument("--medium", type=int, default=4)
    b.add_argument("--overlap", type=float, default=0.15)
    b.add_argument("--dist", default=os.path.join(ROOT, "dist"))
    i = sub.add_parser("import")
    i.add_argument("--preds", default=os.path.join(OUT, "crop_test.csv"))
    a = ap.parse_args()
    build(a) if a.cmd == "build" else do_import(a)


if __name__ == "__main__":
    main()

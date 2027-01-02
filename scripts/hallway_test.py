"""CubiCasa test of the two-step idea, with the true corridors standing in for step 1.

    python scripts/hallway_test.py build     # crops by hallway and 2x2 tiles for the chosen test plans
    .venv-mlx/bin/python tools/annotator/draft.py --folder runs/hallway_test/regions   # Mac, trained model
    .venv-mlx/bin/python tools/annotator/draft.py --folder runs/hallway_test/tiles
    python scripts/hallway_test.py grade     # whole plan vs 2x2 tiles vs hallway split

Plans: test plans with an interior corridor (a non-outdoor room at least 30% of the plan's long side, at most 12% wide,
with 3+ connections); one image per plan, styles alternating. Corridors for step 1 are every such room at 20%+ of the
long side (true outlines, true types: an upper bound for what step 1 can give).
Whole plan = the trained model's answer on the Mac (4-bit-matched merge, runs/test/out_mac_merged_nf4.csv); tiles and
regions are drafted by the same model. Everything is graded as a whole plan against the ground truth, with outside
links removed on both sides (crops can't tell a cut edge from the outside). "Without corridors" also removes the true
corridor rooms, and answer rooms lying mostly on them, so it measures the other rooms and their connections.
Writes runs/hallway_test/scores.csv, runs/hallway_test/answers/<plan>__{gt,whole,tiles,hallway}.json (outside links
removed, as graded; used for the report's pictures) and reports/hallway_test.json.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
from convert import EXTERIOR, strip_json  # noqa: E402
from corridor_pipeline import crop_regions, regions, stitch_with_corridors  # noqa: E402
from floorgraph.grader import grade_pair, validate_task  # noqa: E402
from floorgraph.regions import grade_regions  # noqa: E402
from make_crops import cut, write_index  # noqa: E402
from stitch_tiles import stitch  # noqa: E402

OUT = os.path.join(ROOT, "runs", "hallway_test")
PICK = [114, 125, 115, 108, 137, 55, 142, 69, 138, 104]  # 126 dropped: no corridor once measured in pixels


def px(poly, W, H):
    return [(x / 1000 * W, y / 1000 * H) for x, y in poly]


def corridor_rooms(gt, W, H, min_len=0.2):
    polys = [Polygon(px(r["polygon"], W, H)).buffer(0) for r in gt["rooms"]]
    fp = unary_union(polys)
    b = fp.bounds
    L = max(b[2] - b[0], b[3] - b[1])
    out = []
    for r, P in zip(gt["rooms"], polys):
        if r["type"] in ("outdoor", "garage") or P.area <= 0:
            continue
        mr = list(P.minimum_rotated_rectangle.exterior.coords)
        lo = max(math.dist(mr[0], mr[1]), math.dist(mr[1], mr[2]))
        deg = sum(len(s["links"]) for s in r["sides"])
        if lo / L >= min_len and P.area / lo / L <= 0.12 and deg >= 3:
            out.append((r["id"], P, r["type"]))
    return out, fp.buffer(0.005 * max(W, H))


def build(a):
    items = pd.read_csv(os.path.join(ROOT, "runs", "test", "items.csv")).drop_duplicates("img_index").set_index("img_index")
    meta, reg_entries = [], []
    for i in PICK:
        it = items.loc[i]
        plan = f"cc{i:03d}"
        W, H = Image.open(it.image_path).size
        gt = json.load(open(it.gt_path))
        cors, fp = corridor_rooms(gt, W, H)
        regs = regions([c for _, c, _ in cors], fp, W, H)
        e = crop_regions(it.image_path, plan, regs, os.path.join(OUT, "regions"))
        reg_entries.append(e)
        src = os.path.join(OUT, "originals", f"{plan}.png")
        os.makedirs(os.path.dirname(src), exist_ok=True)
        Image.open(it.image_path).save(src)
        te = cut(src, "2x2", 0.15, os.path.join(OUT, "tiles"), upscale=True)
        write_index(os.path.join(OUT, "tiles"), [te])
        meta.append({"img_index": int(i), "plan": plan, "difficulty": it.difficulty, "style": it.render_style, "W": W, "H": H,
                     "rooms": len(gt["rooms"]), "corridors": [{"id": cid, "type": t, "polygon": list(P.exterior.coords)} for cid, P, t in cors],
                     "regions": len(regs)})
        print(f"{plan}: {len(gt['rooms'])} rooms, {len(cors)} corridors -> {len(regs)} regions")
    json.dump(reg_entries, open(os.path.join(OUT, "regions", "tiles.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(OUT, "plans.json"), "w"), indent=1)
    n_reg = sum(len(e["tiles"]) for e in reg_entries)
    print(f"{n_reg} region crops, {4 * len(PICK)} tiles")


def strip_ext(task):
    for r in task["rooms"]:
        for s in r["sides"]:
            s["links"] = [l for l in s["links"] if str(l).lstrip("|") != EXTERIOR]
    return task


def drop_on(task, polys, W, H, share=0.5):
    """Remove rooms lying mostly on the given polygons (plan px), and links to them."""
    if not polys:
        return task
    U = unary_union(polys)
    gone = set()
    for r in task["rooms"]:
        P = Polygon(px(r["polygon"], W, H)).buffer(0)
        if P.area > 0 and P.intersection(U).area >= share * P.area:
            gone.add(r["id"])
    rooms = [r for r in task["rooms"] if r["id"] not in gone]
    for r in rooms:
        for s in r["sides"]:
            s["links"] = [l for l in s["links"] if str(l).lstrip("|") not in gone]
    return {"rooms": rooms}


def score(pred, gt):
    m = grade_pair(pred, gt)
    rm = grade_regions(pred, gt)
    return {"region_f1": rm["region_f1"], "region_recall": rm["region_recall"], "region_precision": rm["region_precision"],
            "region_type_acc": rm.get("region_type_acc", np.nan), "region_edge_f1": rm["region_edge_f1"],
            "room_f1": m["room_f1"], "edge_f1": m["edge_f1"], "dir_acc": m.get("dir_acc", np.nan),
            "n_gt": len(gt["rooms"]), "n_pred": len(pred["rooms"]), "credited": rm["n_gt_credited"],
            "n_region_gt_edges": rm["n_region_gt_edges"], "n_region_pred_edges": rm["n_region_pred_edges"], "n_region_edge_tp": rm["n_region_edge_tp"]}


def grade(a):
    meta = json.load(open(os.path.join(OUT, "plans.json")))
    items = pd.read_csv(os.path.join(ROOT, "runs", "test", "items.csv")).drop_duplicates("img_index").set_index("img_index")
    whole = pd.read_csv(os.path.join(ROOT, "runs", "test", "out_mac_merged_nf4.csv")).drop_duplicates("id", keep="last").set_index("id")
    reg_idx = {e["plan"]: e for e in json.load(open(os.path.join(OUT, "regions", "tiles.json")))}
    tile_idx = {e["plan"]: e for e in json.load(open(os.path.join(OUT, "tiles", "tiles.json")))}
    rows = []
    for m in meta:
        i, W, H = m["img_index"], m["W"], m["H"]
        gt_full = strip_ext(validate_task(json.load(open(items.loc[i].gt_path)))[0])
        cpolys = [Polygon(c["polygon"]) for c in m["corridors"]]
        w = whole.loc[i]
        t_whole = validate_task((strip_json(w.raw_response) if w.finish_reason != "length" else None) or {"rooms": []})[0]
        t_tiles = validate_task(stitch(tile_idx[m["plan"]], os.path.join(OUT, "tiles", "annotations"))[0])[0]
        fp = unary_union([Polygon(px(r["polygon"], W, H)).buffer(0) for r in gt_full["rooms"]]).buffer(0.005 * max(W, H))
        t_hall, info = stitch_with_corridors(reg_idx[m["plan"]], os.path.join(OUT, "regions", "annotations"),
                                             [(P, c["type"]) for P, c in zip(cpolys, m["corridors"])], fp)
        t_hall = validate_task(t_hall)[0]
        secs = {"whole": float(w.end_time - w.start_time),
                "tiles": sum((json.load(open(os.path.join(OUT, "tiles", "annotations", t["image"][:-4] + ".draft.json"))).get("seconds") or 0)
                             for t in tile_idx[m["plan"]]["tiles"]),
                "hallway": sum(x["seconds"] or 0 for x in info)}
        cut_ = {"whole": int(w.finish_reason == "length"), "hallway": sum(x["cut_off"] for x in info),
                "tiles": sum(json.load(open(os.path.join(OUT, "tiles", "annotations", t["image"][:-4] + ".draft.json"))).get("finish_reason") == "length"
                             for t in tile_idx[m["plan"]]["tiles"])}
        gt_nc = drop_on(json.loads(json.dumps(gt_full)), cpolys, W, H)
        ans = os.path.join(OUT, "answers")
        os.makedirs(ans, exist_ok=True)
        json.dump(gt_full, open(os.path.join(ans, f"{m['plan']}__gt.json"), "w"))
        for name, t in (("whole", t_whole), ("tiles", t_tiles), ("hallway", t_hall)):
            t = strip_ext(t)
            json.dump(t, open(os.path.join(ans, f"{m['plan']}__{name}.json"), "w"))
            rows.append({"plan": m["plan"], "method": name, "set": "all rooms", "seconds": secs[name], "cut_off": cut_[name], **score(t, gt_full)})
            rows.append({"plan": m["plan"], "method": name, "set": "without corridors", "seconds": secs[name], "cut_off": cut_[name],
                         **score(drop_on(json.loads(json.dumps(t)), cpolys, W, H), gt_nc)})
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "scores.csv"), index=False)
    summ = []
    for (st, me), d in D.groupby(["set", "method"]):
        ep = d.n_region_edge_tp.sum() / max(d.n_region_pred_edges.sum(), 1)
        er = d.n_region_edge_tp.sum() / max(d.n_region_gt_edges.sum(), 1)
        summ.append({"set": st, "method": me, "plans": len(d), "region_f1": d.region_f1.mean(), "region_edge_f1": d.region_edge_f1.mean(),
                     "room_f1": d.room_f1.mean(), "edge_f1": d.edge_f1.mean(), "type_acc": d.region_type_acc.mean(),
                     "rooms_credited": f"{int(d.credited.sum())}/{int(d.n_gt.sum())}", "pooled_conn_f1": 2 * ep * er / (ep + er) if ep + er else 0,
                     "cut_off": int(d.cut_off.sum()), "minutes": d.seconds.sum() / 60})
    S = pd.DataFrame(summ)
    wl = []
    for st in ("all rooms", "without corridors"):
        d = D[D.set == st].pivot(index="plan", columns="method")
        for other in ("whole", "tiles"):
            for k in ("region_f1", "region_edge_f1"):
                dd = (d[k]["hallway"] - d[k][other]).round(6)
                wl.append({"set": st, "vs": other, "metric": k, "better": int((dd > 0).sum()), "same": int((dd == 0).sum()),
                           "worse": int((dd < 0).sum()), "mean_diff": float(dd.mean())})
    res = {"plans": meta, "summary": json.loads(S.to_json(orient="records")), "hallway_vs": wl,
           "per_plan": json.loads(D.to_json(orient="records"))}
    json.dump(res, open(os.path.join(ROOT, "reports", "hallway_test.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 220)
    print(S.round(3).to_string(index=False))
    print(pd.DataFrame(wl).round(3).to_string(index=False))
    print(D[D.set == "all rooms"].pivot(index="plan", columns="method", values=["region_f1", "region_edge_f1"]).round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "grade"])
    a = ap.parse_args()
    build(a) if a.cmd == "build" else grade(a)


if __name__ == "__main__":
    main()

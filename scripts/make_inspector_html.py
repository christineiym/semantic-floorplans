"""Build a local, filterable inspector of every graded image (answers, grading, overlays).

    python scripts/make_inspector_html.py                    # trained model; adds the baseline if graded

Writes reports/inspector.html. Overlays are drawn in the browser on top of the plan images in
runs/{val,test}/images, which are referenced by relative path (not copied), so the page only works
from inside this repo with runs/ present. Models: every slug in MODELS whose graded files exist.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_results_html import edges_of, ext_point, load_task, rep_point  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from floorgraph.regions import grade_regions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "inspector.html")
MODELS = [("gpu4b_best", "Trained 4B"), ("gpu4b_base_lenient", "Untrained 4B, format repaired"), ("gpu4b_base", "Untrained 4B, strict"),
          ("gpt55", "GPT-5.5 (15-image pilot, test)")]
# School plans (no ground truth): answers of the trained model on the Mac, shown ungraded. (slug, name, folder with
# <plan>.png + annotations/<plan>.draft.json). skel_3 is the same image as plan_screenshot2 and shares its record.
SCHOOL_MODELS = [("school_whole", "School plans: whole plan (trained 4B, Mac)", "runs/schools/whole"),
                 ("school_tiles", "School plans: 2×2 tiles stitched + room numbers", "runs/schools/labelled"),
                 ("school_corridors", "School plans: corridors first + room numbers", "runs/corridors/labelled")]
SCHOOL_ALIAS = {"skel_3": "plan_screenshot2"}
VAL_USED = {"gpu4b_best"}  # models whose checkpoint was chosen by loss on the validation images
METRIC_COLS = ["region_f1", "region_precision", "region_recall", "region_type_acc", "region_edge_f1", "region_edge_precision",
               "region_edge_recall", "edge_f1_set", "n_merge", "n_merge_open", "n_split", "n_internal_door",
               "parse_ok", "room_precision", "room_recall", "room_f1", "room_miou", "type_acc", "type_brier",
               "type_conf_mean", "edge_precision", "edge_recall", "edge_f1", "edge_kind_acc", "dir_acc", "dir_acc_45",
               "order_acc", "side_count_abs_err", "link_symmetry", "n_gt_rooms", "n_pred_rooms", "n_gt_edges",
               "n_pred_edges", "n_edge_tp", "cut_off"]


def clean(v):
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):
        v = v.item()
    return round(v, 4) if isinstance(v, float) else v


def geometry(task, W, H):
    """Rooms in pixel coordinates with a label point; edges with their two end points."""
    sc = lambda p: [round(p[0] / 1000 * W, 1), round(p[1] / 1000 * H, 1)]
    rooms = {r["id"]: r for r in task.get("rooms", []) if len(r.get("polygon", [])) >= 3}
    out_rooms = []
    centers = {}
    for rid, r in rooms.items():
        c = sc(rep_point(r["polygon"]))
        centers[rid] = c
        out_rooms.append({"id": rid, "type": r.get("type", ""), "conf": clean(r.get("type_confidence")),
                          "poly": [sc(p) for p in r["polygon"]], "c": c,
                          "sides": [{"dir": s.get("dir"), "links": s.get("links", [])} for s in r.get("sides", [])]})
    out_edges = []
    for (a, b), kind in edges_of(task).items():
        if a not in centers:
            continue
        if b == "exterior":
            p = ext_point(rooms[a])
            if p is None:
                continue
            pb = sc(p)
        elif b in centers:
            pb = centers[b]
        else:
            continue
        out_edges.append({"a": a, "b": b, "kind": kind, "p": [centers[a], pb]})
    return out_rooms, out_edges


def region_view(pred_task, gt_task, gt_rooms, gt_edges, pr_rooms, pr_edges):
    """Region-grade verdicts for drawing: per true room / answer room / connection, in the same order as the geometry."""
    _, d = grade_regions(pred_task, gt_task, explain=True)
    cred_g, cred_p = d["credited_gt"], d["credited_pred"]
    gtype = {r["id"]: r["type"] for r in gt_rooms}
    gt_room, gt_nb = {}, []
    for r in gt_rooms:
        reg = d["region_of_gt"].get(r["id"])
        if r["id"] in cred_g:
            gt_room[r["id"]] = "unscored" if r["type"] == "unknown" else "found"
            if reg is not None and len(reg["gt"]) > 1:
                gt_nb.append(r["id"])
        else:
            gt_room[r["id"]] = "merged" if reg is not None else "missed"
    gmap = {"found": "found", "excused": "excused", "missed": "missed", "missed inside": "hidden"}
    gt_edge = [gmap[d["gt_edges"].get((e["a"], e["b"]), "missed")] for e in gt_edges]
    room, cover = {}, {}
    for r in pr_rooms:
        pid = r["id"]
        if pid not in cred_p:
            room[pid] = "extra"
            continue
        reg = d["region_of_pred"].get(pid)
        gts = [g for g in (reg["gt"] if reg else []) if g in cred_g]
        if pid in d["match"] and d["match"][pid] not in gts:
            gts.append(d["match"][pid])
        known = [gtype[g] for g in gts if gtype.get(g) not in (None, "unknown")]
        room[pid] = "unscored" if not known else ("right" if r["type"] in known else "wrong")
        if len(gts) > 1:
            cover[pid] = len(gts)
    pmap = {"correct": "ok", "excused": "excused", "wrong": "wrong", "extra inside": "wrong"}
    edge = [pmap[d["pred_edges"].get((e["a"], e["b"]), "wrong")] for e in pr_edges]
    return {"gt_room": gt_room, "gt_nb": gt_nb, "gt_edge": gt_edge, "room": room, "cover": cover, "edge": edge}


def school_records():
    """School plans: no ground truth, so each model's answer is shown on the plan without grading."""
    from floorgraph.buildlang import task_to_buildlang
    from floorgraph.grader import validate_task
    sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
    from convert import strip_json
    recs, used = {}, []
    srcs = {}
    for f in (os.path.join(ROOT, "runs", "schools", "sources.json"), os.path.join(ROOT, "hitl", "corridors", "sources.json")):
        if os.path.exists(f):
            srcs.update(json.load(open(f)))
    for slug, name, folder in SCHOOL_MODELS:
        fd = os.path.join(ROOT, folder)
        if not os.path.isdir(os.path.join(fd, "annotations")):
            continue
        found = False
        for fn in sorted(os.listdir(fd)):
            if not fn.endswith(".png"):
                continue
            stem = fn[:-4]
            dp = os.path.join(fd, "annotations", stem + ".draft.json")
            if not os.path.exists(dp):
                continue
            found = True
            key = SCHOOL_ALIAS.get(stem, stem)
            img = os.path.join(fd, fn)
            W, H = Image.open(img).size
            if key not in recs:
                recs[key] = {"key": f"school/{key}", "split": "school", "idx": key, "plan": srcs.get(stem, fn), "subset": "school",
                             "difficulty": "school", "style": "–", "n_rooms": None, "n_edges": None, "n_floors": 1,
                             "img": os.path.relpath(img, os.path.join(ROOT, "reports")), "W": W, "H": H, "gt": None, "models": {}}
            d = json.load(open(dp))
            cut = d.get("finish_reason") == "length"
            task = d.get("task") or (None if cut else strip_json(d.get("raw", ""))) or {"rooms": []}
            task = validate_task(task)[0]
            rooms, edges = geometry(task, W, H)
            recs[key]["models"][slug] = {"metrics": {"cut_off": 1 if cut else 0}, "rooms": rooms, "edges": edges, "nogt": True,
                                         "raw": d.get("raw", "") or "", "bl": task_to_buildlang(task, building=key) if task["rooms"] else "",
                                         "finish": d.get("finish_reason"), "tokens": d.get("generation_tokens"), "fmt": None, "repaired": False,
                                         "note": d.get("model", ""), "n_labels": len(d.get("labels") or []),
                                         "n_corridors": sum(1 for r in task["rooms"] if r.get("type") == "hallway")}
        if found:
            used.append((slug, name))
    order = sorted(recs, key=lambda k: (not k.startswith("level"), k))
    for k, key in enumerate(order):
        recs[key]["sort"] = 5000 + k
    return [recs[k] for k in order], used


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    models = [(s, n) for s, n in MODELS
              if any(os.path.exists(os.path.join(ROOT, "runs", sp, f"graded_{s}.csv")) for sp in ("val", "test"))]
    fmt_by_id = {}
    for f in sorted(os.listdir(os.path.join(ROOT, "reports"))):
        if f.startswith("compare_") and f.endswith(".json"):
            c = json.load(open(os.path.join(ROOT, "reports", f)))
            sp = c.get("split", "val")
            fmt_by_id[(sp, c["b"])] = {int(k): v for k, v in c.get("format_b_by_id", {}).items()}
            fmt_by_id[(sp, c["b"] + "_lenient")] = fmt_by_id[(sp, c["b"])]
    records = []
    for split in ("val", "test"):
        items = pd.read_csv(os.path.join(ROOT, "runs", split, "items.csv")).drop_duplicates("img_index").set_index("img_index")
        per_model = {}
        for slug, _ in models:
            g = os.path.join(ROOT, "runs", split, f"graded_{slug}.csv")
            if not os.path.exists(g):
                continue
            per_model[slug] = dict(
                graded=pd.read_csv(g).drop_duplicates("img_index", keep="last").set_index("img_index"),
                rooms=pd.read_csv(os.path.join(ROOT, "runs", split, f"rooms_{slug}.csv")),
                out=pd.read_csv(os.path.join(ROOT, "runs", split, f"out_{slug}.csv")).drop_duplicates("id", keep="last").set_index("id"))
        for idx, it in items.iterrows():
            img_path = os.path.join(ROOT, "runs", split, "images", f"{idx:05d}.png")
            W, H = Image.open(img_path).size
            gt_task = load_task(os.path.join(ROOT, "runs", split, "gt", f"{idx:05d}.json"))
            gt_rooms, gt_edges = geometry(gt_task, W, H)
            gt_bl_p = os.path.join(ROOT, "runs", split, "gt", f"{idx:05d}.bl")
            rec = {"key": f"{split}/{idx}", "split": split, "idx": int(idx), "plan": it.sample_id,
                   "subset": it.sample_id.strip("/").split("/")[0], "difficulty": it.difficulty,
                   "style": it.render_style, "n_rooms": int(it.n_rooms), "n_edges": int(it.n_edges),
                   "n_floors": int(it.n_floors), "img": f"../runs/{split}/images/{idx:05d}.png", "W": W, "H": H,
                   "gt": {"rooms": gt_rooms, "edges": gt_edges,
                          "bl": open(gt_bl_p).read() if os.path.exists(gt_bl_p) else ""},
                   "models": {}}
            gt_keys = {(e["a"], e["b"]) for e in gt_edges}
            gt_kind = {(e["a"], e["b"]): e["kind"] for e in gt_edges}
            for slug, d in per_model.items():
                if idx not in d["graded"].index:
                    continue
                gr = d["graded"].loc[idx]
                if "answered" in gr.index and not bool(gr["answered"]):
                    continue  # e.g. a pilot run on a few images only
                m = d["rooms"][d["rooms"].img_index == idx]
                p2g = dict(zip(m.pred_id, m.gt_id))
                g2p = dict(zip(m.gt_id, m.pred_id))
                iou = dict(zip(m.gt_id, m.iou))
                pred_task = load_task(os.path.join(ROOT, "runs", split, f"pred_{slug}", f"{idx:05d}.json"))
                pr_rooms, pr_edges = geometry(pred_task, W, H)
                gtype = {r["id"]: r["type"] for r in gt_rooms}
                for r in pr_rooms:
                    gid = p2g.get(r["id"])
                    r["match"] = gid
                    if gid is None:
                        r["st"] = "extra"
                    elif gtype.get(gid) == "unknown":
                        r["st"] = "unscored"
                    else:
                        r["st"] = "right" if gtype.get(gid) == r["type"] else "wrong"
                    r["iou"] = clean(iou.get(gid)) if gid else None

                def to_gt(a, b):
                    if b == "exterior":
                        return (p2g.get(a), "exterior")
                    x, y = p2g.get(a), p2g.get(b)
                    return tuple(sorted((x, y))) if x and y else None
                mapped = set()
                for e in pr_edges:
                    k = to_gt(e["a"], e["b"])
                    e["gt"] = list(k) if k and k in gt_keys else None
                    e["st"] = "ok" if e["gt"] else "wrong"
                    e["kind_ok"] = (gt_kind.get(k) == e["kind"]) if e["gt"] else None
                    if k:
                        mapped.add(k)
                gt_room_st = {r["id"]: ("found" if r["id"] in g2p else "missed") for r in gt_rooms}
                gt_edge_st = [("found" if (e["a"], e["b"]) in mapped else "missed") for e in gt_edges]
                out = d["out"].loc[idx] if idx in d["out"].index else None
                raw = "" if out is None or pd.isna(out.raw_response) else str(out.raw_response)
                bl_p = os.path.join(ROOT, "runs", split, f"pred_{slug}", f"{idx:05d}.bl")
                rec["models"][slug] = {
                    "metrics": {c: clean(gr.get(c)) for c in METRIC_COLS},
                    "rooms": pr_rooms, "edges": pr_edges, "gt_room_st": gt_room_st, "gt_edge_st": gt_edge_st,
                    "g2p": {k: v for k, v in g2p.items()},
                    "rg": region_view(pred_task, gt_task, gt_rooms, gt_edges, pr_rooms, pr_edges),
                    "raw": raw, "bl": open(bl_p).read() if os.path.exists(bl_p) else "",
                    "finish": None if out is None else clean(out.get("finish_reason")),
                    "tokens": None if out is None else clean(out.get("generation_tokens")),
                    "fmt": fmt_by_id.get((split, slug), {}).get(int(idx)),
                    "repaired": slug.endswith("_lenient"),
                }
            records.append(rec)
    school, school_models = school_records()
    records += school
    # Validation images steered the trained model's checkpoint choice (validation loss), so for it they are not held out.
    data = {"models": [{"slug": s, "name": n, "val_used": s in VAL_USED} for s, n in models] +
                      [{"slug": s, "name": n, "val_used": False, "nogt": True} for s, n in school_models], "records": records}
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    with open(OUT, "w") as fh:
        fh.write(TEMPLATE.replace("__DATA__", blob))
    print(f"wrote {OUT}: {len(records)} images, models: {', '.join(n for _, n in models)} "
          f"({os.path.getsize(OUT) / 1e6:.1f} MB)")


TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Floor-graph answer inspector</title>
<style>
:root{color-scheme:light;--bg:#fff;--bg2:#f5f5f3;--fg:#191919;--fg2:#666;--bd:#ddd;--acc:#257de0;
 --good:#0aac23;--bad:#dc3c3d;--extra:#f18a59;--missed:#e0a000;--neutral:#8a8a8a;--sel:#e8f1fc}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--bg2:#232323;--fg:#efefef;--fg2:#9c9c9c;
 --bd:#3a3a3a;--acc:#338ced;--sel:#1f3350}}
*{box-sizing:border-box}body{display:flex;flex-direction:column;height:100vh;margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{padding:10px 16px;border-bottom:1px solid var(--bd);background:var(--bg);flex:none}
h1{font-size:17px;margin:0 0 6px}.filters{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;font-size:13px}
.filters label{color:var(--fg2)}select,input{font:inherit;font-size:13px;background:var(--bg2);color:var(--fg);border:1px solid var(--bd);border-radius:5px;padding:2px 5px}
input[type=number]{width:56px}button{font:inherit;font-size:13px;background:var(--bg2);color:var(--fg);border:1px solid var(--bd);border-radius:5px;padding:2px 9px;cursor:pointer}
#agg{font-size:12.5px;color:var(--fg2);margin-top:6px}#agg b{color:var(--fg)}
.wrap{display:grid;grid-template-columns:minmax(430px,40%) 1fr;flex:1;min-height:0}
#list{overflow:auto;border-right:1px solid var(--bd)}#detail{overflow:auto;padding:12px 18px 60px}
table{border-collapse:collapse;font-size:12.5px;width:100%}th,td{padding:3px 6px;border-bottom:1px solid var(--bd);text-align:left;white-space:nowrap}
#list th{position:sticky;top:0;background:var(--bg);cursor:pointer;user-select:none;color:var(--fg2);font-weight:600}
#list th.sorted{color:var(--acc)}#list tbody tr{cursor:pointer}#list tbody tr:hover{background:var(--bg2)}#list tr.sel{background:var(--sel)}
td.num{text-align:right;font-variant-numeric:tabular-nums}.cut{color:var(--bad);font-weight:600}
.bar{display:inline-block;height:7px;border-radius:0 3px 3px 0;background:var(--acc);vertical-align:middle;margin-left:4px;opacity:.75}
h2{font-size:16px;margin:0 0 2px}.meta{color:var(--fg2);font-size:12.5px;margin-bottom:8px}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:10px}.panel{position:relative}.panel .cap{font-size:12px;color:var(--fg2);text-align:center}
.panel svg{width:100%;height:auto;display:block;border:1px solid var(--bd);border-radius:4px;background:#fff}
.toggles{font-size:12.5px;margin:6px 0;color:var(--fg2)}.toggles label{margin-right:12px}
.key{font-size:12px;color:var(--fg2);margin:4px 0 8px;line-height:1.8}.key i{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
.key i.d{background:none!important;border:2px dashed}
.mgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:2px 14px;font-size:12.5px;margin:6px 0 10px}
.mgrid div{display:flex;justify-content:space-between;border-bottom:1px dotted var(--bd)}.mgrid span:last-child{font-variant-numeric:tabular-nums}
h3{font-size:14px;margin:16px 0 4px}.pill{display:inline-block;padding:0 6px;border-radius:9px;font-size:11.5px;color:#fff}
.right{background:var(--good)}.wrong{background:var(--bad)}.extra{background:var(--extra)}.missed{background:var(--missed)}.unscored{background:var(--neutral)}.ok{background:var(--acc)}
pre{background:var(--bg2);padding:8px;border-radius:6px;overflow:auto;max-height:360px;font-size:11.5px;white-space:pre-wrap;word-break:break-all}
details{margin:5px 0}summary{cursor:pointer;color:var(--acc)}tr.hl{background:var(--sel)}
#list.cmpmode .bar{display:none}#list.cmpmode td,#list.cmpmode th{padding:3px 4px}
.nh{display:inline-block;font-size:10.5px;padding:0 5px;border-radius:8px;border:1px solid var(--extra);color:var(--extra);white-space:nowrap}.ho{display:inline-block;font-size:10.5px;padding:0 5px;border-radius:8px;border:1px solid var(--good);color:var(--good)}
.nhd{color:var(--extra);font-size:10px;vertical-align:1px}
.panels.three{grid-template-columns:1fr 1fr 1fr}.rowlab{grid-column:1/-1;font-size:13px;font-weight:600;margin:6px 0 -4px;border-bottom:1px solid var(--bd)}.merged{background:var(--missed)}.excused{background:var(--neutral)}td.pos{color:var(--good)}td.neg{color:var(--bad)}th.grp{text-align:center;border-bottom:1px solid var(--bd)}table.cmp{width:auto;min-width:420px}
.empty{color:var(--fg2);padding:30px}.hint{color:var(--fg2);font-size:12px}
</style></head><body>
<header><h1>Floor-graph answer inspector <span class="hint">· every graded image, plus ungraded school plans (pick a "School plans" model) · ↑/↓ or j/k to move through the list · <a href="gpu_4b_results.html#baseline">model comparison statistics</a></span></h1>
<div class="filters">
 <label>Model <select id="f-model"></select></label>
 <label>Compare with <select id="f-cmp"><option value="">none</option></select></label>
 <label>Split <select id="f-split"><option value="">all</option><option>val</option><option>test</option><option>school</option></select></label>
 <label>Difficulty <select id="f-diff"><option value="">all</option><option>small</option><option>medium</option><option>large</option></select></label>
 <label>Style <select id="f-style"><option value="">all</option><option>original</option><option>clean</option></select></label>
 <label>Source <select id="f-subset"><option value="">all</option><option>high_quality_architectural</option><option>high_quality</option><option>colorful</option></select></label>
 <label>Floors <select id="f-floors"><option value="">all</option><option value="1">1</option><option value="2">2+</option></select></label>
 <label>Rooms <input id="f-rmin" type="number" min="0" placeholder="min">–<input id="f-rmax" type="number" min="0" placeholder="max"></label>
 <label>Held out <select id="f-held"><option value="">any</option><option value="1">yes</option><option value="0">no</option></select></label>
 <label>Cut off <select id="f-cut"><option value="">any</option><option value="1">yes</option><option value="0">no</option></select></label>
 <label>Show <select id="f-flag"><option value="">all</option><option value="typeerr">has wrong room types</option><option value="missed">has missed rooms</option><option value="extra">has extra rooms</option><option value="edge0">connection F1 &lt; 0.5</option></select></label>
 <label>Plan <input id="f-q" type="text" placeholder="e.g. 9604" style="width:90px"></label>
 <button id="f-reset">Reset</button>
</div><div id="agg"></div></header>
<div class="wrap"><div id="list"></div><div id="detail"><div class="empty">Pick an image on the left.</div></div></div>
<script>
const DATA=__DATA__;
const $=s=>document.querySelector(s), esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const PCT=new Set(["region_type_acc","type_acc","parse_ok","cut_off","edge_kind_acc","dir_acc","dir_acc_45","order_acc","link_symmetry","type_conf_mean"]);
const fmt=(k,v)=>v==null?"–":(typeof v!=="number"?esc(v):PCT.has(k)?Math.round(v*100)+"%":k.startsWith("n_")?v:v.toFixed(2));
let sortKey="key",sortDir=1,cur=null,view=[];
const ms=$("#f-model"),cs=$("#f-cmp");DATA.models.forEach(m=>{ms.insertAdjacentHTML("beforeend",`<option value="${m.slug}">${esc(m.name)}</option>`);cs.insertAdjacentHTML("beforeend",`<option value="${m.slug}">${esc(m.name)}</option>`)});
if(DATA.models.length>1)cs.value=DATA.models[1].slug;
{const q=new URLSearchParams(location.search);if(q.get("model"))ms.value=q.get("model");if(q.get("cmp")!==null)cs.value=q.get("cmp")}
function M(r){return r.models[ms.value]}
function MB(r){return cs.value&&cs.value!==ms.value?r.models[cs.value]:null}
const VALUSED=s=>DATA.models.find(x=>x.slug===s)?.val_used;
function held(r,s){return !(r.split==="val"&&VALUSED(s))}
const HELD_NOTE="validation image: its loss was used to choose this model's checkpoint, so it is not held out for this model";
function val(r,k){if(k==="key")return r.sort??(r.split==="val"?r.idx:1000+r.idx);if(k in r)return r[k];if(k.startsWith("d_")){const a=M(r),b=MB(r),q=k.slice(2);return a&&b&&a.metrics[q]!=null&&b.metrics[q]!=null?a.metrics[q]-b.metrics[q]:null}const m=M(r);return m?m.metrics[k]:null}
function flags(r){const m=M(r);if(!m||!r.gt)return{};return{typeerr:m.rooms.some(x=>x.st==="wrong"),extra:m.rooms.some(x=>x.st==="extra"),
 missed:Object.values(m.gt_room_st).includes("missed"),edge0:(m.metrics.region_edge_f1??0)<0.5}}
function filtered(){const g=id=>$(id).value, rmin=+g("#f-rmin")||0, rmax=+g("#f-rmax")||1e9, q=g("#f-q").trim();
 return DATA.records.filter(r=>M(r)&&(!g("#f-split")||r.split===g("#f-split"))&&(!g("#f-diff")||r.difficulty===g("#f-diff"))
  &&(!g("#f-style")||r.style===g("#f-style"))&&(!g("#f-subset")||r.subset===g("#f-subset"))
  &&(!g("#f-floors")||(g("#f-floors")==="1"?r.n_floors===1:r.n_floors>1))&&r.n_rooms>=rmin&&r.n_rooms<=rmax
  &&(!g("#f-held")||String(held(r,ms.value)?1:0)===g("#f-held"))&&(!g("#f-cut")||String(M(r).metrics.cut_off?1:0)===g("#f-cut"))&&(!g("#f-flag")||flags(r)[g("#f-flag")])
  &&(!q||r.plan.includes(q)))}
function cols(){const base=[["key","Image"],["difficulty","Size"],["style","Style"],["n_rooms","Rooms"],["region_f1","Room F1"],["room_miou","IoU¹"],["region_type_acc","Types"],["region_edge_f1","Conn. F1"],["cut_off","Cut"]];
 return cs.value&&cs.value!==ms.value?base.concat([["d_region_f1","Δ room F1"],["d_region_edge_f1","Δ conn. F1"]]):base}
function aggB(){if(!cs.value||cs.value===ms.value)return "";const v=view.filter(r=>MB(r));if(!v.length)return ` · <i>${esc(NAME(cs.value))}: no answers for these images</i>`;
 const mean=k=>{const x=v.map(r=>MB(r).metrics[k]).filter(y=>y!=null);return x.length?x.reduce((a,b)=>a+b,0)/x.length:null};
 return `<br><span style="color:var(--fg2)">${esc(NAME(cs.value))} on ${v.length} of these: room F1 <b>${fmt("region_f1",mean("region_f1"))}</b> · IoU¹ <b>${fmt("room_miou",mean("room_miou"))}</b> · types <b>${fmt("region_type_acc",mean("region_type_acc"))}</b> · connection F1 <b>${fmt("region_edge_f1",mean("region_edge_f1"))}</b> · valid JSON <b>${fmt("parse_ok",mean("parse_ok"))}</b></span>`}
function renderList(){const COLS=cols();view=filtered().sort((a,b)=>{const x=val(a,sortKey),y=val(b,sortKey);
  if(x==null&&y==null)return 0;if(x==null)return 1;if(y==null)return -1;return (x<y?-1:x>y?1:0)*sortDir});
 let h="<table><thead><tr>"+COLS.map(([k,n])=>`<th data-k="${k}" class="${k===sortKey?"sorted":""}">${n}${k===sortKey?(sortDir>0?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>";
 for(const r of view){const m=M(r).metrics;h+=`<tr data-key="${r.key}" class="${cur===r.key?"sel":""}"><td>${r.split} ${r.idx}${held(r,ms.value)?"":` <span class="nhd" title="${HELD_NOTE}">●</span>`}</td><td>${r.difficulty}</td><td>${r.style}</td><td class="num"${r.gt?"":' title="no ground truth: rooms in this answer"'}>${r.n_rooms??(r.gt?"":M(r).rooms.length+"*")}</td>`+
  ["region_f1","room_miou","region_type_acc","region_edge_f1"].map(k=>`<td class="num">${fmt(k,m[k])}${m[k]!=null?`<span class="bar" style="width:${Math.round(m[k]*36)}px"></span>`:""}</td>`).join("")+
  `<td>${m.cut_off?'<span class="cut">cut</span>':""}</td>`+(COLS.length>9?["d_region_f1","d_region_edge_f1"].map(k=>{const v=val(r,k);return `<td class="num ${v>0?"pos":v<0?"neg":""}">${v==null?"–":(v>0?"+":"")+v.toFixed(2)}</td>`}).join(""):"")+`</tr>`}
 $("#list").className=COLS.length>9?"cmpmode":"";$("#list").innerHTML=h+"</tbody></table>"+(view.length?"":'<div class="empty">No image matches these filters.</div>');
 const mean=k=>{const v=view.map(r=>M(r).metrics[k]).filter(x=>x!=null);return v.length?v.reduce((a,b)=>a+b,0)/v.length:null};
 const nNH=view.filter(r=>!held(r,ms.value)).length;
 $("#agg").innerHTML=`<b>${view.length}</b> images shown${nNH?` <span class="nh"><span class="nhd">●</span> ${nNH} not held out for ${esc(NAME(ms.value))}</span>`:""} · mean room F1 <b>${fmt("region_f1",mean("region_f1"))}</b> · shape IoU¹ <b>${fmt("room_miou",mean("room_miou"))}</b> · types <b>${fmt("region_type_acc",mean("region_type_acc"))}</b> · connection F1 <b>${fmt("region_edge_f1",mean("region_edge_f1"))}</b> (one-to-one: room F1 <b>${fmt("room_f1",mean("room_f1"))}</b>, connection F1 <b>${fmt("edge_f1",mean("edge_f1"))}</b>) · cut off <b>${view.filter(r=>M(r).metrics.cut_off).length}</b>${aggB()} <span class="hint">(region grade, means of per-image scores; ¹ shape IoU comes from one-to-one matching only; pictures and tables show both grades)</span>`;
 document.querySelectorAll("#list th").forEach(th=>th.onclick=()=>{const k=th.dataset.k;sortDir=k===sortKey?-sortDir:(k==="key"||k==="style"||k==="difficulty"?1:-1);sortKey=k;renderList()});
 document.querySelectorAll("#list tbody tr").forEach(tr=>tr.onclick=()=>show(tr.dataset.key));}
const COL={merged:"var(--missed)",right:"var(--good)",wrong:"var(--bad)",extra:"var(--extra)",missed:"var(--missed)",unscored:"var(--neutral)",found:"var(--acc)",ok:"var(--acc)"};
function svg(r,rooms,edges,roomSt,edgeSt,labelOf){const fs=r.gt?Math.max(14,r.W/40):Math.max(10,r.W/95),lw=Math.max(2,r.W/420),showL=$("#t-lab")?.checked??true,showE=$("#t-edge")?.checked??true,showR=$("#t-room")?.checked??true;
 let s=`<svg viewBox="0 0 ${r.W} ${r.H}"><image href="${r.img}" width="${r.W}" height="${r.H}" opacity="0.55"/>`;
 if(showR)rooms.forEach((x,i)=>{const st=roomSt(x,i),c=COL[st]||"var(--neutral)",d=(st==="extra"||st==="missed"||st==="merged")?` stroke-dasharray="${lw*4} ${lw*3}"`:"";
  s+=`<polygon points="${x.poly.map(p=>p.join(",")).join(" ")}" fill="${c}" fill-opacity="0.22" stroke="${c}" stroke-width="${lw}"${d}><title>${esc(x.id+": "+labelOf(x,st))}</title></polygon>`});
 if(showE)edges.forEach((e,i)=>{const st=edgeSt(e,i),c=st==="ok"||st==="found"?"var(--acc)":st==="excused"?"var(--neutral)":"var(--bad)",[a,b]=e.p;
  s+=`<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${c}" stroke-width="${lw*1.3}"${e.kind==="open"?` stroke-dasharray="${lw*4} ${lw*3}"`:""}><title>${esc(e.a)} – ${esc(e.b)} (${e.kind}, ${st})</title></line>`;
  if(e.b==="exterior")s+=`<rect x="${b[0]-lw*2.5}" y="${b[1]-lw*2.5}" width="${lw*5}" height="${lw*5}" fill="${c}"/>`});
 if(showL&&showR)rooms.forEach((x,i)=>{const st=roomSt(x,i),t=labelOf(x,st),w=t.length*fs*0.55+6;
  s+=`<rect x="${x.c[0]-w/2}" y="${x.c[1]-fs*0.75}" width="${w}" height="${fs*1.45}" rx="3" fill="#fff" fill-opacity="0.85"/><text x="${x.c[0]}" y="${x.c[1]+fs*0.35}" font-size="${fs}" text-anchor="middle" fill="#191919" font-family="-apple-system,sans-serif">${esc(t)}</text>`});
 return s+"</svg>"}
const SYM={right:"✓ ",wrong:"✗ ",extra:"+ ",missed:"− ",merged:"− ",unscored:"",found:""};
const conf=x=>x.conf!=null?" "+(+x.conf).toFixed(1):"";
const NAME=s=>DATA.models.find(x=>x.slug===s).name;
function gtSvgFor(r,m){return m?svg(r,r.gt.rooms,r.gt.edges,x=>x.type==="unknown"&&m.gt_room_st[x.id]==="found"?"unscored":m.gt_room_st[x.id],(e,i)=>m.gt_edge_st[i],(x,st)=>SYM[st]+x.type+(st==="missed"?" (missed)":""))
 :svg(r,r.gt.rooms,r.gt.edges,x=>x.type==="unknown"?"unscored":"found",()=>"found",x=>x.type)}
function ansSvgFor(r,m){if(m.metrics.cut_off)return `<svg viewBox="0 0 ${r.W} ${r.H}"><image href="${r.img}" width="${r.W}" height="${r.H}" opacity="0.55"/><text x="${r.W/2}" y="${r.H/2}" font-size="${r.W/28}" text-anchor="middle" fill="#dc3c3d">cut off: scored as empty</text></svg>`;
 if(!m.rooms.length)return `<svg viewBox="0 0 ${r.W} ${r.H}"><image href="${r.img}" width="${r.W}" height="${r.H}" opacity="0.55"/><text x="${r.W/2}" y="${r.H/2}" font-size="${Math.min(r.W,r.H)/16}" text-anchor="middle" fill="#dc3c3d">no usable rooms</text>${m.fmt&&m.fmt!=="ok"?`<text x="${r.W/2}" y="${r.H/2+Math.min(r.W,r.H)/11}" font-size="${Math.min(r.W,r.H)/30}" text-anchor="middle" fill="#dc3c3d">${esc(m.fmt)}</text>`:""}</svg>`;
 return svg(r,m.rooms,m.edges,x=>x.st,e=>e.st,(x,st)=>SYM[st]+x.type+conf(x)+(st==="extra"?" (extra)":""))}
function emptyAns(r,m){if(m.metrics.cut_off)return `<svg viewBox="0 0 ${r.W} ${r.H}"><image href="${r.img}" width="${r.W}" height="${r.H}" opacity="0.55"/><text x="${r.W/2}" y="${r.H/2}" font-size="${r.W/28}" text-anchor="middle" fill="#dc3c3d">cut off: scored as empty</text></svg>`;
 if(!m.rooms.length)return ansSvgFor(r,m);return null}
function gtRegSvgFor(r,m){const g=m.rg,nb=new Set(g.gt_nb);
 return svg(r,r.gt.rooms,r.gt.edges,x=>g.gt_room[x.id],(e,i)=>g.gt_edge[i],
  (x,st)=>SYM[st]+x.type+(st==="missed"?" (missed)":st==="merged"?" (merged across a wall/door)":nb.has(x.id)?" (drawn with neighbour)":""))}
function ansRegSvgFor(r,m){const e=emptyAns(r,m);if(e)return e;const g=m.rg;
 return svg(r,m.rooms,m.edges,x=>g.room[x.id],(e,i)=>g.edge[i],(x,st)=>SYM[st]+x.type+conf(x)+(g.cover[x.id]?` (covers ${g.cover[x.id]} rooms)`:"")+(st==="extra"?" (extra)":""))}
function plainSvg(r,m){if(m.metrics.cut_off)return `<svg viewBox="0 0 ${r.W} ${r.H}"><image href="${r.img}" width="${r.W}" height="${r.H}" opacity="0.55"/><text x="${r.W/2}" y="${r.H/2}" font-size="${r.W/28}" text-anchor="middle" fill="#dc3c3d">cut off: no usable answer</text></svg>`;
 return svg(r,m.rooms,m.edges,x=>x.type==="hallway"?"unscored":"found",()=>"ok",x=>x.id)}
function drawPanels(key){const r=DATA.records.find(x=>x.key===key),m=M(r),b=MB(r);
 const P=(s,c)=>`<div class="panel">${s}<div class="cap">${c}</div></div>`,L=t=>`<div class="rowlab">${t}</div>`;
 if(!r.gt){$("#panels").className="panels";$("#panels").innerHTML=L("No ground truth: answers shown ungraded (grey = corridor from step 1)")+P(plainSvg(r,m),esc(NAME(ms.value)))+
   (b?P(plainSvg(r,b),esc(NAME(cs.value))):P(`<svg viewBox="0 0 ${r.W} ${r.H}"><image href="${r.img}" width="${r.W}" height="${r.H}"/></svg>`,"The plan"));return}
 $("#panels").className="panels"+(b?" three":"");
 if(b){$("#panels").innerHTML=L("Region grade (primary)")+P(gtSvgFor(r,null),"Ground truth")+P(ansRegSvgFor(r,m),esc(NAME(ms.value)))+P(ansRegSvgFor(r,b),esc(NAME(cs.value)))+
   L("One-to-one matching")+`<div class="panel blank"></div>`+P(ansSvgFor(r,m),esc(NAME(ms.value)))+P(ansSvgFor(r,b),esc(NAME(cs.value)));return}
 $("#panels").innerHTML=L("Region grade (primary)")+P(gtRegSvgFor(r,m),"Ground truth: credited / not credited")+P(ansRegSvgFor(r,m),"Answer: "+esc(NAME(ms.value)))+
  L("One-to-one matching")+P(gtSvgFor(r,m),"Ground truth: found / missed")+P(ansSvgFor(r,m),"Answer: "+esc(NAME(ms.value)))}
const MAIN=["region_f1","region_precision","region_recall","region_type_acc","region_edge_f1","region_edge_precision","region_edge_recall","n_merge","n_merge_open","n_split","n_internal_door","parse_ok","room_precision","room_recall","room_f1","room_miou","type_acc","type_brier","type_conf_mean","edge_precision","edge_recall","edge_f1","edge_kind_acc","dir_acc","dir_acc_45","order_acc","side_count_abs_err","link_symmetry","n_pred_rooms","n_pred_edges","n_edge_tp","cut_off"];
const LOWER_BETTER=new Set(["type_brier","side_count_abs_err","cut_off"]);
const RG_TXT={found:"credited",unscored:"credited (type not scored)",missed:"missed",merged:"merged across wall/door"};
function regCell(m,g){if(!m)return "<td></td>";const st=m.rg.gt_room[g.id];return `<td><span class="pill ${st==="found"?"ok":st}">${RG_TXT[st]}</span>${m.rg.gt_nb.includes(g.id)?' <span class="hint">with neighbour</span>':""}</td>`}
function roomCells(m,g){if(!m)return "<td></td><td></td><td></td><td></td>";const pid=m.g2p[g.id],p=m.rooms.find(x=>x.id===pid),st=p?p.st:"missed";
 return `<td>${p?esc(p.type):"–"}</td><td class="num">${p&&p.conf!=null?(+p.conf).toFixed(2):"–"}</td><td class="num">${p&&p.iou!=null?p.iou.toFixed(2):"–"}</td><td><span class="pill ${st}">${st==="unscored"?"not scored":st}</span></td>`}
function edgeTable(m){let t="<table><thead><tr><th>Answer connection</th><th>Kind</th><th>Matches</th><th>Kind right?</th></tr></thead><tbody>";
 m.edges.forEach(e=>{t+=`<tr><td>${esc(e.a)} – ${esc(e.b)}</td><td>${e.kind}</td><td>${e.gt?`<span class="pill ok">${esc(e.gt.join(" – "))}</span>`:'<span class="pill wrong">no match</span>'}</td><td>${e.kind_ok==null?"–":e.kind_ok?"yes":'<span class="pill wrong">no</span>'}</td></tr>`});
 return t+"</tbody></table>"}
function answerBlock(m,label){return `<details><summary>${esc(label)}: as buildLang</summary><pre>${esc(m.bl)||"(nothing usable)"}</pre></details>
 <details ${m.metrics.cut_off?"open":""}><summary>${esc(label)}: raw response (${m.raw.length.toLocaleString()} characters, ${m.tokens??"?"} tokens, ${esc(m.finish??"?")})${m.repaired?" — format-repaired copy":""}</summary><pre>${esc(m.raw)}</pre></details>`}
function showNoGT(key,r,m,b,tg){const A=esc(NAME(ms.value)),Bn=b?esc(NAME(cs.value)):"";
 const others=DATA.models.filter(x=>x.slug!==ms.value&&r.models[x.slug]).map(x=>`<button data-m="${x.slug}">make ${esc(x.name)} the main model</button>`).join(" ");
 const info=mm=>`${mm.rooms.length} rooms${mm.n_corridors?` (${mm.n_corridors} corridor segments)`:""} · ${mm.edges.length} connections${mm.n_labels?` · ${mm.n_labels} room numbers read`:""}${mm.note?` · ${esc(mm.note)}`:""}`;
 $("#detail").innerHTML=`<h2>School plan ${esc(r.idx)} <span class="hint">· ${A}${b?" vs. "+Bn:""}</span></h2>
 <div class="meta">Source image <code>${esc(r.plan)}</code> · <b>no ground truth</b>: nothing here is graded. ${A}: ${info(m)}${b?` · ${Bn}: ${info(b)}`:""}</div>
 <div class="toggles"><label><input type="checkbox" id="t-room" ${tg.r?"checked":""}> rooms</label><label><input type="checkbox" id="t-lab" ${tg.l?"checked":""}> labels</label><label><input type="checkbox" id="t-edge" ${tg.e?"checked":""}> connections</label><a href="${r.img}" target="_blank">open plain image</a> ${others}</div>
 <div class="key">Blue = the answer's rooms and connections; grey = corridor segments drawn in step 1 (corridors-first only); solid door, dashed open; square = to the outside. Labels are room ids (numbers read off the plan where available). Full pages with Graphviz graphs: <code>reports/schools/</code>.</div>
 <div id="panels"></div>
 <h3>Answers</h3>${answerBlock(m,NAME(ms.value))}${b?answerBlock(b,NAME(cs.value)):""}`;
 drawPanels(key);
 ["#t-room","#t-lab","#t-edge"].forEach(id=>$(id).onchange=()=>drawPanels(key));
 document.querySelectorAll("#detail button[data-m]").forEach(bt=>bt.onclick=()=>{const old=ms.value;ms.value=bt.dataset.m;if(cs.value===ms.value)cs.value=old;renderList();show(key)});
 location.hash=key}
function show(key){{const r0=DATA.records.find(x=>x.key===key);if(r0&&!r0.models[ms.value]){ms.value=Object.keys(r0.models)[0];if(cs.value===ms.value)cs.value="";renderList()}}
 cur=key;const tg={r:$("#t-room")?.checked??true,l:$("#t-lab")?.checked??true,e:$("#t-edge")?.checked??true};
 const r=DATA.records.find(x=>x.key===key),m=M(r),b=MB(r);
 if(!r.gt){document.querySelectorAll("#list tr.sel").forEach(t=>t.classList.remove("sel"));const tr=document.querySelector(`#list tr[data-key="${key}"]`);if(tr){tr.classList.add("sel");tr.scrollIntoView({block:"nearest"})}
  return showNoGT(key,r,m,b,tg)}
 document.querySelectorAll("#list tr.sel").forEach(t=>t.classList.remove("sel"));
 const tr=document.querySelector(`#list tr[data-key="${key}"]`);if(tr){tr.classList.add("sel");tr.scrollIntoView({block:"nearest"})}
 const A=esc(NAME(ms.value)),Bn=b?esc(NAME(cs.value)):"";
 let scores;
 if(b){scores="<table class='cmp'><thead><tr><th>Metric</th><th>"+A+"</th><th>"+Bn+"</th><th>Difference</th></tr></thead><tbody>"+MAIN.map(k=>{const x=m.metrics[k],y=b.metrics[k];
   let d="–",cls="";if(x!=null&&y!=null){const dv=x-y;d=(dv>0?"+":"")+(PCT.has(k)?Math.round(dv*100)+" pts":k.startsWith("n_")?dv:dv.toFixed(2));
    const better=LOWER_BETTER.has(k)?dv<0:dv>0;cls=k.startsWith("n_")||dv===0?"":better?"pos":"neg"}
   return `<tr><td>${k}</td><td class="num">${fmt(k,x)}</td><td class="num">${fmt(k,y)}</td><td class="num ${cls}">${d}</td></tr>`}).join("")+"</tbody></table>"}
 else scores=`<div class="mgrid">${Object.entries(m.metrics).map(([k,v])=>`<div><span>${k}</span><span>${fmt(k,v)}</span></div>`).join("")}</div>`;
 let rt=`<table><thead><tr><th rowspan="2">Ground truth</th><th rowspan="2">Type</th><th colspan="5" class="grp">${A}</th>${b?`<th colspan="5" class="grp">${Bn}</th>`:""}</tr><tr>`+
  "<th>Region grade</th><th>Type</th><th>Conf.</th><th>IoU¹</th><th>One-to-one</th>".repeat(b?2:1)+"</tr></thead><tbody>";
 r.gt.rooms.forEach(g=>{rt+=`<tr><td>${esc(g.id)}</td><td>${esc(g.type)}</td>${regCell(m,g)}${roomCells(m,g)}${b?regCell(b,g)+roomCells(b,g):""}</tr>`});
 rt+="</tbody></table>";
 const extras=(mm,lab)=>{const used=new Set(Object.values(mm.g2p)),ex=mm.rooms.filter(x=>!used.has(x.id));
  const rx=mm.rooms.filter(x=>mm.rg.room[x.id]==="extra"),cov=mm.rooms.filter(x=>!used.has(x.id)&&mm.rg.room[x.id]!=="extra");
  return ex.length?`<p class="hint">${esc(lab)}: ${ex.length} answer room${ex.length>1?"s":""} with no one-to-one match: ${ex.map(x=>esc(x.type)+conf(x)).join(", ")}.
   Under the region grade ${rx.length?`${rx.length} ${rx.length>1?"are":"is"} extra (${rx.map(x=>esc(x.type)).join(", ")})`:"none is extra"}${cov.length?`; ${cov.length} ${cov.length>1?"are":"is"} credited as part of a region (${cov.map(x=>esc(x.type)+(mm.rg.cover[x.id]?`, covers ${mm.rg.cover[x.id]} rooms`:"")).join("; ")})`:""}.</p>`:""};
 let et=`<table><thead><tr><th rowspan="2">Ground-truth connection</th><th rowspan="2">Kind</th><th colspan="2" class="grp">${A}</th>${b?`<th colspan="2" class="grp">${Bn}</th>`:""}</tr><tr>${"<th>Region grade</th><th>One-to-one</th>".repeat(b?2:1)}</tr></thead><tbody>`;
 const pill=st=>`<span class="pill ${st==="found"?"ok":"missed"}">${st}</span>`;
 const RE={found:["ok","counts"],excused:["excused","excused (open, inside one drawn room)"],missed:["missed","missed"],hidden:["missed","missed (door hidden inside a drawn room)"]};
 const rpill=st=>`<span class="pill ${RE[st][0]}">${RE[st][1]}</span>`;
 r.gt.edges.forEach((e,i)=>{et+=`<tr><td>${esc(e.a)} – ${esc(e.b)}</td><td>${e.kind}</td><td>${rpill(m.rg.gt_edge[i])}</td><td>${pill(m.gt_edge_st[i])}</td>${b?`<td>${rpill(b.rg.gt_edge[i])}</td><td>${pill(b.gt_edge_st[i])}</td>`:""}</tr>`});
 et+="</tbody></table>";
 const others=DATA.models.filter(x=>x.slug!==ms.value&&r.models[x.slug]).map(x=>`<button data-m="${x.slug}">make ${esc(x.name)} the main model</button>`).join(" ");
 $("#detail").innerHTML=`<h2>${r.split} image ${r.idx} <span class="hint">· ${A}${b?" vs. "+Bn:""}</span></h2>
 ${held(r,ms.value)&&(!b||held(r,cs.value))?`<div class="meta"><span class="ho">held out</span> for ${A}${b?" and "+Bn:""}</div>`:`<div class="meta"><span class="nh">not held out</span> for ${esc(DATA.models.filter(x=>r.models[x.slug]&&!held(r,x.slug)).map(x=>x.name).join(", "))}: ${HELD_NOTE.replace("this model","that model")}.</div>`}
 <div class="meta">${r.difficulty} · ${r.style} style · ${r.n_rooms} rooms · ${r.n_edges} connections · ${r.n_floors} floor${r.n_floors>1?"s":""} · source ${esc(r.subset)} · plan ${esc(r.plan)}${cs.value&&cs.value!==ms.value&&!b?` · <i>no ${esc(NAME(cs.value))} answer for this image</i>`:""}${b&&b.fmt&&b.fmt!=="ok"?` · ${Bn} answer format: <b>${esc(b.fmt)}</b>`:""}</div>
 <div class="toggles"><label><input type="checkbox" id="t-room" ${tg.r?"checked":""}> rooms</label><label><input type="checkbox" id="t-lab" ${tg.l?"checked":""}> labels</label><label><input type="checkbox" id="t-edge" ${tg.e?"checked":""}> connections</label><a href="${r.img}" target="_blank">open plain image</a> ${others}</div>
 <div class="key">Rooms:<i style="background:var(--acc)"></i>ground truth${b?"":" found"}<i style="background:var(--good)"></i>✓ type right<i style="background:var(--bad)"></i>✗ type wrong<i class="d" style="border-color:var(--extra)"></i>+ extra<i class="d" style="border-color:var(--missed)"></i>− missed<i style="background:var(--neutral)"></i>type not scored (truth “unknown”) · Lines: blue counts as right, red wrong/missed, grey = open connection inside one drawn room (excused; region grade only); solid door, dashed open; square = to outside. Region grade: “− merged across a wall/door” = absorbed into a neighbour, no credit. Hover a shape for details.</div>
 <div id="panels"></div>
 <h3>Scores</h3>${scores}
 <h3>Rooms</h3>${rt}${extras(m,NAME(ms.value))}${b?extras(b,NAME(cs.value)):""}
 <h3>Connections</h3><details open><summary>Ground truth (${r.gt.edges.length})</summary>${et}</details>
 <details><summary>${A}'s connections (${m.edges.length})</summary>${edgeTable(m)}</details>${b?`<details><summary>${Bn}'s connections (${b.edges.length})</summary>${edgeTable(b)}</details>`:""}
 <h3>Answers</h3>${answerBlock(m,NAME(ms.value))}${b?answerBlock(b,NAME(cs.value)):""}
 <details><summary>Ground truth as buildLang</summary><pre>${esc(r.gt.bl)}</pre></details>`;
 drawPanels(key);
 ["#t-room","#t-lab","#t-edge"].forEach(id=>$(id).onchange=()=>drawPanels(key));
 document.querySelectorAll("#detail button[data-m]").forEach(bt=>bt.onclick=()=>{const old=ms.value;ms.value=bt.dataset.m;if(cs.value===ms.value)cs.value=old;renderList();show(key)});
 location.hash=key;}
document.querySelectorAll(".filters select,.filters input").forEach(el=>el.addEventListener("input",()=>{renderList();if(cur&&!view.find(r=>r.key===cur)){$("#detail").innerHTML='<div class="empty">Pick an image on the left.</div>';cur=null}else if(cur)show(cur)}));
$("#f-reset").onclick=()=>{document.querySelectorAll(".filters select").forEach(s=>{if(s.id!=="f-model"&&s.id!=="f-cmp")s.value=""});document.querySelectorAll(".filters input").forEach(i=>i.value="");renderList()};
document.addEventListener("keydown",e=>{if(["INPUT","SELECT"].includes(document.activeElement.tagName))return;
 if(!["ArrowDown","ArrowUp","j","k"].includes(e.key))return;e.preventDefault();const i=view.findIndex(r=>r.key===cur),
 n=(e.key==="ArrowDown"||e.key==="j")?Math.min(view.length-1,i+1):Math.max(0,i-1);if(view[n])show(view[n].key)});
renderList();const h=decodeURIComponent(location.hash.slice(1));if(h&&DATA.records.find(r=>r.key===h))show(h);else if(view[0])show(view[0].key);
</script></body></html>"""

if __name__ == "__main__":
    main()

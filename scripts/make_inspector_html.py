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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "inspector.html")
MODELS = [("gpu4b_best", "Trained 4B"), ("gpu4b_base", "Untrained 4B")]
METRIC_COLS = ["parse_ok", "room_precision", "room_recall", "room_f1", "room_miou", "type_acc", "type_brier",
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


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    models = [(s, n) for s, n in MODELS
              if any(os.path.exists(os.path.join(ROOT, "runs", sp, f"graded_{s}.csv")) for sp in ("val", "test"))]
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
                    "raw": raw, "bl": open(bl_p).read() if os.path.exists(bl_p) else "",
                    "finish": None if out is None else clean(out.get("finish_reason")),
                    "tokens": None if out is None else clean(out.get("generation_tokens")),
                }
            records.append(rec)
    data = {"models": [{"slug": s, "name": n} for s, n in models], "records": records}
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
.empty{color:var(--fg2);padding:30px}.hint{color:var(--fg2);font-size:12px}
</style></head><body>
<header><h1>Floor-graph answer inspector <span class="hint">· every graded image · ↑/↓ or j/k to move through the list</span></h1>
<div class="filters">
 <label>Model <select id="f-model"></select></label>
 <label>Split <select id="f-split"><option value="">all</option><option>val</option><option>test</option></select></label>
 <label>Difficulty <select id="f-diff"><option value="">all</option><option>small</option><option>medium</option><option>large</option></select></label>
 <label>Style <select id="f-style"><option value="">all</option><option>original</option><option>clean</option></select></label>
 <label>Source <select id="f-subset"><option value="">all</option><option>high_quality_architectural</option><option>high_quality</option><option>colorful</option></select></label>
 <label>Floors <select id="f-floors"><option value="">all</option><option value="1">1</option><option value="2">2+</option></select></label>
 <label>Rooms <input id="f-rmin" type="number" min="0" placeholder="min">–<input id="f-rmax" type="number" min="0" placeholder="max"></label>
 <label>Cut off <select id="f-cut"><option value="">any</option><option value="1">yes</option><option value="0">no</option></select></label>
 <label>Show <select id="f-flag"><option value="">all</option><option value="typeerr">has wrong room types</option><option value="missed">has missed rooms</option><option value="extra">has extra rooms</option><option value="edge0">connection F1 &lt; 0.5</option></select></label>
 <label>Plan <input id="f-q" type="text" placeholder="e.g. 9604" style="width:90px"></label>
 <button id="f-reset">Reset</button>
</div><div id="agg"></div></header>
<div class="wrap"><div id="list"></div><div id="detail"><div class="empty">Pick an image on the left.</div></div></div>
<script>
const DATA=__DATA__;
const $=s=>document.querySelector(s), esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const COLS=[["key","Image"],["difficulty","Size"],["style","Style"],["n_rooms","Rooms"],["room_f1","Room F1"],["room_miou","IoU"],["type_acc","Types"],["edge_f1","Conn. F1"],["cut_off","Cut"]];
const PCT=new Set(["type_acc","parse_ok","cut_off","edge_kind_acc","dir_acc","dir_acc_45","order_acc","link_symmetry","type_conf_mean"]);
const fmt=(k,v)=>v==null?"–":(typeof v!=="number"?esc(v):PCT.has(k)?Math.round(v*100)+"%":k.startsWith("n_")?v:v.toFixed(2));
let sortKey="key",sortDir=1,cur=null,view=[];
const ms=$("#f-model");DATA.models.forEach(m=>ms.insertAdjacentHTML("beforeend",`<option value="${m.slug}">${esc(m.name)}</option>`));
function M(r){return r.models[ms.value]}
function val(r,k){if(k==="key")return r.split==="val"?r.idx:1000+r.idx;if(k in r)return r[k];const m=M(r);return m?m.metrics[k]:null}
function flags(r){const m=M(r);if(!m)return{};return{typeerr:m.rooms.some(x=>x.st==="wrong"),extra:m.rooms.some(x=>x.st==="extra"),
 missed:Object.values(m.gt_room_st).includes("missed"),edge0:(m.metrics.edge_f1??0)<0.5}}
function filtered(){const g=id=>$(id).value, rmin=+g("#f-rmin")||0, rmax=+g("#f-rmax")||1e9, q=g("#f-q").trim();
 return DATA.records.filter(r=>M(r)&&(!g("#f-split")||r.split===g("#f-split"))&&(!g("#f-diff")||r.difficulty===g("#f-diff"))
  &&(!g("#f-style")||r.style===g("#f-style"))&&(!g("#f-subset")||r.subset===g("#f-subset"))
  &&(!g("#f-floors")||(g("#f-floors")==="1"?r.n_floors===1:r.n_floors>1))&&r.n_rooms>=rmin&&r.n_rooms<=rmax
  &&(!g("#f-cut")||String(M(r).metrics.cut_off?1:0)===g("#f-cut"))&&(!g("#f-flag")||flags(r)[g("#f-flag")])
  &&(!q||r.plan.includes(q)))}
function renderList(){view=filtered().sort((a,b)=>{const x=val(a,sortKey),y=val(b,sortKey);
  if(x==null&&y==null)return 0;if(x==null)return 1;if(y==null)return -1;return (x<y?-1:x>y?1:0)*sortDir});
 let h="<table><thead><tr>"+COLS.map(([k,n])=>`<th data-k="${k}" class="${k===sortKey?"sorted":""}">${n}${k===sortKey?(sortDir>0?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>";
 for(const r of view){const m=M(r).metrics;h+=`<tr data-key="${r.key}" class="${cur===r.key?"sel":""}"><td>${r.split} ${r.idx}</td><td>${r.difficulty}</td><td>${r.style}</td><td class="num">${r.n_rooms}</td>`+
  ["room_f1","room_miou","type_acc","edge_f1"].map(k=>`<td class="num">${fmt(k,m[k])}${m[k]!=null?`<span class="bar" style="width:${Math.round(m[k]*36)}px"></span>`:""}</td>`).join("")+
  `<td>${m.cut_off?'<span class="cut">cut</span>':""}</td></tr>`}
 $("#list").innerHTML=h+"</tbody></table>"+(view.length?"":'<div class="empty">No image matches these filters.</div>');
 const mean=k=>{const v=view.map(r=>M(r).metrics[k]).filter(x=>x!=null);return v.length?v.reduce((a,b)=>a+b,0)/v.length:null};
 $("#agg").innerHTML=`<b>${view.length}</b> images shown · mean room F1 <b>${fmt("room_f1",mean("room_f1"))}</b> · shape IoU <b>${fmt("room_miou",mean("room_miou"))}</b> · types <b>${fmt("type_acc",mean("type_acc"))}</b> · connection F1 <b>${fmt("edge_f1",mean("edge_f1"))}</b> · cut off <b>${view.filter(r=>M(r).metrics.cut_off).length}</b> <span class="hint">(means of per-image scores; the report's type and IoU figures pool rooms instead, so they differ slightly)</span>`;
 document.querySelectorAll("#list th").forEach(th=>th.onclick=()=>{const k=th.dataset.k;sortDir=k===sortKey?-sortDir:(k==="key"||k==="style"||k==="difficulty"?1:-1);sortKey=k;renderList()});
 document.querySelectorAll("#list tbody tr").forEach(tr=>tr.onclick=()=>show(tr.dataset.key));}
const COL={right:"var(--good)",wrong:"var(--bad)",extra:"var(--extra)",missed:"var(--missed)",unscored:"var(--neutral)",found:"var(--acc)",ok:"var(--acc)"};
function svg(r,rooms,edges,roomSt,edgeSt,labelOf){const fs=Math.max(14,r.W/40),lw=Math.max(2,r.W/420),showL=$("#t-lab")?.checked??true,showE=$("#t-edge")?.checked??true,showR=$("#t-room")?.checked??true;
 let s=`<svg viewBox="0 0 ${r.W} ${r.H}"><image href="${r.img}" width="${r.W}" height="${r.H}" opacity="0.55"/>`;
 if(showR)rooms.forEach((x,i)=>{const st=roomSt(x,i),c=COL[st]||"var(--neutral)",d=(st==="extra"||st==="missed")?` stroke-dasharray="${lw*4} ${lw*3}"`:"";
  s+=`<polygon data-room="${esc(x.id)}" points="${x.poly.map(p=>p.join(",")).join(" ")}" fill="${c}" fill-opacity="0.22" stroke="${c}" stroke-width="${lw}"${d}><title>${esc(labelOf(x,st))}</title></polygon>`});
 if(showE)edges.forEach((e,i)=>{const st=edgeSt(e,i),c=st==="ok"||st==="found"?"var(--acc)":"var(--bad)",[a,b]=e.p;
  s+=`<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${c}" stroke-width="${lw*1.3}"${e.kind==="open"?` stroke-dasharray="${lw*4} ${lw*3}"`:""}><title>${esc(e.a)} – ${esc(e.b)} (${e.kind}, ${st})</title></line>`;
  if(e.b==="exterior")s+=`<rect x="${b[0]-lw*2.5}" y="${b[1]-lw*2.5}" width="${lw*5}" height="${lw*5}" fill="${c}"/>`});
 if(showL&&showR)rooms.forEach((x,i)=>{const st=roomSt(x,i),t=labelOf(x,st),w=t.length*fs*0.55+6;
  s+=`<rect x="${x.c[0]-w/2}" y="${x.c[1]-fs*0.75}" width="${w}" height="${fs*1.45}" rx="3" fill="#fff" fill-opacity="0.85"/><text x="${x.c[0]}" y="${x.c[1]+fs*0.35}" font-size="${fs}" text-anchor="middle" fill="#191919" font-family="-apple-system,sans-serif">${esc(t)}</text>`});
 return s+"</svg>"}
const SYM={right:"✓ ",wrong:"✗ ",extra:"+ ",missed:"− ",unscored:"",found:""};
function show(key){cur=key;const tg={r:$("#t-room")?.checked??true,l:$("#t-lab")?.checked??true,e:$("#t-edge")?.checked??true};const r=DATA.records.find(x=>x.key===key),m=M(r);document.querySelectorAll("#list tr.sel").forEach(t=>t.classList.remove("sel"));
 const tr=document.querySelector(`#list tr[data-key="${key}"]`);if(tr){tr.classList.add("sel");tr.scrollIntoView({block:"nearest"})}
 const conf=x=>x.conf!=null?" "+(+x.conf).toFixed(1):"";
 const gtSvg=svg(r,r.gt.rooms,r.gt.edges,x=>x.type==="unknown"&&m.gt_room_st[x.id]==="found"?"unscored":m.gt_room_st[x.id],(e,i)=>m.gt_edge_st[i],(x,st)=>SYM[st]+x.type+(st==="missed"?" (missed)":""));
 const prSvg=m.metrics.cut_off?`<svg viewBox="0 0 ${r.W} ${r.H}"><image href="${r.img}" width="${r.W}" height="${r.H}" opacity="0.55"/><text x="${r.W/2}" y="${r.H/2}" font-size="${r.W/28}" text-anchor="middle" fill="#dc3c3d">cut off: scored as empty</text></svg>`
  :svg(r,m.rooms,m.edges,x=>x.st,e=>e.st,(x,st)=>SYM[st]+x.type+conf(x)+(st==="extra"?" (extra)":""));
 const mg=Object.entries(m.metrics).map(([k,v])=>`<div><span>${k}</span><span>${fmt(k,v)}</span></div>`).join("");
 const gtById=Object.fromEntries(r.gt.rooms.map(x=>[x.id,x]));
 let rt="<table><thead><tr><th>Ground truth</th><th>GT type</th><th>Answer room</th><th>Answer type</th><th>Conf.</th><th>IoU</th><th>Result</th></tr></thead><tbody>";
 const used=new Set();
 r.gt.rooms.forEach(g=>{const pid=m.g2p[g.id],p=m.rooms.find(x=>x.id===pid);if(p)used.add(p.id);const st=p?p.st:"missed";
  rt+=`<tr data-hl="${esc(g.id)}"><td>${esc(g.id)}</td><td>${esc(g.type)}</td><td>${p?esc(p.id):"–"}</td><td>${p?esc(p.type):"–"}</td><td class="num">${p&&p.conf!=null?(+p.conf).toFixed(2):"–"}</td><td class="num">${p&&p.iou!=null?p.iou.toFixed(2):"–"}</td><td><span class="pill ${st}">${st==="unscored"?"type not scored":st}</span></td></tr>`});
 m.rooms.filter(x=>!used.has(x.id)).forEach(p=>{rt+=`<tr><td>–</td><td>–</td><td>${esc(p.id)}</td><td>${esc(p.type)}</td><td class="num">${p.conf!=null?(+p.conf).toFixed(2):"–"}</td><td class="num">–</td><td><span class="pill extra">extra</span></td></tr>`});
 rt+="</tbody></table>";
 let et="<table><thead><tr><th>Ground-truth connection</th><th>Kind</th><th>In answer?</th></tr></thead><tbody>";
 r.gt.edges.forEach((e,i)=>{const st=m.gt_edge_st[i];et+=`<tr><td>${esc(e.a)} – ${esc(e.b)}</td><td>${e.kind}</td><td><span class="pill ${st==="found"?"ok":"missed"}">${st}</span></td></tr>`});
 et+="</tbody></table>";
 let pt="<table><thead><tr><th>Answer connection</th><th>Kind</th><th>Matches</th><th>Kind right?</th></tr></thead><tbody>";
 m.edges.forEach(e=>{pt+=`<tr><td>${esc(e.a)} – ${esc(e.b)}</td><td>${e.kind}</td><td>${e.gt?`<span class="pill ok">${esc(e.gt.join(" – "))}</span>`:'<span class="pill wrong">no match</span>'}</td><td>${e.kind_ok==null?"–":e.kind_ok?"yes":'<span class="pill wrong">no</span>'}</td></tr>`});
 pt+="</tbody></table>";
 const others=DATA.models.filter(x=>x.slug!==ms.value&&r.models[x.slug]).map(x=>`<button data-m="${x.slug}">see ${esc(x.name)}</button>`).join(" ");
 $("#detail").innerHTML=`<h2>${r.split} image ${r.idx} <span class="hint">· ${esc(DATA.models.find(x=>x.slug===ms.value).name)}</span> ${others}</h2>
 <div class="meta">${r.difficulty} · ${r.style} style · ${r.n_rooms} rooms · ${r.n_edges} connections · ${r.n_floors} floor${r.n_floors>1?"s":""} · source ${esc(r.subset)} · plan ${esc(r.plan)} · ${m.tokens??"?"} tokens generated (${esc(m.finish??"?")})</div>
 <div class="toggles"><label><input type="checkbox" id="t-room" ${tg.r?"checked":""}> rooms</label><label><input type="checkbox" id="t-lab" ${tg.l?"checked":""}> labels</label><label><input type="checkbox" id="t-edge" ${tg.e?"checked":""}> connections</label><a href="${r.img}" target="_blank">open plain image</a></div>
 <div class="key">Rooms:<i style="background:var(--acc)"></i>found<i style="background:var(--good)"></i>✓ type right<i style="background:var(--bad)"></i>✗ type wrong<i class="d" style="border-color:var(--extra)"></i>+ extra<i class="d" style="border-color:var(--missed)"></i>− missed<i style="background:var(--neutral)"></i>type not scored (truth “unknown”) · Lines: blue matches, red wrong/missed; solid door, dashed open; square = to outside. Hover a shape for details.</div>
 <div class="panels"><div class="panel">${gtSvg}<div class="cap">Ground truth</div></div><div class="panel">${prSvg}<div class="cap">Answer</div></div></div>
 <h3>Scores</h3><div class="mgrid">${mg}</div>
 <h3>Rooms</h3>${rt}
 <h3>Connections</h3><details open><summary>Ground truth (${r.gt.edges.length})</summary>${et}</details><details open><summary>Answer (${m.edges.length})</summary>${pt}</details>
 <h3>Answer</h3><details><summary>As buildLang</summary><pre>${esc(m.bl)||"(nothing usable)"}</pre></details>
 <details ${m.metrics.cut_off?"open":""}><summary>Raw response (${m.raw.length.toLocaleString()} characters)</summary><pre>${esc(m.raw)}</pre></details>
 <details><summary>Ground truth as buildLang</summary><pre>${esc(r.gt.bl)}</pre></details>`;
 ["#t-room","#t-lab","#t-edge"].forEach(id=>$(id).onchange=()=>_redraw(key));
 document.querySelectorAll("#detail button[data-m]").forEach(b=>b.onclick=()=>{ms.value=b.dataset.m;renderList();show(key)});
 location.hash=key;}
function _redraw(key){const r=DATA.records.find(x=>x.key===key),m=M(r),p=document.querySelectorAll(".panel svg");
 if(!p.length)return;const conf=x=>x.conf!=null?" "+(+x.conf).toFixed(1):"";
 p[0].outerHTML=svg(r,r.gt.rooms,r.gt.edges,x=>x.type==="unknown"&&m.gt_room_st[x.id]==="found"?"unscored":m.gt_room_st[x.id],(e,i)=>m.gt_edge_st[i],(x,st)=>SYM[st]+x.type+(st==="missed"?" (missed)":""));
 if(!m.metrics.cut_off)document.querySelectorAll(".panel svg")[1].outerHTML=svg(r,m.rooms,m.edges,x=>x.st,e=>e.st,(x,st)=>SYM[st]+x.type+conf(x)+(st==="extra"?" (extra)":""));}
document.querySelectorAll(".filters select,.filters input").forEach(el=>el.addEventListener("input",()=>{renderList();if(cur&&!view.find(r=>r.key===cur)){$("#detail").innerHTML='<div class="empty">Pick an image on the left.</div>';cur=null}else if(cur)show(cur)}));
$("#f-reset").onclick=()=>{document.querySelectorAll(".filters select").forEach(s=>{if(s.id!=="f-model")s.value=""});document.querySelectorAll(".filters input").forEach(i=>i.value="");renderList()};
document.addEventListener("keydown",e=>{if(["INPUT","SELECT"].includes(document.activeElement.tagName))return;
 if(!["ArrowDown","ArrowUp","j","k"].includes(e.key))return;e.preventDefault();const i=view.findIndex(r=>r.key===cur),
 n=(e.key==="ArrowDown"||e.key==="j")?Math.min(view.length-1,i+1):Math.max(0,i-1);if(view[n])show(view[n].key)});
renderList();const h=decodeURIComponent(location.hash.slice(1));if(h&&DATA.records.find(r=>r.key===h))show(h);else if(view[0])show(view[0].key);
</script></body></html>"""

if __name__ == "__main__":
    main()

"""Build the local HTML results page for the fine-tuned Qwen3.5-4B run.

    python scripts/make_results_html.py                       # trained model only
    python scripts/make_results_html.py --base gpu4b_base     # adds the untrained baseline (val only)

Reads the graded files written by `run_benchmark.py grade` (runs/{val,test}/graded_<slug>.csv,
rooms_<slug>.csv, pred_<slug>/, out_<slug>.csv), the training set (runs/train/items.csv) and the
training log (runs/gpu_4b/log.jsonl). Writes reports/gpu_4b_results.html plus pictures in
reports/gpu_4b_results/ (kept out of git: they are CubiCasa5K images, CC BY-NC 4.0).
The baseline section and the baseline panels in the examples fill in automatically once
runs/val/graded_<base>.csv exists; until then they say "pending".
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_HTML = os.path.join(ROOT, "reports", "gpu_4b_results.html")
IMG_DIR = os.path.join(ROOT, "reports", "gpu_4b_results")
IMG_REL = "gpu_4b_results"

# Status colours (reference palette, fixed roles). Always paired with a text mark.
GOOD, BAD, EXTRA, MISSED, NEUTRAL = "#0aac23", "#dc3c3d", "#f18a59", "#fbb315", "#8a8a8a"
EDGE_OK = "#257de0"
# Primary grade: the region grade (src/floorgraph/regions.py). Secondary: one-to-one matching, which is also the only
# source of shape overlap, door/open, direction and order.
METRICS_PRIMARY = [("region_f1", "Rooms found (F1)"), ("region_precision", "Room precision"), ("region_recall", "Room recall"),
                   ("region_type_acc", "Room type correct"), ("region_edge_f1", "Connections (F1)"),
                   ("region_edge_precision", "Connection precision"), ("region_edge_recall", "Connection recall"),
                   ("parse_ok", "Valid JSON answer"), ("cut_off", "Cut off (scored 0)")]
METRICS = [("room_f1", "Rooms found (F1)"), ("room_miou", "Room shape overlap (mean IoU)"),
           ("type_acc", "Room type correct"), ("edge_f1", "Connections (F1)"),
           ("edge_kind_acc", "Door vs. open correct"), ("dir_acc", "Side direction correct"),
           ("order_acc", "Neighbour order correct"), ("parse_ok", "Valid JSON answer"),
           ("cut_off", "Cut off (scored 0)")]

# Examples: (split, img_index, heading, explanation). Each gets an untrained-model panel once that split is graded.
EXAMPLES = [
    ("val", 28, "A typical good answer",
     "A medium plan in the original style. Every room is found, every type is right and nearly every "
     "connection is right. Many plans look like this."),
    ("val", 21, "Same plan, two styles (1/2): original",
     "The original drawing carries room labels (Finnish abbreviations like MH, KPH), fixtures and furniture. "
     "The model types every room correctly."),
    ("val", 31, "Same plan, two styles (2/2): clean",
     "The clean render of the same plan keeps only walls, doors and windows. Rooms and connections score the "
     "same as the original (F1 0.95 / 0.91), but only 1 of the 6 rooms with a known type is typed right, mostly "
     "with confidence 1.0. Without fixtures a kitchen and an entry can look much alike."),
    ("val", 45, "Large plans are hardest",
     "A 23-room original plan with three floors drawn on one sheet. The model ignored the whole top floor "
     "(5 rooms) and garbled the hallway area of the right-hand floor, so room F1 is 0.63 and connection F1 0.58. "
     "Its clean twin scored room F1 0.94 and connection F1 0.90."),
    ("val", 15, "An open-plan merge that the region grade forgives",
     "A small clean plan. The model drew the L-shaped hallway and the kitchen, which are open to each other, as one "
     "room. Every door opens off that hallway, so under one-to-one matching the hallway goes unmatched and no "
     "connection can match (connection F1 0). The region grade treats the two as one space and every connection "
     "counts (connection F1 1.0). The model also hedged on types, calling every room \u201croom\u201d at confidence 0.3."),
    ("test", 127, "A cut-off answer",
     "One of 3 test answers that never finished. The model got stuck repeating the same four corner points "
     "until it hit the 6,500-token limit, so the answer scores 0. All 3 are large plans (28–34 rooms)."),
]


# ---------------------------------------------------------------- data

def load_task(path):
    if not os.path.exists(path):
        return {"rooms": []}
    with open(path) as fh:
        return json.load(fh)


def edges_of(task):
    """{(a, b) sorted pair or (a, 'exterior'): kind} from the sides' links."""
    out = {}
    for r in task.get("rooms", []):
        for s in r.get("sides", []):
            for l in s.get("links", []):
                kind = "open" if l.startswith("|") else "door"
                b = l.lstrip("|")
                key = (r["id"], b) if b == "exterior" else tuple(sorted((r["id"], b)))
                out.setdefault(key, kind)
    return out


def rep_point(poly):
    try:
        p = Polygon(poly)
        if not p.is_valid:
            p = p.buffer(0)
        q = p.representative_point()
        return q.x, q.y
    except Exception:
        return sum(x for x, _ in poly) / len(poly), sum(y for _, y in poly) / len(poly)


def ext_point(room, target="exterior"):
    """Midpoint of the side that carries an exterior link."""
    poly = room["polygon"]
    for i, s in enumerate(room.get("sides", [])):
        if any(l.lstrip("|") == target for l in s.get("links", [])) and i < len(poly):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    return None


# ---------------------------------------------------------------- drawing

def font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf",
              "DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/Library/Fonts/Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def hex_rgba(h, a):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (a,)


def dashed_line(d, a, b, fill, width, dash=10):
    L = math.dist(a, b)
    if L == 0:
        return
    n = max(1, int(L // dash))
    for k in range(0, n, 2):
        t0, t1 = k / n, min(1, (k + 1) / n)
        d.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)], fill=fill, width=width)


def draw_panel(img_path, task, room_status, edge_status, out_path, width=720, conf=False):
    """room_status: id -> (colour, label, dashed). edge_status: edge key -> colour."""
    base = Image.open(img_path).convert("RGB")
    W, H = base.size
    sc = lambda p: (p[0] / 1000 * W, p[1] / 1000 * H)
    base = Image.blend(base, Image.new("RGB", base.size, "white"), 0.45).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rooms = {r["id"]: r for r in task.get("rooms", []) if len(r.get("polygon", [])) >= 3}
    lw = max(2, W // 400)
    for rid, r in rooms.items():
        col, _, dashed = room_status.get(rid, (NEUTRAL, "", False))
        pts = [sc(p) for p in r["polygon"]]
        d.polygon(pts, fill=hex_rgba(col, 60))
        ring = pts + [pts[0]]
        for a, b in zip(ring, ring[1:]):
            (dashed_line if dashed else lambda d_, a_, b_, fill, width: d_.line([a_, b_], fill=fill, width=width))(
                d, a, b, fill=hex_rgba(col, 255), width=lw)
    centers = {rid: sc(rep_point(r["polygon"])) for rid, r in rooms.items()}
    for key, kind in edges_of(task).items():
        a, b = key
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
        col = edge_status.get(key, EDGE_OK)
        if kind == "open":
            dashed_line(d, centers[a], pb, hex_rgba(col, 255), lw + 1, dash=8)
        else:
            d.line([centers[a], pb], fill=hex_rgba(col, 255), width=lw + 1)
        if b == "exterior":
            r_ = lw * 2.5
            d.rectangle([pb[0] - r_, pb[1] - r_, pb[0] + r_, pb[1] + r_], fill=hex_rgba(col, 255))
    f = font(max(15, W // 50))
    for rid, r in rooms.items():
        _, label, _ = room_status.get(rid, (NEUTRAL, r.get("type", ""), False))
        x, y = centers[rid]
        bb = d.textbbox((x, y), label, font=f, anchor="mm")
        d.rounded_rectangle([bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2], radius=3, fill=(255, 255, 255, 215))
        d.text((x, y), label, font=f, fill=(25, 25, 25, 255), anchor="mm")
    im = Image.alpha_composite(base, layer).convert("RGB")
    im.thumbnail((width, width))
    im.save(out_path, quality=82)


def region_figures(split, idx, slug, tag, pred=None, gt=None):
    """Ground truth and one model's answer, coloured by the region grade (what counts and what doesn't).
    pred / gt: tasks to draw in place of runs/<split>/pred_<slug>/ and the stored ground truth."""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from floorgraph.regions import grade_regions
    gt = gt if gt is not None else load_task(os.path.join(ROOT, "runs", split, "gt", f"{idx:05d}.json"))
    pred = pred if pred is not None else load_task(os.path.join(ROOT, "runs", split, f"pred_{slug}", f"{idx:05d}.json"))
    m, d = grade_regions(pred, gt, explain=True)
    gtype = {r["id"]: r["type"] for r in gt["rooms"]}
    cred_g, cred_p = d["credited_gt"], d["credited_pred"]
    # answer panel
    rs, wrong = {}, []
    for r in pred["rooms"]:
        conf = r.get("type_confidence")
        c = f" {conf:.1f}" if isinstance(conf, (int, float)) else ""
        pid = r["id"]
        if pid not in cred_p:
            rs[pid] = (EXTRA, f"+ {r['type']} (extra)", True)
            continue
        reg = d["region_of_pred"].get(pid)
        gts = [g for g in (reg["gt"] if reg else [d["match"].get(pid)]) if g in cred_g and g is not None]
        if pid in d["match"] and d["match"][pid] not in gts:
            gts.append(d["match"][pid])
        known = [gtype[g] for g in gts if gtype.get(g) not in (None, "unknown")]
        more = f" (covers {len(gts)} rooms)" if len(gts) > 1 else ""
        if not known:
            rs[pid] = (NEUTRAL, f"{r['type']}{c} (gt unknown){more}", False)
        elif r["type"] in known:
            rs[pid] = (GOOD, f"✓ {r['type']}{c}{more}", False)
        else:
            rs[pid] = (BAD, f"✗ {r['type']}{c}{more}", False)
            wrong.append(("/".join(sorted(set(known))), r["type"], conf))
    pcol = {"correct": EDGE_OK, "excused": NEUTRAL, "wrong": BAD, "extra inside": BAD}
    es = {k: pcol[v] for k, v in d["pred_edges"].items()}
    fn_p = f"{split}_{idx:05d}_{tag}.jpg"
    draw_panel(os.path.join(ROOT, "runs", split, "images", f"{idx:05d}.png"), pred, rs, es, os.path.join(IMG_DIR, fn_p))
    # ground-truth panel
    rg = {}
    for r in gt["rooms"]:
        gid, reg = r["id"], d["region_of_gt"].get(r["id"])
        if gid in cred_g:
            merged = reg is not None and len(reg["gt"]) > 1
            rg[gid] = (NEUTRAL if r["type"] == "unknown" else EDGE_OK, r["type"] + (" (drawn with neighbour)" if merged else ""), False)
        elif reg is not None:
            rg[gid] = (MISSED, f"− {r['type']} (merged across a wall/door)", True)
        else:
            rg[gid] = (MISSED, f"− {r['type']} (missed)", True)
    gcol = {"found": EDGE_OK, "excused": NEUTRAL, "missed": BAD, "missed inside": BAD}
    eg = {k: gcol[v] for k, v in d["gt_edges"].items()}
    fn_g = f"{split}_{idx:05d}_gt_{tag}.jpg"
    draw_panel(os.path.join(ROOT, "runs", split, "images", f"{idx:05d}.png"), gt, rg, eg, os.path.join(IMG_DIR, fn_g))
    return fn_g, fn_p, wrong, m, d


# ---------------------------------------------------------------- html helpers

def esc(s):
    return html.escape(str(s))


def fmt(v, metric=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if metric in ("type_acc", "region_type_acc", "parse_ok", "cut_off", "edge_kind_acc", "dir_acc", "order_acc"):
        return f"{100 * v:.0f}%"
    return f"{v:.2f}"


def nice_top(vmax, n=4):
    """Round axis maximum so that n ticks land on 1/2/2.5/5 x 10^k steps."""
    if vmax <= 0:
        return 1.0, 0.25
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return step * math.ceil(vmax / step - 1e-9), step


def bar_chart(items, unit="", max_v=None, color="var(--series-1)", label_w=110, fmt_v=lambda v: f"{v:,}"):
    """Horizontal single-series bars as HTML; hover tooltip from data-tip; values printed at bar ends."""
    max_v = max_v or max(v for _, v in items)
    rows = []
    for name, v in items:
        w = 100 * v / max_v if max_v else 0
        rows.append(f'<div class="hb-row" data-tip="{esc(name)}: {esc(fmt_v(v))}{esc(unit)}">'
                    f'<span class="hb-lab" style="width:{label_w}px">{esc(name)}</span>'
                    f'<span class="hb-track"><span class="hb-bar" style="width:{w:.1f}%;background:{color}"></span>'
                    f'</span><span class="hb-val">{esc(fmt_v(v))}</span></div>')
    return '<div class="hbars">' + "".join(rows) + "</div>"


def column_chart(bins, height=150, color="var(--series-1)", xlabel="", tip=lambda lab, v: f"{lab} rooms: {v:,} plans", every=5):
    """Vertical columns (a histogram) as inline SVG with per-column hover tooltips."""
    n = len(bins)
    max_v, step = nice_top(max(v for _, v in bins))
    W, pad_l, pad_b, gap = 640, 36, 34, 2
    bw = (W - pad_l) / n
    out = [f'<svg class="chart" viewBox="0 -12 {W} {height + pad_b + 12}" role="img" aria-label="{esc(xlabel)}">']
    for t in range(0, int(round(max_v / step)) + 1):
        val = step * t
        y = height - height * val / max_v
        out.append(f'<line x1="{pad_l}" x2="{W}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{pad_l - 6}" y="{y + 4:.1f}" class="axis" text-anchor="end">{val:,.0f}</text>')
    for i, (lab, v) in enumerate(bins):
        h = height * v / max_v if max_v else 0
        x = pad_l + i * bw + gap / 2
        r = min(4, (bw - gap) / 2, h)
        out.append(f'<g class="col" data-tip="{esc(tip(lab, v))}">'
                   f'<rect x="{pad_l + i * bw:.1f}" y="0" width="{bw:.1f}" height="{height}" fill="transparent"/>'
                   f'<path d="M{x:.1f},{height} V{height - h + r:.1f} q0,-{r:.1f} {r:.1f},-{r:.1f} '
                   f'H{x + bw - gap - r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} V{height} Z" fill="{color}"/></g>')
        if i % every == 0 or i == n - 1:
            out.append(f'<text x="{x + (bw - gap) / 2:.1f}" y="{height + 16}" class="axis" text-anchor="middle">{esc(lab)}</text>')
    out.append(f'<text x="{(W + pad_l) / 2}" y="{height + 31}" class="axis" text-anchor="middle">{esc(xlabel)}</text></svg>')
    return "".join(out)


def line_chart(series, height=200, ylabel="loss"):
    """series: [(name, colour_var, [(x, y), ...], dashed)]. One y-axis, both series in the same unit."""
    W, pad_l, pad_b, pad_r = 640, 44, 34, 90
    xs = [x for _, _, pts, _ in series for x, _ in pts]
    ys = [y for _, _, pts, _ in series for _, y in pts]
    x0, x1, y0, y1 = 0, max(xs), 0, max(ys) * 1.05
    X = lambda x: pad_l + (W - pad_l - pad_r) * (x - x0) / (x1 - x0)
    Y = lambda y: height - height * (y - y0) / (y1 - y0)
    out = [f'<svg class="chart" viewBox="0 -12 {W} {height + pad_b + 12}" role="img" aria-label="loss over training">']
    for t in range(5):
        v = y1 * t / 4
        out.append(f'<line x1="{pad_l}" x2="{W - pad_r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                   f'<text x="{pad_l - 6}" y="{Y(v) + 4:.1f}" class="axis" text-anchor="end">{v:.2f}</text>')
    for t in range(0, int(x1) + 1, 500):
        out.append(f'<text x="{X(t):.1f}" y="{height + 16}" class="axis" text-anchor="middle">{t}</text>')
    out.append(f'<text x="{(W - pad_r + pad_l) / 2}" y="{height + 31}" class="axis" text-anchor="middle">optimizer step</text>')
    for name, col, pts, dashed in series:
        path = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2"'
                   f'{" stroke-dasharray=\"5 4\"" if dashed else ""}/>')
        lx, ly = pts[-1]
        dy = -8 if dashed else 14  # validation label above its line, training below
        out.append(f'<text x="{X(lx) + 6:.1f}" y="{Y(ly) + dy:.1f}" class="lab">{esc(name)}</text>')
        if dashed:  # sparse points: give each a marker and a tooltip
            for x, y in pts:
                out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" fill="{col}" stroke="var(--surface-1)" '
                           f'stroke-width="2" data-tip="step {x}: {name} {y:.3f}"/>')
    out.append("</svg>")
    return "".join(out)


def grouped_bars(groups, series, values, max_v=1.0, fmtv=lambda v: f"{100 * v:.0f}%", ticks=None):
    """Small grouped-column chart: groups on x, 2 series. values[(group, series)] -> float."""
    W, H, pad_b, pad_l = 300, 120, 22, 36
    gw = (W - pad_l) / len(groups)
    bw = (gw - 14) / len(series)
    out = [f'<svg class="chart small" viewBox="-4 -12 {W + 4} {H + pad_b + 12}" role="img">']
    for t in (ticks or (0, 0.5 * max_v, max_v)):
        y = H - H * t / max_v
        out.append(f'<line x1="{pad_l}" x2="{W}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{pad_l - 4}" y="{y + 4:.1f}" class="axis" text-anchor="end">{fmtv(t)}</text>')
    for gi, g in enumerate(groups):
        for si, (s, col) in enumerate(series):
            v = values.get((g, s))
            if v is None or math.isnan(v):
                continue
            h = H * v / max_v
            x = pad_l + gi * gw + 7 + si * bw
            r = min(4, h, (bw - 2) / 2)
            out.append(f'<path data-tip="{esc(g)}, {esc(s)}: {fmtv(v)}" d="M{x:.1f},{H} V{H - h + r:.1f} '
                       f'q0,-{r:.1f} {r:.1f},-{r:.1f} H{x + bw - 2 - r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} V{H} Z" fill="{col}"/>')
        out.append(f'<text x="{pad_l + gi * gw + gw / 2:.1f}" y="{H + 15}" class="axis" text-anchor="middle">{esc(g)}</text>')
    out.append("</svg>")
    return "".join(out)


def multi_columns(labels, series, values, height=170, marker=None, ylabel="", tipf=lambda l, s, v: f"{l}, {s}: {100 * v:.0f}%"):
    """Wide grouped columns, shares 0..1 on one axis; series [(name, colour)]; values[(label, series)].
    marker = (position between columns as an index boundary, text) draws a dashed vertical line."""
    W, pad_l, pad_b = 700, 40, 36
    n = len(labels)
    vmax = max([v for v in values.values() if v is not None] + [0.01])
    top, step = nice_top(vmax)
    gw = (W - pad_l) / n
    bw = (gw - 8) / len(series)
    out = [f'<svg class="chart" viewBox="0 -14 {W} {height + pad_b + 14}" role="img" aria-label="{esc(ylabel)}">']
    for t in range(int(round(top / step)) + 1):
        v = step * t
        y = height - height * v / top
        out.append(f'<line x1="{pad_l}" x2="{W}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{pad_l - 6}" y="{y + 4:.1f}" class="axis" text-anchor="end">{100 * v:.0f}%</text>')
    for gi, lab in enumerate(labels):
        for si, (sname, col) in enumerate(series):
            v = values.get((lab, sname))
            if not v:
                continue
            h = height * v / top
            x = pad_l + gi * gw + 4 + si * bw
            r = min(4, h, (bw - 2) / 2)
            out.append(f'<path data-tip="{esc(tipf(lab, sname, v))}" d="M{x:.1f},{height} V{height - h + r:.1f} q0,-{r:.1f} {r:.1f},-{r:.1f} '
                       f'H{x + bw - 2 - r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} V{height} Z" fill="{col}"/>')
        out.append(f'<text x="{pad_l + gi * gw + gw / 2:.1f}" y="{height + 15}" class="axis" text-anchor="middle">{esc(lab)}</text>')
    if marker:
        mx = pad_l + marker[0] * gw
        out.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="-6" y2="{height}" stroke="var(--text-secondary)" stroke-dasharray="4 3"/>'
                   f'<text x="{mx + 5:.1f}" y="2" class="lab">{esc(marker[1])}</text>')
    out.append(f'<text x="{(W + pad_l) / 2}" y="{height + 32}" class="axis" text-anchor="middle">{esc(ylabel)}</text></svg>')
    return "".join(out)


def hbars_multi(rows, series, values, fmt_v=lambda v: f"{100 * v:.0f}%", label_w=150):
    """Horizontal bars, one thin bar per series inside each row; values[(row, series)] in 0..1."""
    vmax = max([v for v in values.values() if v] + [0.01])
    h = ['<div class="hbars">']
    for name in rows:
        h.append(f'<div class="hb-group"><span class="hb-lab" style="width:{label_w}px">{esc(name)}</span><span class="hb-stack">')
        for sname, col in series:
            v = values.get((name, sname)) or 0
            h.append(f'<span class="hb-row" data-tip="{esc(name)}, {esc(sname)}: {esc(fmt_v(v))}"><span class="hb-track">'
                     f'<span class="hb-bar" style="width:{100 * v / vmax:.1f}%;background:{col}"></span></span>'
                     f'<span class="hb-val">{esc(fmt_v(v))}</span></span>')
        h.append('</span></div>')
    return "".join(h) + "</div>"


def dumbbell(rows, left_name, right_name, left_col="var(--text-secondary)", right_col="var(--series-1)"):
    """rows: [(label, left value, right value)] in 0..1 on one shared axis; a line joins the two dots."""
    W, pad_l, row_h, pad_t = 700, 150, 26, 22
    H = pad_t + row_h * len(rows) + 24
    X = lambda v: pad_l + (W - pad_l - 50) * v
    out = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(left_name)} vs {esc(right_name)}">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{pad_t - 6}" y2="{H - 22}" class="grid"/>'
                   f'<text x="{X(t):.1f}" y="{H - 8}" class="axis" text-anchor="middle">{t:.2f}</text>')
    for i, (lab, a, b) in enumerate(rows):
        y = pad_t + row_h * i + row_h / 2
        out.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" class="lab" text-anchor="end">{esc(lab)}</text>'
                   f'<line x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)" stroke-width="3"/>'
                   f'<circle cx="{X(a):.1f}" cy="{y:.1f}" r="5" fill="{left_col}" stroke="var(--surface-1)" stroke-width="2" '
                   f'data-tip="{esc(lab)}: {esc(left_name)} {a:.2f}"/>'
                   f'<circle cx="{X(b):.1f}" cy="{y:.1f}" r="5" fill="{right_col}" stroke="var(--surface-1)" stroke-width="2" '
                   f'data-tip="{esc(lab)}: {esc(right_name)} {b:.2f}"/>'
                   f'<text x="{X(max(a, b)) + 10:.1f}" y="{y + 4:.1f}" class="axis">+{b - a:.2f}</text>')
    return "".join(out) + "</svg>"


WORKED = ("test", 95)       # open-plan merge: counts
COUNTER = ("test", 7)       # merge that also swallows a room behind a door: partly counts


def _conn_rows(gt, pred, d):
    """One row per true connection: (text, kind, region-grade outcome, one-to-one outcome)."""
    gtype = {r["id"]: r["type"] for r in gt["rooms"]}
    match = d["match"]
    pe = edges_of(pred)
    mapped = set()
    for (a, b) in pe:
        ga = match.get(a)
        if b == "exterior":
            if ga:
                mapped.add((ga, "exterior"))
        elif ga and match.get(b):
            mapped.add(tuple(sorted((ga, match[b]))))
    name = lambda x: "outside" if x == "exterior" else f"{gtype[x]} ({x.split('_')[-1]})" if \
        sum(t == gtype[x] for t in gtype.values()) > 1 else gtype[x]
    verdict = {"found": "✓ counts", "excused": "excused (open, inside one drawn room)",
               "missed": "✗ missed", "missed inside": "✗ missed (door hidden inside a drawn room)"}
    rows = []
    for (a, b), kind in edges_of(gt).items():
        st = d["gt_edges"].get((a, b), "missed")
        rows.append((f"{name(a)} ↔ {name(b)}", kind, verdict[st], "✓" if (a, b) in mapped else "✗"))
    return rows


def grading_section(slug):
    fg, fp, _, m, d = region_figures(*WORKED, slug, "worked")
    gt = load_task(os.path.join(ROOT, "runs", WORKED[0], "gt", f"{WORKED[1]:05d}.json"))
    pred = load_task(os.path.join(ROOT, "runs", WORKED[0], f"pred_{slug}", f"{WORKED[1]:05d}.json"))
    g = pd.read_csv(os.path.join(ROOT, "runs", WORKED[0], f"graded_{slug}.csv")).set_index("img_index").loc[WORKED[1]]
    merged = [r for r in d["regions"] if r["kind"] != "one-to-one"]
    gtype = {r["id"]: r["type"] for r in gt["rooms"]}
    mtxt = " + ".join(gtype[x] for x in merged[0]["gt"]) if merged else ""
    n_missed = sum(v in ("missed", "missed inside") for v in d["gt_edges"].values())
    n_extra = sum(v in ("wrong", "extra inside") for v in d["pred_edges"].values())
    rest = ("Every true connection is found and the answer adds none that are wrong." if not (n_missed or n_extra) else
            f"What it still loses is real: {n_missed} missed true connection{'s' * (n_missed != 1)} and {n_extra} wrong connection{'s' * (n_extra != 1)} in the answer.")
    crow = "".join(f"<tr><td>{esc(t)}</td><td>{k}</td><td>{esc(v)}</td><td class='num'>{o}</td></tr>" for t, k, v, o in _conn_rows(gt, pred, d))
    fg2, fp2, _, m2, d2 = region_figures(*COUNTER, slug, "worked")
    g2 = pd.read_csv(os.path.join(ROOT, "runs", COUNTER[0], f"graded_{slug}.csv")).set_index("img_index").loc[COUNTER[1]]
    fig = lambda f, c: f'<figure><a href="{IMG_REL}/{f}"><img src="{IMG_REL}/{f}" alt="{esc(c)}"></a><figcaption>{esc(c)}</figcaption></figure>'
    return f"""<section id="grading"><h2>3. How answers are graded</h2>
<p>The main grade is the <strong>region grade</strong>. It asks whether the answer describes the same spaces and the same connections as the
ground truth, while accepting one reasonable difference of representation: two spaces with no wall between them may be drawn as one room
(or one room as two pieces). Rooms are put in correspondence by <em>where they are drawn</em>, so no graph matching is needed. The older
<strong>one-to-one grade</strong>, which pairs each true room with at most one answer room, is kept as a secondary table everywhere; it is also the
only source of shape overlap, door vs. open, side direction and neighbour order.</p>
<table><thead><tr><th>What the answer does</th><th>Rooms</th><th>Connections</th></tr></thead><tbody>
<tr><td>Draws a room where the true room is (overlap IoU ≥ 0.5)</td><td>credited</td><td>its connections count</td></tr>
<tr><td>Draws two rooms that are <strong>open</strong> to each other as one room (kitchen + dining)</td><td>both credited</td>
<td>the open connection between them is excused; their connections to other rooms count as the drawn room's</td></tr>
<tr><td>Draws one room as two pieces joined by an open connection (living / dining area)</td><td>credited</td><td>the open link between the pieces is excused</td></tr>
<tr><td>Absorbs a room into its neighbour across a <strong>door or wall</strong> (bedroom inside the living room)</td><td>the absorbed room is not credited</td>
<td>the hidden door counts as missed; the absorbed room's other connections count as the drawn room's</td></tr>
<tr><td>Puts a door between two pieces of one true room</td><td>–</td><td>the door counts as an extra (wrong) connection</td></tr>
<tr><td>Draws the whole flat as one room</td><td>no credit, unless an open-plan part alone matches the drawn room</td><td>every hidden door counts as missed</td></tr>
<tr><td>Leaves a room out, or draws it in the wrong place</td><td>not credited</td><td>its connections are missed</td></tr>
<tr><td>Names a room's type</td><td colspan="2">right if it matches the true room's type; a room drawn over two true rooms carries one type, so at most one of them can be right.
Rooms that are “unknown” in the ground truth are not scored.</td></tr>
</tbody></table>
<details><summary>Exact rules</summary><ul>
<li><strong>Grouping:</strong> a true room and an answer room are linked when the answer room covers ≥ 60% of the true room, the true room covers ≥ 60%
of the answer room, or the one-to-one matching paired them. Each connected group of linked rooms is a region (one-to-one, merge, split, or complex).
A region is kept only if its true rooms and its answer rooms overlap with IoU ≥ 0.5.</li>
<li><strong>Connections:</strong> both graphs are contracted region by region (every room replaced by its region) and compared as sets of region pairs;
door vs. open is ignored here, as in the one-to-one connection F1. A connection inside one region is excused if it is open and counts (missed or extra) if
it is a door.</li>
<li><strong>Rooms:</strong> a region is <em>open-plan</em> if its true rooms are joined to each other only by open connections, and the answer joins its
pieces only by open connections. Rooms in one-to-one and open-plan regions are credited, and so are one-to-one matches. In a merge that is not open-plan
as a whole, an open-plan group of its true rooms is still credited if the drawn room alone overlaps that group with IoU ≥ 0.5.</li>
<li>Code: <code>src/floorgraph/regions.py</code>, tested in <code>tests/test_regions.py</code>; the grader writes both grades into every
<code>graded_*.csv</code>.</li></ul></details>
<h3>Worked example: an open-plan merge that counts</h3>
<p>Test image {WORKED[1]}, a small {g.render_style} plan with {int(g.n_gt_rooms)} rooms. The {esc(mtxt)} form one open space, and the trained model drew
them as a single room. Under one-to-one matching only one of the {len(merged[0]['gt']) if merged else 0} can be paired with it, the others count as
missed, and so does every connection that touches them: room F1 {fmt(g.room_f1)}, connection F1 {fmt(g.edge_f1)}. The region grade treats the open space as
one region: room F1 {fmt(g.region_f1)}, connection F1 {fmt(g.region_edge_f1)}. {rest}</p>
<div class="panels">{fig(fg, "Ground truth (blue: credited; grey line: open connection excused)")}{fig(fp, "Trained model's answer (green/red: type right/wrong)")}</div>
<table class="compact"><thead><tr><th>True connection</th><th>Kind</th><th>Region grade</th><th>One-to-one</th></tr></thead><tbody>{crow}</tbody></table>
<h3>Counter-example: a merge that partly counts</h3>
<p>Test image {COUNTER[1]}. The answer drew the open-plan living room, kitchen and hall as one room, which counts, but it also took in the bedroom
behind a door, which doesn't: the bedroom is not credited (orange) and its door is a missed connection (red). Everything else keeps its credit:
connection F1 {fmt(g2.region_edge_f1)} under the region grade against {fmt(g2.edge_f1)} one-to-one; room F1 {fmt(g2.region_f1)} against {fmt(g2.room_f1)}.</p>
<div class="panels">{fig(fg2, "Ground truth")}{fig(fp2, "Trained model's answer")}</div>
</section>"""


def metric_table(rows, cols, head):
    """rows: [(label, {metric: value})]."""
    h = "<table><thead><tr><th>" + esc(head) + "</th>" + "".join(f"<th>{esc(c)}</th>" for c, _ in rows) + "</tr></thead><tbody>"
    for m, name in cols:
        h += f"<tr><td>{esc(name)}</td>" + "".join(f"<td class='num'>{fmt(v.get(m), m)}</td>" for _, v in rows) + "</tr>"
    return h + "</tbody></table>"


# ---------------------------------------------------------------- sections

def dataset_section():
    it = pd.read_csv(os.path.join(ROOT, "runs", "train", "items.csv"))
    img = it.drop_duplicates("img_index")
    plans = img[(img.augment == "id") & (img.render_style == "original")]
    rooms = it[(it.augment == "id") & (it.render_style == "original")].copy()
    rooms["nsides"] = rooms.sides.map(lambda s: len(json.loads(s)))
    door = opn = 0
    for s in rooms.sides:
        for sd in json.loads(s):
            for l in sd["links"]:
                opn += l.startswith("|")
                door += not l.startswith("|")
    n_sft = sum(1 for _ in open(os.path.join(ROOT, "runs", "train", "sft.jsonl")))
    subsets = plans.sample_id.str.split("/").str[1].value_counts()
    nr = plans.n_rooms
    diff = plans.difficulty.value_counts()
    evals = {}
    for s in ("val", "test"):
        v = pd.read_csv(os.path.join(ROOT, "runs", s, "items.csv"))
        vi = v.drop_duplicates("img_index")
        evals[s] = (len(vi), vi.sample_id.nunique(), len(v), vi.groupby("difficulty").n_rooms.agg(["min", "max"]))

    # permutation strip for one training plan
    sid = plans.sample_id.iloc[0]
    one = img[img.sample_id == sid]
    order = ["id", "r90", "r180", "r270", "mx"]
    names = {"id": "as drawn", "r90": "rotated 90°", "r180": "rotated 180°", "r270": "rotated 270°", "mx": "mirrored"}
    thumbs = []
    for style in ("original", "clean"):
        for a in order:
            row = one[(one.augment == a) & (one.render_style == style)]
            if row.empty:
                continue
            fn = f"train_{int(row.img_index.iloc[0]):06d}.jpg"
            im = Image.open(row.image_path.iloc[0]).convert("RGB")
            im.thumbnail((260, 260))
            im.save(os.path.join(IMG_DIR, fn), quality=80)
            thumbs.append(f'<figure><img src="{IMG_REL}/{fn}" alt="{style}, {names[a]}"><figcaption>{style}, {names[a]}</figcaption></figure>')

    hist = Counter(min(int(n), 40) for n in nr)
    bins = [(f"{k}" if k < 40 else "40+", hist.get(k, 0)) for k in range(1, 41)]
    types = rooms.room_type.value_counts()
    type_items = [(("unknown (trained as “room”, conf. 0.3)" if t == "unknown" else t), int(v)) for t, v in types.items()]
    multi = (plans.n_floors > 1).mean()
    rect = (rooms.nsides == 4).mean()

    tiles = [(f"{len(plans):,}", "CubiCasa5K training plans"),
             (f"{n_sft:,}", "training examples (plan × style × orientation)"),
             (f"{int(nr.median())}", "rooms in the median plan (max " + f"{int(nr.max())})"),
             ("1,207", "answer tokens in the median example")]
    h = ['<section id="data"><h2>1. The training data</h2>',
         '<p><strong>Source.</strong> CubiCasa5K (Kalervo et al., 2019; CC BY-NC 4.0, research use only): 5,000 '
         'Finnish real-estate floor plans, each a raster image plus an SVG annotation of every room, wall, door and window. '
         'Our parser turns each SVG into a floor graph: room polygons, their sides with compass directions, and the '
         'door or open connections between rooms. The model learns to write that graph as JSON from the image alone.</p>',
         '<div class="tiles">' + "".join(f'<div class="tile"><div class="big">{a}</div><div class="cap">{esc(b)}</div></div>' for a, b in tiles) + "</div>",
         '<h3>Size and permutations</h3>',
         f'<p>All {len(plans):,} usable training plans (CubiCasa\'s train split minus 42 excluded for broken or misaligned annotations; '
         f'55 exclusions across all splits) were used. Subsets: {subsets.get("high_quality_architectural", 0):,} “high quality architectural”, '
         f'{subsets.get("high_quality", 0):,} “high quality”, {subsets.get("colorful", 0):,} “colorful”. '
         'Each plan appears <strong>10 times</strong>: 2 render styles × 5 orientations (as drawn, rotated 90°/180°/270°, mirrored). '
         'The rotations and mirror are applied to the SVG and the graph is re-derived, so compass directions and clockwise '
         f'order stay correct. That gives {len(img):,} images; {len(img) - n_sft} (13 very large plans × 10) were dropped because '
         f'their answers exceed the 6,144-token training limit, leaving <strong>{n_sft:,} examples</strong> '
         '(114M tokens; one epoch).</p>',
         '<div class="thumbs">' + "".join(thumbs) + "</div>",
         '<p class="note">One training plan in all 10 versions. All images are 1,024 px on the long side.</p>',
         '<h3>The two floor-plan styles</h3>',
         '<ul><li><strong>Original:</strong> the plan as published, downsized. It has room labels (Finnish abbreviations), '
         'fixtures (toilets, sinks, stoves, saunas), furniture, hatching and colour, and it varies widely between sources.</li>'
         '<li><strong>Clean:</strong> re-drawn from the annotation: walls, doors, windows and openings in black and white, '
         'with no text, fixtures or furniture. Room boundaries are unambiguous, but room purpose has to be inferred from '
         'size, shape and position alone.</li></ul>',
         '<h3>How complex the plans are</h3>',
         f'<p><strong>Rooms per plan:</strong> median {int(nr.median())}, 90th percentile {int(nr.quantile(.9))}, max {int(nr.max())}. '
         f'Plans are binned by room count: small (1–8 rooms: {diff.get("small", 0):,} plans), medium (9–13: {diff.get("medium", 0):,}), '
         f'large (14+: {diff.get("large", 0):,}).</p>',
         column_chart(bins, xlabel="rooms per plan (training plans; 40+ grouped)"),
         '<table><thead><tr><th>Measure</th><th>Value (training plans)</th></tr></thead><tbody>'
         f'<tr><td>Connections per plan</td><td>median {int(plans.n_edges.median())}, 90th percentile {int(plans.n_edges.quantile(.9))}, max {int(plans.n_edges.max())}</td></tr>'
         f'<tr><td>Door vs. open connections</td><td>{100 * door / (door + opn):.0f}% doors, {100 * opn / (door + opn):.0f}% open (no wall, no door)</td></tr>'
         f'<tr><td>Floors per plan</td><td>{100 * (1 - multi):.0f}% one floor; up to {int(plans.n_floors.max())} floors drawn side by side</td></tr>'
         f'<tr><td>Sides per room polygon</td><td>{100 * rect:.0f}% rectangles; median {int(rooms.nsides.median())}, 99th percentile {int(rooms.nsides.quantile(.99))}, max {int(rooms.nsides.max())}</td></tr>'
         f'<tr><td>Rooms (all plans, one version each)</td><td>{len(rooms):,}</td></tr>'
         '<tr><td>Answer length</td><td>median 1,207 tokens, 95th percentile 2,835, max 4,676 (about 116 tokens per room)</td></tr>'
         '</tbody></table>',
         '<h3>Room types</h3><p>Ground-truth room types across the training plans (one version of each plan). '
         'CubiCasa\'s “Undefined” rooms are trained as the generic type <em>room</em> with confidence 0.3 and are '
         'skipped when scoring types.</p>',
         bar_chart(type_items, label_w=230),
         '<h3>Validation and test sets</h3><table><thead><tr><th>Set</th><th>Images</th><th>Plans</th><th>Rooms</th>'
         '<th>Design</th></tr></thead><tbody>']
    for s, (ni, npl, nro, rng) in evals.items():
        rr = ", ".join(f"{d} {int(rng.loc[d, 'min'])}–{int(rng.loc[d, 'max'])}" for d in ("small", "medium", "large"))
        h.append(f"<tr><td>{s}</td><td class='num'>{ni}</td><td class='num'>{npl}</td><td class='num'>{nro:,}</td>"
                 f"<td>each plan in both styles; {ni // 6} images per difficulty × style; rooms per plan: {rr}</td></tr>")
    h.append("</tbody></table><p class='note'>Validation and test plans come from CubiCasa's own val and test splits, "
             "so no test plan was seen in training.</p></section>")
    return "\n".join(h)


def training_section():
    st = json.load(open(os.path.join(ROOT, "runs", "gpu_4b", "status.json")))
    logs = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "gpu_4b", "log.jsonl"))]
    tr = {r["step"]: r["loss"] for r in logs if "loss" in r}
    va = {r["step"]: r["val_loss"] for r in logs if "val_loss" in r}
    steps = sorted(tr)
    sm = []  # running mean over 20 log points for readability
    for i, s in enumerate(steps):
        w = [tr[t] for t in steps[max(0, i - 19):i + 1]]
        sm.append((s, sum(w) / len(w)))
    chart = line_chart([("training loss", "var(--series-1)", sm, False),
                        ("validation loss", "var(--series-2)", sorted(va.items()), True)])
    vt = "".join(f"<tr><td class='num'>{s}</td><td class='num'>{v:.4f}</td></tr>" for s, v in sorted(va.items()))
    return f"""<section id="training"><h2>2. Training</h2>
<ul>
<li><strong>Model:</strong> Qwen3.5-4B (Apache-2.0), fine-tuned with QLoRA: base weights in 4-bit, LoRA rank 64 on every
language-model projection (122M trainable parameters), vision encoder frozen.</li>
<li><strong>Run:</strong> 1 epoch, {st['total_steps']:,} steps of 16 examples, learning rate 5e-5 (cosine), on one RTX 3080 (10 GB).
Peak memory {st['peak_gpu_gb']} GB; about {st['tok_per_s']:,} tokens/s; about 30 h of compute.
No examples were skipped.</li>
<li><strong>Interruption:</strong> the first session stopped at step 455 (the machine could not be kept awake overnight).
It resumed from the step-450 checkpoint with identical data order, so the result is the same as an unbroken run.</li>
<li><strong>Checkpoint used:</strong> the one with the lowest validation loss, which was the final step ({st['best_val_loss']}).
Validation loss was still falling slightly at the end, so a second epoch may help a little.</li>
</ul>
{chart}
<details><summary>Validation loss table</summary><table><thead><tr><th>Step</th><th>Validation loss</th></tr></thead><tbody>{vt}</tbody></table></details>
<p class="note">Training loss is smoothed (mean of the last 20 log points, one per 5 steps). Validation loss is on the 60 validation examples.</p>
</section>"""


def summary_rows(split, slug):
    p = os.path.join(ROOT, "runs", split, f"summary_{slug}.csv")
    if not os.path.exists(p):
        return None
    return pd.read_csv(p)


def results_section(slug, base=None):
    sv, stt = summary_rows("val", slug), summary_rows("test", slug)
    allv = sv[(sv.difficulty == "all")].iloc[0].to_dict()
    allt = stt[(stt.difficulty == "all")].iloc[0].to_dict()
    cols = [("Trained", allt)]
    bt = summary_rows("test", f"{base}_lenient") if base else None
    bst = summary_rows("test", base) if base else None
    if bt is not None:
        cols = [("Untrained (format repaired)", bt[bt.difficulty == "all"].iloc[0].to_dict())] + cols
    tbl = ('<h3>Held-out scores (test set, 150 images)</h3>'
           '<p>Neither model was trained on these images or tuned with them, so these are the numbers to quote. Region grade (section 3).</p>'
           + metric_table(cols, METRICS_PRIMARY, "Metric (test, held out)") +
           ('<p class="note">“Format repaired” means two mechanical fixes to the untrained answers before grading (section 7). The untrained '
            'model\'s type score comes only from the few rooms it got credit for, so it is not comparable to the trained model\'s.</p>'
            if bt is not None else '') +
           '<h3>Secondary: one-to-one grade (test)</h3>'
           '<p>Each true room paired with at most one answer room (Hungarian matching, IoU ≥ 0.5). Stricter about merged rooms; also the only '
           'source of shape overlap, door vs. open, direction and neighbour order.</p>'
           + metric_table(cols, METRICS, "Metric (test, held out, one-to-one)") +
           ('<details><summary>Both tables with the untrained model graded strictly (answers exactly as written)</summary>'
            + metric_table([("Untrained (strict)", bst[bst.difficulty == "all"].iloc[0].to_dict()), ("Trained", allt)], METRICS_PRIMARY,
                           "Region grade (test)")
            + metric_table([("Untrained (strict)", bst[bst.difficulty == "all"].iloc[0].to_dict()), ("Trained", allt)], METRICS,
                           "One-to-one (test)") + '</details>' if bst is not None else '') +
           '<details><summary>Trained model on the validation images too (not held out)</summary>'
           + metric_table([("Validation (60, not held out*)", allv), ("Test (150, held out)", allt)], METRICS_PRIMARY,
                          "Region grade (trained model)")
           + metric_table([("Validation (60, not held out*)", allv), ("Test (150, held out)", allt)], METRICS,
                          "One-to-one (trained model)") + HELD_NOTE + '</details>')
    charts = []
    for m, name in (("region_f1", "Rooms found (F1)"), ("region_type_acc", "Room type correct"), ("region_edge_f1", "Connections (F1)")):
        vals = {(r.difficulty, r.render_style): getattr(r, m) for r in stt.itertuples() if r.difficulty != "all"}
        charts.append(f'<div class="smallmult"><div class="sm-title">{esc(name)}</div>' +
                      grouped_bars(["small", "medium", "large"],
                                   [("original", "var(--series-1)"), ("clean", "var(--series-2)")], vals,
                                   fmtv=(lambda v: f"{100 * v:.0f}%") if m == "region_type_acc" else (lambda v: f"{v:.1f}"))
                      + "</div>")

    def strata_metric_table(metrics):
        detail = stt[stt.difficulty != "all"]
        t = "<table><thead><tr><th>Difficulty</th><th>Style</th><th>n</th>" + "".join(f"<th>{esc(n)}</th>" for _, n in metrics) + "</tr></thead><tbody>"
        for r in detail.to_dict("records"):
            t += f"<tr><td>{r['difficulty']}</td><td>{r['render_style']}</td><td class='num'>{r['n']}</td>" + \
                 "".join(f"<td class='num'>{fmt(r[m], m)}</td>" for m, _ in metrics) + "</tr>"
        return t + "</tbody></table>"
    dt = "<h4>Region grade</h4>" + strata_metric_table(METRICS_PRIMARY) + "<h4>One-to-one</h4>" + strata_metric_table(METRICS)
    order = {"small": 0, "medium": 1, "large": 2}
    strata = sorted([(f"{r.difficulty}, {r.render_style}", r.edge_f1_set, r.region_edge_f1) for r in stt.itertuples() if r.difficulty != "all"],
                    key=lambda r: (order[r[0].split(",")[0]], r[0]))
    strata.append(("all test images", allt["edge_f1_set"], allt["region_edge_f1"]))
    gap = dumbbell(strata, "one-to-one", "region grade")
    big = max(strata[:-1], key=lambda r: r[2] - r[1])
    small_ = min(strata[:-1], key=lambda r: r[2] - r[1])

    # types by style (test)
    r = pd.read_csv(os.path.join(ROOT, "runs", "test", f"rooms_{slug}.csv"))
    it = pd.read_csv(os.path.join(ROOT, "runs", "test", "items.csv")).drop_duplicates("img_index")
    r = r.merge(it[["img_index", "render_style"]], on="img_index")
    k = r[r.gt_type != "unknown"].copy()
    k["ok"] = k.gt_type == k.pred_type
    by = k.groupby(["gt_type", "render_style"]).ok.agg(["mean", "size"]).unstack(1)
    rows = ""
    for t in by.sort_values(("size", "original"), ascending=False).index:
        o, c = by.loc[t, ("mean", "original")], by.loc[t, ("mean", "clean")]
        no, nc = by.loc[t, ("size", "original")], by.loc[t, ("size", "clean")]
        rows += f"<tr><td>{t}</td><td class='num'>{fmt(o, 'type_acc')} <span class='n'>({int(no) if no == no else 0})</span></td>" \
                f"<td class='num'>{fmt(c, 'type_acc')} <span class='n'>({int(nc) if nc == nc else 0})</span></td></tr>"
    conf = k.groupby(["render_style", "ok"]).type_confidence.mean().unstack()
    c = k[k.render_style == "clean"]
    top = c[~c.ok].groupby(["gt_type", "pred_type"]).size().sort_values(ascending=False).head(6)
    confusions = ", ".join(f"{g} → {p} ({n})" for (g, p), n in top.items())
    return f"""<section id="results"><h2>4. Results (trained model)</h2>
<p>Region grade unless marked otherwise; answers that never finished count as empty. Test scores are close to validation, so the model holds up on
plans that played no part in training.</p>
{tbl}
<h3>By plan size and style (test set)</h3>
<div class="legend"><span><i style="background:var(--series-1)"></i>original</span><span><i style="background:var(--series-2)"></i>clean</span></div>
<div class="smallmults">{''.join(charts)}</div>
<details><summary>Full tables by difficulty and style (test)</summary>{dt}</details>
<h3>How much the region grade changes connection scores</h3>
<p>Connection F1 under one-to-one matching (counted as room pairs, like the region grade) and under the region grade. The gap is the credit
for open-plan merges and splits alone: largest for {big[0]} plans (+{big[2] - big[1]:.2f}), smallest for {small_[0]} (+{small_[2] - small_[1]:.2f}).</p>
<div class="legend"><span><i style="background:var(--text-secondary)"></i>one-to-one</span><span><i style="background:var(--series-1)"></i>region grade</span></div>
{gap}
<h3>Room types depend on the drawing style</h3>
<p class="note">This part uses the rooms matched one-to-one, so each type is compared with exactly one true room.</p>
<p>On original plans the model types {fmt(k[k.render_style == 'original'].ok.mean(), 'type_acc')} of rooms correctly; on clean renders
{fmt(c.ok.mean(), 'type_acc')}. Clean renders have no labels or fixtures, so many rooms are genuinely ambiguous. The bigger
problem is confidence: when wrong, the model still reports about {conf.loc['clean', False]:.2f} (clean) and
{conf.loc['original', False]:.2f} (original), against {conf.loc['clean', True]:.2f}/{conf.loc['original', True]:.2f} when right.
It does not say when it is guessing. Most common clean-style mistakes: {esc(confusions)}.</p>
<table><thead><tr><th>Ground-truth type</th><th>Original: correct (n)</th><th>Clean: correct (n)</th></tr></thead><tbody>{rows}</tbody></table>
</section>"""


OUTCOME_TEXT = {
    "matched": "found (IoU ≥ 0.5)",
    "merged": "merged with a neighbour",
    "split": "split into several",
    "too large": "drawn too large",
    "too small": "drawn too small",
    "misplaced": "misplaced (partial overlap)",
    "missing": "missing",
    "no answer": "no answer (cut off)",
}


def shape_section(slug, base):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import shape_stats
    df = shape_stats.cached("test", slug)
    lslug = f"{base}_lenient" if base else None
    dfb = shape_stats.cached("test", lslug) if lslug and os.path.exists(
        os.path.join(ROOT, "runs", "test", f"graded_{lslug}.csv")) else None
    m = df[df.outcome == "matched"]
    n = len(df)
    sizes = []
    for f in sorted(os.listdir(os.path.join(ROOT, "runs", "test", "images"))):
        if f.endswith(".png"):
            with Image.open(os.path.join(ROOT, "runs", "test", "images", f)) as im:
                sizes.append(max(im.size))
    long_px = float(np.median(sizes))
    werr = m.wall_err_pct.median()
    tiles = [(f"{m.iou.median():.2f}", "median overlap (IoU) of a found room with its true outline"),
             (f"{werr:.2f}%", f"median distance from drawn to true walls, as a share of the image's long side (about {werr * long_px / 100:.0f} px on a {long_px:.0f} px image)"),
             (f"{100 * (m.wall_err_pct <= 1).mean():.0f}%", "of found rooms have walls within 1% of the image size of the truth"),
             (f"{100 * (df.outcome == 'merged').mean():.0f}%", "of true rooms were drawn as part of a bigger room together with a neighbour")]
    tiles_h = '<div class="tiles">' + "".join(f'<div class="tile"><div class="big">{b}</div><div class="cap">{esc(c)}</div></div>'
                                              for b, c in tiles) + "</div>"
    series = [("untrained (format repaired)", "var(--series-3)"), ("trained", "var(--series-1)")] if dfb is not None else \
        [("trained", "var(--series-1)")]
    frames = {"trained": df, "untrained (format repaired)": dfb}

    # A. best overlap of every true room
    edges = np.linspace(0, 1, 11)
    labs = [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(10)]
    vals, tab = {}, []
    for sname, _ in series:
        d = frames[sname]
        cnt = np.histogram(d.best_iou.clip(0, 0.9999), bins=edges)[0]
        for lab, c in zip(labs, cnt):
            vals[(lab, sname)] = c / len(d)
    tab_rows = "".join(f"<tr><td>{lab}</td>" + "".join(f"<td class='num'>{100 * vals[(lab, s_)]:.1f}%</td>" for s_, _ in series) + "</tr>"
                       for lab in labs)
    chart_a = multi_columns(labs, series, vals, marker=(5, "match threshold (0.5)"),
                            ylabel="best overlap (IoU) of each true room with any answer room · share of true rooms")
    near = ((df.best_iou >= 0.3) & (df.best_iou < 0.5)).mean()

    # B. what happened to each true room
    order = [o for o in shape_stats.OUTCOMES]
    vals_b = {(OUTCOME_TEXT[o], sname): (frames[sname].outcome == o).mean() for o in order for sname, _ in series}
    chart_b = hbars_multi([OUTCOME_TEXT[o] for o in order], series, vals_b, label_w=190)
    tab_b = "".join(f"<tr><td>{OUTCOME_TEXT[o]}</td>" + "".join(
        f"<td class='num'>{int((frames[s_].outcome == o).sum())} ({100 * (frames[s_].outcome == o).mean():.1f}%)</td>" for s_, _ in series)
        + "</tr>" for o in order)
    by_style = pd.crosstab(df.outcome, df.render_style, normalize="columns").reindex(order).fillna(0)
    tab_bs = "".join(f"<tr><td>{OUTCOME_TEXT[o]}</td><td class='num'>{100 * by_style.loc[o, 'original']:.1f}%</td>"
                     f"<td class='num'>{100 * by_style.loc[o, 'clean']:.1f}%</td></tr>" for o in order)

    # C. merged rooms: which pairs, and how the ground truth connects them
    mp = shape_stats.merged_pairs("test", slug)
    kinds = mp.connection.value_counts()
    n_groups = mp.groupby(["img_index", "pred_id"]).ngroups
    kind_txt = {"open": "open connection (no wall)", "door": "door", "not connected": "not connected"}
    chart_c = bar_chart([(kind_txt[k], int(kinds.get(k, 0))) for k in ("open", "door", "not connected")], unit=" pairs", label_w=190)
    top_pairs = mp.groupby(["types", "connection"]).size().sort_values(ascending=False).head(10)
    tab_c = "".join(f"<tr><td>{esc(t)}</td><td>{esc(c)}</td><td class='num'>{v}</td></tr>" for (t, c), v in top_pairs.items())
    gs = mp.drop_duplicates(["img_index", "pred_id"]).group_size.value_counts().sort_index()

    # D. by room size
    q = pd.qcut(df.area_share, 5, labels=["smallest", "small", "middle", "large", "largest"])
    d2 = df.assign(q=q)
    found = {(lab, sty): (g.outcome == "matched").mean() for (lab, sty), g in d2.groupby(["q", "render_style"], observed=True)}
    chart_d1 = grouped_bars(["smallest", "small", "middle", "large", "largest"],
                            [("original", "var(--series-1)"), ("clean", "var(--series-2)")], found)
    merged_q = {(lab, sty): (g.outcome == "merged").mean() for (lab, sty), g in d2.groupby(["q", "render_style"], observed=True)}
    chart_d2 = grouped_bars(["smallest", "small", "middle", "large", "largest"],
                            [("original", "var(--series-1)"), ("clean", "var(--series-2)")], merged_q, max_v=0.2,
                            fmtv=lambda v: f"{100 * v:.0f}%", ticks=(0, 0.1, 0.2))
    qt = d2.groupby("q", observed=True).agg(share=("area_share", "median"), n=("gt_id", "size"),
                                            found=("outcome", lambda s_: (s_ == "matched").mean()),
                                            merged=("outcome", lambda s_: (s_ == "merged").mean()),
                                            iou=("iou", "median"), werr=("wall_err_pct", "median"))
    tab_d = "".join(f"<tr><td>{lab}</td><td class='num'>{100 * r.share:.1f}%</td><td class='num'>{r.n}</td><td class='num'>{100 * r.found:.0f}%</td>"
                    f"<td class='num'>{100 * r.merged:.0f}%</td><td class='num'>{r.iou:.2f}</td><td class='num'>{r.werr:.2f}%</td></tr>"
                    for lab, r in qt.iterrows())

    # E. by room type
    dt = df[df.outcome != "no answer"]
    tt = dt.groupby("gt_type").agg(n=("gt_id", "size"), found=("outcome", lambda s_: (s_ == "matched").mean()),
                                   merged=("outcome", lambda s_: (s_ == "merged").mean()),
                                   missing=("outcome", lambda s_: (s_ == "missing").mean()),
                                   iou=("iou", "median"), werr=("wall_err_pct", "median")).sort_values("n", ascending=False)
    tab_e = "".join(f"<tr><td>{t}</td><td class='num'>{r.n}</td><td class='num'>{100 * r.found:.0f}%</td><td class='num'>{100 * r.merged:.0f}%</td>"
                    f"<td class='num'>{100 * r.missing:.0f}%</td><td class='num'>{fmt(r.iou)}</td>"
                    f"<td class='num'>{'–' if r.werr != r.werr else f'{r.werr:.2f}%'}</td></tr>" for t, r in tt.iterrows())
    big_t = tt[tt.n >= 15]
    chart_e = bar_chart([(t, float(r.merged)) for t, r in big_t.sort_values("merged", ascending=False).iterrows()],
                        max_v=None, label_w=90, fmt_v=lambda v: f"{100 * v:.0f}%")

    # F. wall offset of found rooms
    wb = [round(0.1 * i, 1) for i in range(11)] + [1000]
    wl = [f"{wb[i]:.1f}–{wb[i + 1]:.1f}" for i in range(10)] + ["≥ 1"]
    wc = np.histogram(m.wall_err_pct, bins=wb)[0]
    rooms_off = pd.read_csv(os.path.join(ROOT, "runs", "test", f"rooms_{slug}.csv"))[["img_index", "gt_id", "pred_id"]]
    mm = m.merge(rooms_off, on=["img_index", "gt_id"])
    corners = []
    for idx, g in mm.groupby("img_index"):
        gtr = {r_["id"]: len(r_["polygon"]) for r_ in load_task(os.path.join(ROOT, "runs", "test", "gt", f"{idx:05d}.json"))["rooms"]}
        prr = {r_["id"]: len(r_["polygon"]) for r_ in load_task(os.path.join(ROOT, "runs", "test", f"pred_{slug}", f"{idx:05d}.json"))["rooms"]}
        for x in g.itertuples():
            corners.append((x.wall_err_pct, gtr[x.gt_id], prr[x.pred_id]))
    cdf = pd.DataFrame(corners, columns=["err", "gv", "pv"])
    tail, close = cdf[cdf.err > 1], cdf[cdf.err <= 1]
    tail_complex, close_complex = (tail.gv > 4).mean(), (close.gv > 4).mean()
    tail_diff, close_diff = (tail.pv != tail.gv).mean(), (close.pv != close.gv).mean()
    chart_f = column_chart(list(zip(wl, [int(c) for c in wc])), xlabel="found rooms by mean distance between drawn and true walls (% of the image's long side; last column: 1% or more)",
                           tip=lambda lab, v: f"{lab}%: {v:,} rooms", every=1)

    unt = ""
    if dfb is not None:
        mb = dfb[dfb.outcome == "matched"]
        unt = (f" The untrained model, even format-repaired, puts only {100 * (dfb.best_iou >= 0.5).mean():.0f}% of true rooms above the threshold; "
               f"{100 * (dfb.best_iou < 0.1).mean():.0f}% have essentially nothing drawn on them (IoU below 0.1). Its {len(mb)} found rooms sit "
               f"{mb.wall_err_pct.median():.1f}% of the image away from the true walls, about {mb.wall_err_pct.median() / werr:.0f}× the trained model's distance.")
    return f"""<section id="shapes"><h2>5. Where rooms are drawn</h2>
<p>Room shape overlap in more detail, on the {n:,} true rooms of the held-out test set. This section looks at rooms one by one, so it uses the
one-to-one matching: a room counts as found when it is paired with an answer room at IoU ≥ 0.5. It also looks at the rooms that weren't found,
and at how close the found ones are. Its “merged with a neighbour” category is what the region grade (section 3) partly forgives.</p>
{tiles_h}
<h3>Best overlap of every true room</h3>
<p>For each true room, the highest IoU any answer room reaches with it, whether or not the two were matched. The trained model's rooms are mostly
near-exact (IoU above 0.9); only {100 * near:.0f}% of true rooms sit just under the threshold (0.3–0.5), so a looser threshold would add few matches.{unt}</p>
<div class="legend">{''.join(f'<span><i style="background:{c}"></i>{esc(s_)}</span>' for s_, c in series)}</div>
{chart_a}
<details><summary>Table view</summary><table><thead><tr><th>Best IoU</th>{''.join(f'<th>{esc(s_)}</th>' for s_, _ in series)}</tr></thead><tbody>{tab_rows}</tbody></table></details>
<h3>What happened to each true room</h3>
<p>Every true room the matching didn't pair is put in one category, checked in this order: <strong>merged</strong> (an answer room covers ≥ 60% of it and
≥ 60% of another true room), <strong>split</strong> (two or more answer rooms each cover ≥ 20% of it), <strong>too large</strong> (one answer room covers
≥ 60% of it but is at least 1.5× its size), <strong>too small</strong> (an answer room lies ≥ 60% inside it), <strong>misplaced</strong> (best IoU
0.2–0.5), <strong>missing</strong> (nothing meaningful drawn there), or <strong>no answer</strong> (the image's answer was cut off).
For the trained model, merging is the largest single failure: {int((df.outcome == 'merged').sum())} rooms, against
{int((df.outcome == 'no answer').sum())} lost to the 3 cut-off answers and {int((df.outcome == 'missing').sum())} missing.</p>
<div class="legend">{''.join(f'<span><i style="background:{c}"></i>{esc(s_)}</span>' for s_, c in series)}</div>
{chart_b}
<details><summary>Table view (counts), and the trained model by drawing style</summary>
<table><thead><tr><th>Outcome</th>{''.join(f'<th>{esc(s_)}</th>' for s_, _ in series)}</tr></thead><tbody>{tab_b}</tbody></table>
<table><thead><tr><th>Outcome (trained)</th><th>original</th><th>clean</th></tr></thead><tbody>{tab_bs}</tbody></table></details>
<h3>Merged rooms are mostly open-plan spaces</h3>
<p>{n_groups} trained-model answer rooms each cover two or more true rooms ({', '.join(f'{v} cover {k}' for k, v in gs.items())}), giving
{len(mp)} merged pairs. Asked how the ground truth connects each pair, {int(kinds.get('open', 0))} ({100 * kinds.get('open', 0) / max(len(mp), 1):.0f}%) are joined by an
<strong>open</strong> connection: there is no wall between them, only a line the annotators drew, as in kitchen + dining or kitchen + living.
Drawing those as one room is a plausible alternative reading of the plan rather than a plain error. Pairs joined by a door, or not connected at all,
are real mistakes; most of them involve a space the annotators left untyped (“unknown”) or a generic “room”.</p>
{chart_c}
<details><summary>Most common merged pairs</summary><table><thead><tr><th>True room types</th><th>Ground-truth connection</th><th>Pairs</th></tr></thead>
<tbody>{tab_c}</tbody></table></details>
<h3>Small rooms are found less often</h3>
<p>True rooms in fifths by size (share of the plan's room area). The smallest fifth (closets, WCs, small balconies) is found far less often
({100 * qt.found.iloc[0]:.0f}%, against {100 * qt.found.iloc[-1]:.0f}% for the largest), and larger rooms also fit more closely
(median IoU {qt.iou.iloc[0]:.2f} → {qt.iou.iloc[-1]:.2f}). Merging depends on the drawing style: in original drawings it is the small rooms that get
merged most often; in clean renders, the middle-sized ones.</p>
<div class="legend"><span><i style="background:var(--series-1)"></i>original</span><span><i style="background:var(--series-2)"></i>clean</span></div>
<div class="smallmults"><div class="smallmult"><div class="sm-title">Found (IoU ≥ 0.5), by room size</div>{chart_d1}</div>
<div class="smallmult"><div class="sm-title">Merged with a neighbour, by room size</div>{chart_d2}</div></div>
<details><summary>Table view</summary><table><thead><tr><th>Size fifth</th><th>Median share of plan</th><th>Rooms</th><th>Found</th><th>Merged</th>
<th>Median IoU (found)</th><th>Median wall distance (found)</th></tr></thead><tbody>{tab_d}</tbody></table></details>
<h3>Which room types get merged</h3>
<p>Share of each true room type (15 or more in the test set) that was merged into a neighbour, excluding cut-off answers.</p>
{chart_e}
<details><summary>All room types</summary><table><thead><tr><th>True type</th><th>Rooms</th><th>Found</th><th>Merged</th><th>Missing</th>
<th>Median IoU (found)</th><th>Median wall distance (found)</th></tr></thead><tbody>{tab_e}</tbody></table></details>
<h3>How close the walls are</h3>
<p>For each found room, the mean distance between its drawn outline and the true one, as a share of the image's long side. Half are within
{werr:.2f}%, a couple of pixels. The tail above 1% is mostly rooms with complex outlines: {100 * tail_complex:.0f}% of them have more than
four corners in the ground truth (against {100 * close_complex:.0f}% of closer rooms), and the answer has a different number of corners for
{100 * tail_diff:.0f}% of them (against {100 * close_diff:.0f}%), so the error is more often a simplified shape than a shifted one.</p>
{chart_f}
</section>"""


def load_compare(slug, base, split="val"):
    p = os.path.join(ROOT, "reports", f"compare_{slug}_vs_{base}_{split}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def pfmt(p):
    if p is None:
        return "–"
    return "&lt; 0.001" if p < 0.001 else f"{p:.3f}"


def compare_table(rows, metric_fmt):
    h = ("<table><thead><tr><th>Metric</th><th>Untrained</th><th>Trained</th><th>Difference [95% CI]</th>"
         "<th>Images better / same / worse</th><th>Test</th><th>p (Holm)</th><th>Effect (rank-biserial)</th></tr></thead><tbody>")
    for r in rows:
        if r["n"] == 0:
            h += (f"<tr><td>{esc(r['name'])}</td><td colspan='7' class='n'>not comparable: the untrained model has no "
                  f"matched connections to score</td></tr>")
            continue
        m = r["metric"]
        ci = r.get("ci")
        sub = f" <span class='n'>(n={r['n']})</span>" if r["n"] < 60 else ""
        d = r["diff"]
        rb = "–" if r.get("rank_biserial") is None else f"{r['rank_biserial']:.2f}"
        dtxt = (f"{100 * d:+.0f} pts" if m in PCT_METRICS else f"{d:+.2f}") + (
            f" [{100 * ci[0]:+.0f}, {100 * ci[1]:+.0f}]" if ci and m in PCT_METRICS else f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")
        h += (f"<tr><td>{esc(r['name'])}{sub}</td><td class='num'>{metric_fmt(r['mean_b_paired'], m)}</td>"
              f"<td class='num'>{metric_fmt(r['mean_a_paired'], m)}</td><td class='num'>{dtxt}</td>"
              f"<td class='num'>{r['wins']} / {r['ties']} / {r['losses']}</td><td>{esc(r.get('test', '–'))}</td>"
              f"<td class='num'>{pfmt(r.get('p_holm'))}</td><td class='num'>{rb}</td></tr>")
    return h + "</tbody></table>"


HELD_NOTE = """<p class="note"><span class="nh">not held out</span> The 60 validation images were never trained on, but their loss was
used to choose which checkpoint to keep (the final step won, so in practice the choice changed nothing). Strictly they are not
held out for the trained model; the 150 test images are, and were used for nothing else.</p>"""


PCT_METRICS = {"parse_ok", "type_acc", "region_type_acc", "edge_kind_acc", "dir_acc", "order_acc"}


def median_best_iou(split, slug):
    """Median over true rooms of the best IoU any predicted room reaches with it (0 if no rooms)."""
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    def polys(path):
        out = []
        for r in load_task(path).get("rooms", []):
            try:
                g = make_valid(Polygon(r["polygon"]))
                if g.area > 0:
                    out.append(g)
            except Exception:
                pass
        return out
    best = []
    gdir = os.path.join(ROOT, "runs", split, "gt")
    for f in sorted(os.listdir(gdir)):
        if f.endswith(".json"):
            pr = polys(os.path.join(ROOT, "runs", split, f"pred_{slug}", f))
            for g in polys(os.path.join(gdir, f)):
                best.append(max([g.intersection(q).area / g.union(q).area for q in pr], default=0.0))
    return float(np.median(best)) if best else None


SPLIT_NAME = {"test": "test", "val": "validation"}


def strata_table(strata, rk="region_f1", ek="region_edge_f1"):
    rows = "".join(
        f"<tr><td>{s['difficulty']}</td><td>{s['style']}</td><td class='num'>{s['n']}</td>"
        f"<td class='num'>{fmt(s['parse_ok_b'], 'parse_ok')} → {fmt(s['parse_ok_a'], 'parse_ok')}</td>"
        f"<td class='num'>{fmt(s[rk + '_b'])} → {fmt(s[rk + '_a'])}</td>"
        f"<td class='num'>{fmt(s[ek + '_b'])} → {fmt(s[ek + '_a'])}</td></tr>"
        for s in sorted(strata, key=lambda s: (["small", "medium", "large"].index(s["difficulty"]), s["style"])))
    return ("<table><thead><tr><th>Difficulty</th><th>Style</th><th>n</th><th>Valid JSON</th><th>Rooms F1</th>"
            f"<th>Connections F1</th></tr></thead><tbody>{rows}</tbody></table>")


def compare_block(cmp_, base):
    """Region grade first (format repaired, then strict), each with its one-to-one counterpart as a secondary table."""
    split = cmp_["split"]
    nm = SPLIT_NAME[split]
    S, L = cmp_["strict"], cmp_["lenient"]
    sname = {r["metric"]: r for r in S["rows"]}
    lname = {r["metric"]: r for r in L["rows"]}
    vals = {}
    keys = [("parse_ok", "Valid JSON"), ("region_f1", "Rooms F1"), ("region_type_acc", "Types*"), ("region_edge_f1", "Conn. F1")]
    for m, lab in keys:
        vals[(lab, "untrained")] = lname[m]["mean_b"]
        vals[(lab, "trained")] = lname[m]["mean_a"]
    chart = grouped_bars([lab for _, lab in keys], [("untrained", "var(--series-3)"), ("trained", "var(--series-1)")],
                         vals, fmtv=lambda v: f"{v:.1f}")
    fb = cmp_["format_b"]
    nb = sum(fb.values())
    fmt_rows = "".join(f"<tr><td>{esc(k)}</td><td class='num'>{v}</td></tr>" for k, v in
                       sorted(fb.items(), key=lambda kv: -kv[1]))
    psb = S["pooled"]["b"]
    n_cut_a = cmp_["format_a"].get("cut off", 0)
    n_ok = fb.get("ok", 0)
    return f"""<div class="legend"><span><i style="background:var(--series-3)"></i>untrained (format repaired)</span><span><i style="background:var(--series-1)"></i>trained</span></div>
<div class="wide">{chart}</div>
<p class="note">Region grade, means over all {L['n_images']} {nm} images, untrained answers format-repaired; *room types are scored only on images where a
room was credited ({lname['region_type_acc']['n_b']} for the untrained model).</p>
<h3>Paired comparison, {nm} set (region grade, format repaired)</h3>
<p>Before grading, the untrained answers get two mechanical repairs: a bare list of rooms is wrapped as <code>{{"rooms": [...]}}</code>, and
polygons written as flat number lists are paired up into points. Nothing else changes, so this measures whether the model understood the plan,
not whether it followed the output format. The trained model's answers need no repair{"" if n_cut_a == 0 else f" ({n_cut_a} were cut off and still score 0)"}.</p>
{compare_table(L['rows'], fmt)}
<h3>By plan size and style, {nm} (region grade, format repaired; untrained → trained)</h3>
{strata_table(L['strata'])}
<h3>Secondary: one-to-one grade, {nm} set (format repaired)</h3>
{compare_table(L['rows_one'], fmt)}
<details><summary>By plan size and style, {nm} (one-to-one, format repaired)</summary>{strata_table(L['strata'], 'room_f1', 'edge_f1')}</details>
<h3>Strict grading, {nm} set (answers graded exactly as written)</h3>
<p>Only {n_ok} of {nb} untrained answers were well-formed as written; the rest failed on format or never finished:</p>
<table><thead><tr><th>Untrained answer format</th><th>Images</th></tr></thead><tbody>{fmt_rows}</tbody></table>
<p>Graded strictly, the untrained model gives a usable answer {fmt(sname['parse_ok']['mean_b'], 'parse_ok')} of the time (repaired:
{fmt(lname['parse_ok']['mean_b'], 'parse_ok')}), and its region-grade room F1 drops from {fmt(lname['region_f1']['mean_b'])} to {fmt(sname['region_f1']['mean_b'])}
and connection F1 from {fmt(lname['region_edge_f1']['mean_b'])} to {fmt(sname['region_edge_f1']['mean_b'])}.
Either way the gap to the trained model is almost entirely about reading the plan, not the format.</p>
{compare_table(S['rows'], fmt)}
<details><summary>Strict, one-to-one grade, and by plan size and style ({nm})</summary>{compare_table(S['rows_one'], fmt)}
{strata_table(S['strata'])}</details>"""


def base_section(slug, base):
    T = load_compare(slug, base, "test") if base else None
    V = load_compare(slug, base, "val") if base else None
    if T is None and V is None:
        return """<section id="baseline"><h2>7. Before vs. after training</h2>
<div class="pending"><strong>Pending.</strong> The untrained Qwen3.5-4B has not been graded yet.</div></section>"""
    main = T or V
    S = main["lenient"]
    split = main["split"]
    pa, pb = S["pooled"]["a"], S["pooled"]["b"]
    med = median_best_iou(split, f"{base}_lenient")
    med_txt = (f" For half of the true rooms, its closest room overlaps them by "
               f"{100 * med:.0f}% or less.") if med is not None else ""
    held = ('<span class="ho">held out</span> Neither model saw these images in training or used them to choose settings.'
            if split == "test" else
            '<span class="nh">not held out</span> These validation images chose the trained model\'s checkpoint.')
    val_part = ""
    if T is not None and V is not None:
        val_part = f"""<details class="split"><summary>The same comparison on the 60 validation images (not held out for the trained model)</summary>
{HELD_NOTE}{compare_block(V, base)}</details>"""
    return f"""<section id="baseline"><h2>7. Before vs. after training</h2>
<p>The same Qwen3.5-4B before fine-tuning, with the same prompt, image size and 6,500-token limit, on the same
{S['n_images']} {SPLIT_NAME[split]} images ({S['n_plans']} plans, each in both styles). <strong>Training made the difference between a model that
cannot do the task and one that mostly can.</strong> Even with its formatting mistakes repaired, the untrained model writes
plausible-looking rooms with sensible types but cannot place them: under the region grade, {pb['credited']} of {pb['gt_rooms']:,} true rooms
({100 * pb['credited'] / pb['gt_rooms']:.1f}%) get credit, against {pa['credited']:,} ({100 * pa['credited'] / pa['gt_rooms']:.0f}%) after training, and
{pb['region_edge_tp']} of its {pb['region_pred_edges']:,} connections count as right.{med_txt}</p>
<p class="note">{held}</p>
{compare_block(main, base)}
<details><summary>How the comparison is computed</summary>
<ul>
<li><strong>Paired:</strong> both models answered the same images, so each image gives one difference (trained minus untrained).</li>
<li><strong>Test:</strong> Wilcoxon signed-rank on per-image scores (no normality assumption); exact McNemar test for the yes/no
“valid JSON” outcome. Two-sided. p-values are Holm-corrected across the metrics in each table.</li>
<li><strong>Grades:</strong> the main tables use the region grade (section 3); each has a one-to-one table below it.</li>
<li><strong>Format repair:</strong> the main tables grade the untrained answers after two mechanical fixes (bare list → wrapped; flat
coordinates → points). The strict tables grade every answer exactly as written; that is the stricter, format-sensitive view.</li>
<li><strong>95% CI:</strong> bootstrap of the mean difference, {main['bootstrap']:,} resamples, resampling <em>plans</em> rather than images,
because each plan appears twice (original and clean) and the two are not independent.</li>
<li><strong>Effect size:</strong> matched-pairs rank-biserial correlation, from −1 (untrained always better) to +1 (trained always better).</li>
<li><strong>Small n:</strong> room types (and, one-to-one, shape overlap) exist only where a room got credit, so they are compared on the images where
both models have one; read them as indicative. Direction, door/open and order need matched connections, which the untrained model almost never has.</li>
<li><strong>Held out:</strong> the test images were used for nothing else, for either model. The validation images were not trained on,
but their loss picked the trained model's checkpoint (the final step won, so the choice changed nothing); that comparison is shown separately below.</li>
</ul></details>
{val_part}
</section>"""


DIR_NAME = {"N": "north", "E": "east", "S": "south", "W": "west", "NE": "north-east", "NW": "north-west", "SE": "south-east", "SW": "south-west"}


def direction_section(slug):
    """Section 6: connection directions (reports/directions_test_<slug>.json, from scripts/direction_stats.py)."""
    p = os.path.join(ROOT, "reports", f"directions_test_{slug}.json")
    if not os.path.exists(p):
        return ""
    R = json.load(open(p))
    pv = os.path.join(ROOT, "reports", f"directions_val_{slug}.json")
    V = json.load(open(pv)) if os.path.exists(pv) else None
    pb = os.path.join(ROOT, "reports", "directions_test_gpu4b_base_lenient.json")
    Bz = json.load(open(pb)) if os.path.exists(pb) else None
    o = R["overall"]
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    ci = lambda a: f"[{100 * a['ci'][0]:.1f}, {100 * a['ci'][1]:.1f}]" if a.get("ci") else "–"  # noqa: E731
    order = ["N", "E", "S", "W", "NE", "SE", "SW", "NW"]
    bars = bar_chart([(f"{DIR_NAME[d]} (n = {R['by_true_dir'][d]['n']})", R["by_true_dir"][d]["acc"]) for d in order if d in R["by_true_dir"]],
                     max_v=1.0, label_w=170, fmt_v=lambda v: f"{100 * v:.1f}%")
    cols = [d for d in order if any(d in r for r in R["confusion"].values())]
    conf = "".join(f"<tr><td>{DIR_NAME[g]}</td>" + "".join(
        f"<td class='num'>{'<strong>' if g == a_ else ''}{R['confusion'][g].get(a_, 0) or '·'}{'</strong>' if g == a_ else ''}</td>" for a_ in cols) + "</tr>"
        for g in order if g in R["confusion"])
    grp = lambda title, d: "".join(f"<tr><td>{title(k)}</td><td class='num'>{v['n']:,}</td><td class='num'>{pct(v['acc'])}</td><td class='num'>{ci(v)}</td></tr>"  # noqa: E731
                                   for k, v in d.items() if v["n"])
    kinds = grp(lambda k: {"room, door": "between rooms, door", "room, open": "between rooms, open (no door)",
                           "outside, door": "to the outside, door", "outside, open": "to the outside, open"}.get(k, k), R["by_target_kind"])
    sizes = grp(lambda k: f"{k} plans", R["by_difficulty"]) + grp(lambda k: f"{k} style", R["by_style"])
    off = R["degrees_off"]
    cr = R["centre_rule"]
    fa = R["facing"]
    extra = ""
    if V:
        extra += f" On the 60 validation images (<span class=\"nh\">not held out</span>) it's {pct(V['overall']['acc'])} of {V['overall']['n']:,}."
    if Bz:
        extra += (f" The untrained model, format repaired, has only {Bz['overall']['n']} scorable connection ends on test (it rarely matches rooms), "
                  f"of which {pct(Bz['overall']['acc'])} are right; too few to compare.")
    return f"""<section id="directions"><h2>6. Connection directions</h2>
<p>Every connection sits in a wall of each room it joins, and each wall has a compass direction (north is up on the plan).
This is what buildLang's sides encode and what a route description needs ("the door on the south wall").</p>
<p><strong>Where the true direction comes from.</strong> The ground truth is built from CubiCasa's door annotations: each door is a
rectangle in a wall; the parser finds the rooms on its two faces and puts the link on the side of each room that contains the door.
Open connections (no door) go on the shared wall. So each true link carries the direction of the wall its doorway is in.</p>
<p><strong>How it's scored.</strong> The same way as "side direction correct" in section 4:</p>
<ul>
<li>Only rooms matched one-to-one (IoU ≥ 0.5) count, and only neighbours that appear exactly once around the room in both the answer and the
ground truth. Pairs joined by two doors are skipped, and the outside counts as a neighbour.</li>
<li>Each end of a connection is scored separately, as right or wrong.</li>
<li>On the test set that covers {o['n']:,} connection ends in {R['images']} images, about 57% of all true connection ends. The rest belong to rooms
that weren't matched one-to-one, or to pairs joined by two doors. The region grade doesn't score directions, because a merged room has no single wall for a link.</li>
</ul>
<div class="summary"><strong>Result: when the model finds a connection, it almost always puts it on the right wall.</strong>
<ul>
<li><strong>Overall:</strong> {pct(o['acc'])} of connection ends are on the right wall {ci(o)}; {pct(R['within_45'])} are within 45°.</li>
<li><strong>Misses:</strong> {off.get('90', 0)} of them are 90° off, {off.get('45', 0)} are 45° off (all of them on a diagonal wall) and {off.get('180', 0)} is 180° off.</li>
<li><strong>Misses come in pairs.</strong> Of the 36 wrong ends whose other end is also scored, 34 have both ends wrong: they move together to another
wall the two rooms share. The model puts the doorway on the wrong shared wall, rather than contradicting itself.</li>
<li><strong>Open connections are harder:</strong> {pct(R['by_target_kind']['room, open']['acc'])} right, against {pct(R['by_target_kind']['room, door']['acc'])} for doors.
With no door drawn, the opening can span more than one wall.</li>
<li><strong>It reads doors, not just room positions.</strong> Guessing the direction from where the neighbour's centre lies, using the true outlines, is
right {pct(cr['acc_true_outlines'])} of the time on the same connections. The model gets {cr['model_right_rule_wrong']} of them right where that guess is wrong,
and {cr['model_wrong_rule_right']} wrong where it's right (exact McNemar, p &lt; 0.001).</li>
<li><strong>Consistency:</strong> for connections listed on both rooms, the two walls face each other (north–south, east–west) in {pct(fa['answer']['share'])} of the
model's connections ({fa['answer']['n']:,}), and in {pct(fa['truth']['share'])} of the true ones.</li>
</ul>{extra}</div>
<h3>By true direction</h3>
{bars}
<details><summary>Confusion table (rows: true direction; columns: the model's)</summary>
<table class="compact"><thead><tr><th>True \\ answer</th>{''.join(f'<th>{a_}</th>' for a_ in cols)}</tr></thead><tbody>{conf}</tbody></table>
<p class="note">Diagonal walls are rare ({R['diagonal_true']} of {o['n']:,} connection ends) and account for all 45° misses.</p></details>
<h3>By kind of connection, plan size and style</h3>
<table><thead><tr><th>Group</th><th>Connection ends</th><th>Right wall</th><th>95% CI</th></tr></thead><tbody>{kinds}{sizes}</tbody></table>
<p class="note">CI: cluster bootstrap over plans. The outside-door row is 100%.</p>
<h3>What the model doesn't learn: where along the wall the door is</h3>
<p>The training answers say which wall each connection is on, and in which order connections come along a room's walls (neighbour order, 99% right).
They don't say where along the wall the door is, how wide it is or which way it swings, although CubiCasa draws every door.
So the model locates doors only to the wall. Distances measured through doorways, or a door's exact position for navigation, would need door positions
in the answer format and a new training run.</p>
</section>"""


GPT_EXAMPLES = [(94, "Close: GPT-5.5 finds nearly every room and connection (both models struggle with types on this clean drawing)"), (79, "A miss: GPT-5.5 gets the top two rooms, then squeezes the rest into a strip and leaves half the flat empty"),
                (101, "A large plan: GPT-5.5 falls behind on connections")]


def gpt_examples():
    if not os.path.isdir(os.path.join(ROOT, "runs", "test", "pred_gpt55")):
        return ""
    out = ['<h3>Examples</h3><p class="note">Colours as in section 3. Ground truth is coloured for GPT-5.5\'s answer.</p>']
    for n, (idx, title) in enumerate(GPT_EXAMPLES, 1):
        if not os.path.exists(os.path.join(ROOT, "runs", "test", "pred_gpt55", f"{idx:05d}.json")):
            continue
        fg, fp, _, mg, _ = region_figures("test", idx, "gpt55", "gpt55")
        _, ft, _, mt, _ = region_figures("test", idx, "gpu4b_best", "gptcmp_trained")
        figs = [(fg, "Ground truth, coloured for GPT-5.5"), (fp, f"GPT-5.5: rooms F1 {mg['region_f1']:.2f}, connections F1 {mg['region_edge_f1']:.2f}"),
                (ft, f"Trained Qwen3.5-4B: rooms F1 {mt['region_f1']:.2f}, connections F1 {mt['region_edge_f1']:.2f}")]
        figh = "".join(f'<figure><a href="{IMG_REL}/{f}"><img src="{IMG_REL}/{f}" alt="{esc(c)}"></a><figcaption>{esc(c)}</figcaption></figure>' for f, c in figs)
        out.append(f'<article class="example"><h4>Example {n}. {esc(title)} <span class="hint">(test image {idx})</span></h4><div class="panels">{figh}</div></article>')
    return "".join(out)


def gpt_section():
    """Section 8: GPT-5.5 pilot (reports/gpt55_pilot.json, from scripts/gpt55_pilot_eval.py)."""
    p = os.path.join(ROOT, "reports", "gpt55_pilot.json")
    if not os.path.exists(p):
        return ""
    R = json.load(open(p))
    M, T = R["means"], R["tests"]
    series = [("GPT-5.5", "var(--series-2)"), ("trained Qwen3.5-4B", "var(--series-1)"), ("untrained Qwen3.5-4B", "var(--series-3)")]
    who = {"GPT-5.5": "gpt", "trained Qwen3.5-4B": "trained", "untrained Qwen3.5-4B": "untrained"}
    groups = [g["complexity"] for g in R["by_complexity"]]
    G = {g["complexity"]: g for g in R["by_complexity"]}
    vals_r = {(g, s_): G[g][f"{who[s_]}_rooms"] for g in groups for s_, _ in series}
    vals_c = {(g, s_): G[g][f"{who[s_]}_conn"] for g in groups for s_, _ in series}
    ch_r = multi_columns(groups, series, vals_r, height=140, ylabel="rooms F1 (region grade), mean per image")
    ch_c = multi_columns(groups, series, vals_c, height=140, ylabel="connections F1 (region grade), mean per image")
    f = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"  # noqa: E731
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.0f}%"  # noqa: E731
    main = "".join(f"<tr><td>{name}</td>" + "".join(f"<td class='num'>{fmt(M[f'{w}_{k}'])}</td>" for w in ("gpt", "trained", "untrained")) + "</tr>"
                   for name, k, fmt in (("Rooms F1 (region grade)", "region_f1", f), ("Room types correct", "region_type_acc", pc),
                                        ("Connections F1 (region grade)", "region_edge_f1", f), ("Rooms F1 (one-to-one)", "room_f1", f),
                                        ("Room shape overlap (IoU)", "room_miou", f), ("Connections F1 (one-to-one)", "edge_f1", f),
                                        ("Side direction correct", "dir_acc", pc)))
    cr = R["credited"]
    main += (f"<tr><td>True rooms credited (of {R['true_rooms']})</td><td class='num'>{cr['gpt']}</td><td class='num'>{cr['trained']}</td>"
             f"<td class='num'>{cr['untrained']}</td></tr>")
    tt = "".join(f"<tr><td>{lab}</td><td class='num'>{T[k]['gpt_better']} / {T[k]['same']} / {T[k]['gpt_worse']}</td>"
                 f"<td class='num'>{T[k]['mean_diff']:+.2f}</td><td class='num'>{T[k]['p']:.3f}</td></tr>"
                 for lab, k in (("Rooms F1 vs trained", "region_f1_vs_trained"), ("Connections F1 vs trained", "region_edge_f1_vs_trained"),
                                ("Rooms F1 vs untrained", "region_f1_vs_untrained"), ("Connections F1 vs untrained", "region_edge_f1_vs_untrained")))
    bc = "".join(f"<tr><td>{g['complexity']}</td><td class='num'>{g['images']}</td><td class='num'>{f(g['gpt_rooms'])} / {f(g['trained_rooms'])} / {f(g['untrained_rooms'])}</td>"
                 f"<td class='num'>{f(g['gpt_conn'])} / {f(g['trained_conn'])} / {f(g['untrained_conn'])}</td><td class='num'>${g['cost']:.2f}</td>"
                 f"<td class='num'>{g['reasoning']:,.0f}</td></tr>" for g in R["by_complexity"])
    pi = "".join(f"<tr><td>{r['img_index']}</td><td>{r['difficulty']}, {r['style']}</td><td class='num'>{r['n_rooms']}</td>"
                 f"<td class='num'>{f(r['gpt_region_f1'])}</td><td class='num'>{f(r['trained_region_f1'])}</td><td class='num'>{f(r['gpt_region_edge_f1'])}</td>"
                 f"<td class='num'>{f(r['trained_region_edge_f1'])}</td><td class='num'>{r['reasoning_tokens']:,}</td><td class='num'>${r['cost']:.2f}</td></tr>"
                 for r in R["per_image"])
    t_tr = T["region_f1_vs_trained"]
    return f"""<section id="gpt"><h2>8. A frontier model for comparison: GPT-5.5 (pilot, {R['images']} images)</h2>
<p><strong>Setup.</strong></p>
<ul>
<li><strong>Images:</strong> {R['images']} held-out test images, chosen to cover plan complexity. Five come from a first pilot (one per size and style), and ten more
from ten equal bins of room count (5 to 25 rooms), styles alternating.</li>
<li><strong>Prompt and grading:</strong> the same system and user prompt, image size and grader as for Qwen3.5-4B.</li>
<li><strong>Model settings:</strong> GPT-5.5 via OpenRouter, pinned to OpenAI, with data collection denied. Medium reasoning, temperature 0,
output capped at 24,000 tokens.</li>
<li><strong>Spending:</strong> sent one image at a time, with the spend checked against the approved cap after each.</li>
</ul>
<div class="summary"><strong>Result: GPT-5.5 follows the format perfectly but finds and places rooms less well than the trained 4B model.</strong>
<ul>
<li><strong>Format:</strong> all {R['images']} answers were valid JSON in the required format, with none cut off and no repair needed.</li>
<li><strong>Versus the trained model:</strong> rooms F1 {f(M['gpt_region_f1'])} against {f(M['trained_region_f1'])}, and connections F1 {f(M['gpt_region_edge_f1'])} against
{f(M['trained_region_edge_f1'])} (region grade). The trained model is better on {t_tr['gpt_worse']} of {R['images']} images for rooms
(Wilcoxon p = {t_tr['p']:.3f}).</li>
<li><strong>Room shapes:</strong> the rooms it does match overlap their true outlines less closely (IoU {f(M['gpt_room_miou'])} against {f(M['trained_room_miou'])}).</li>
<li><strong>It's far ahead of the untrained 4B model</strong> (rooms F1 {f(M['untrained_region_f1'])} format repaired), and where it finds a connection, its direction is as
reliable ({pc(M['gpt_dir_acc'])}).</li>
<li><strong>The gap holds at every complexity level,</strong> from 5-room to 25-room plans.</li>
<li><strong>Cost:</strong> ${R['cost_total']:.2f} for the {R['images']} images (${R['cost_min']:.2f}–{R['cost_max']:.2f} each, mostly hidden reasoning, about
{R['reasoning_mean']:,.0f} tokens per image). The full test set would be about ${R['full_test_projection']:.0f}; not run.</li>
</ul>
With {R['images']} images, these numbers show direction, not precise values.</div>
<table><thead><tr><th>Mean over {R['images']} images</th><th>GPT-5.5</th><th>Trained Qwen3.5-4B</th><th>Untrained Qwen3.5-4B (format repaired)</th></tr></thead><tbody>{main}</tbody></table>
<p class="note">Room types, shape overlap and direction count only the rooms and connections each model got credit for; for the untrained model
that's {cr['untrained']} rooms, so its type and overlap figures rest on almost nothing.</p>
<h3>By plan complexity</h3>
<div class="legend">{''.join(f'<span><i style="background:{c}"></i>{esc(s_)}</span>' for s_, c in series)}</div>
{ch_r}{ch_c}
<details><summary>Table view</summary><table><thead><tr><th>Plan complexity</th><th>Images</th><th>Rooms F1: GPT / trained / untrained</th>
<th>Connections F1: GPT / trained / untrained</th><th>GPT cost per image</th><th>GPT reasoning tokens</th></tr></thead><tbody>{bc}</tbody></table></details>
<details><summary>Paired comparison (GPT-5.5 minus the other model, per image)</summary>
<table><thead><tr><th>Metric</th><th>GPT better / same / worse</th><th>Mean difference</th><th>Wilcoxon p</th></tr></thead><tbody>{tt}</tbody></table>
<p class="note">Not corrected for multiple tests; with {R['images']} images, read as direction only.</p></details>
<details><summary>Per image</summary><table><thead><tr><th>Test image</th><th>Plan</th><th>Rooms</th><th>Rooms F1 GPT</th><th>Rooms F1 trained</th>
<th>Connections F1 GPT</th><th>Connections F1 trained</th><th>GPT reasoning tokens</th><th>GPT cost</th></tr></thead><tbody>{pi}</tbody></table></details>
{gpt_examples()}
<p class="note">Files: <code>scripts/openrouter_run.py</code> (the runs), <code>runs/test/out_gpt55_pilot*.csv</code> and their <code>.costs.csv</code>,
<code>scripts/gpt55_pilot_eval.py</code> → <code>reports/gpt55_pilot.json</code>. Cost and budget details: <code>reports/openrouter_gpt55_estimate.md</code>.</p>
</section>"""


def corridor_picture(idx, plan, fname):
    """Test plan with the corridors used for step 1 (orange) and the region crops (outlined, numbered)."""
    from PIL import Image as _I, ImageDraw as _D, ImageFont as _F
    meta = {m["plan"]: m for m in json.load(open(os.path.join(ROOT, "runs", "hallway_test", "plans.json")))}[plan]
    reg = {e["plan"]: e for e in json.load(open(os.path.join(ROOT, "runs", "hallway_test", "regions", "tiles.json")))}[plan]
    im = _I.open(os.path.join(ROOT, "runs", "test", "images", f"{idx:05d}.png")).convert("RGB")
    ov = _I.new("RGBA", im.size, (0, 0, 0, 0))
    d = _D.Draw(ov)
    for c in meta["corridors"]:
        d.polygon([tuple(p) for p in c["polygon"]], fill=(241, 138, 89, 110), outline=(200, 80, 20, 255))
    cols = [(37, 125, 224), (10, 172, 35), (140, 60, 200), (220, 60, 60), (0, 150, 150), (120, 90, 0)]
    try:
        fnt = _F.truetype("/System/Library/Fonts/Helvetica.ttc", max(14, im.width // 45))
    except Exception:
        fnt = None
    for k, t in enumerate(reg["tiles"]):
        x0, y0, x1, y1 = t["box"]
        o = 3 * (k % 3)
        d.rectangle([x0 + o, y0 + o, x1 - o, y1 - o], outline=cols[k % len(cols)] + (255,), width=4)
        d.text((x0 + o + 6, y0 + o + 4), str(k + 1), fill=cols[k % len(cols)] + (255,), font=fnt)
    out = _I.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    out.thumbnail((900, 900))
    out.save(os.path.join(IMG_DIR, fname), quality=85)
    return fname


HALL_EXAMPLES = [("cc108", "Big gain on a two-unit plan: each crop holds one unit around its hall"),
                 ("cc125", "Connections recovered: the whole-plan answer finds most rooms but connects them wrongly"),
                 ("cc138", "A loss on a clean drawing: the crops call every room just “room” and miss some connections")]
METHOD_NAME = {"whole": "Whole plan", "tiles": "2×2 tiles, stitched", "hallway": "Hallway split (corridors first)"}


def hallway_section():
    """Section 9: two-step drafting, corridors first (reports/hallway_test.json, from scripts/hallway_test.py)."""
    p = os.path.join(ROOT, "reports", "hallway_test.json")
    if not os.path.exists(p):
        return ""
    R = json.load(open(p))
    S = {(r["set"], r["method"]): r for r in R["summary"]}
    meths = ["whole", "tiles", "hallway"]
    f2 = lambda v: f"{v:.2f}"  # noqa: E731
    rows = ""
    for st in ("all rooms", "without corridors"):
        for me in meths:
            r = S[(st, me)]
            rows += (f"<tr><td>{st}</td><td>{METHOD_NAME[me]}</td><td class='num'>{f2(r['region_f1'])}</td><td class='num'>{100 * r['type_acc']:.0f}%</td>"
                     f"<td class='num'>{f2(r['region_edge_f1'])}</td><td class='num'>{f2(r['room_f1'])}</td><td class='num'>{f2(r['edge_f1'])}</td>"
                     f"<td class='num'>{r['rooms_credited']}</td><td class='num'>{r['minutes']:.0f}</td></tr>")
    wl = "".join(f"<tr><td>{w['set']}</td><td>vs {METHOD_NAME[w['vs']].lower()}</td><td>{'rooms F1' if w['metric'] == 'region_f1' else 'connections F1'}</td>"
                 f"<td class='num'>{w['better']} / {w['same']} / {w['worse']}</td><td class='num'>{w['mean_diff']:+.2f}</td></tr>" for w in R["hallway_vs"])
    pp = pd.DataFrame([r for r in R["per_plan"] if r["set"] == "all rooms"])
    meta = {m["plan"]: m for m in R["plans"]}
    prow = ""
    for plan, g in pp.groupby("plan"):
        g = g.set_index("method")
        m = meta[plan]
        prow += (f"<tr><td>{plan}</td><td>{m['difficulty']}, {m['style']}</td><td class='num'>{m['rooms']}</td><td class='num'>{len(m['corridors'])}</td>"
                 f"<td class='num'>{m['regions']}</td>" + "".join(f"<td class='num'>{f2(g.loc[me, 'region_f1'])} / {f2(g.loc[me, 'region_edge_f1'])}</td>" for me in meths) + "</tr>")
    a = {me: S[("all rooms", me)] for me in meths}
    nc = {me: S[("without corridors", me)] for me in meths}
    series = [("whole plan", "var(--series-3)"), ("2×2 tiles", "var(--series-2)"), ("hallway split", "var(--series-1)")]
    key = dict(zip([s_ for s_, _ in series], meths))
    labs = ["rooms F1", "connections F1", "rooms F1, corridors removed", "connections F1, corridors removed"]
    vals = {}
    for s_, _ in series:
        me = key[s_]
        vals[("rooms F1", s_)] = a[me]["region_f1"]
        vals[("connections F1", s_)] = a[me]["region_edge_f1"]
        vals[("rooms F1, corridors removed", s_)] = nc[me]["region_f1"]
        vals[("connections F1, corridors removed", s_)] = nc[me]["region_edge_f1"]
    chart = multi_columns(labs, series, vals, height=150, ylabel="mean over the 10 plans (region grade)")
    # examples
    ex = []
    answers = os.path.join(ROOT, "runs", "hallway_test", "answers")
    for n, (plan, title) in enumerate(HALL_EXAMPLES, 1):
        if plan not in meta:
            continue
        idx = meta[plan]["img_index"]
        gt = load_task(os.path.join(answers, f"{plan}__gt.json"))
        figs = [(corridor_picture(idx, plan, f"hall_{plan}_regions.jpg"), f"Step 1: corridors (orange) and the {meta[plan]['regions']} region crops")]
        scores = {}
        for me in ("hallway", "whole", "tiles"):
            fg, fp, _, mm, _ = region_figures("test", idx, None, f"hall_{me}", pred=load_task(os.path.join(answers, f"{plan}__{me}.json")), gt=gt)
            if me == "hallway":
                figs.append((fg, "Ground truth, coloured for the hallway split's answer"))
            scores[me] = mm
            figs.append((fp, f"{METHOD_NAME[me]}: rooms F1 {mm['region_f1']:.2f}, connections F1 {mm['region_edge_f1']:.2f}"))
        figh = "".join(f'<figure><a href="{IMG_REL}/{f}"><img src="{IMG_REL}/{f}" alt="{esc(c)}"></a><figcaption>{esc(c)}</figcaption></figure>' for f, c in figs)
        ex.append(f"""<article class="example"><h3>Example {n}. {esc(title)} <span class="hint">(test image {idx}, {meta[plan]['rooms']} rooms)</span></h3>
<div class="panels">{figh}</div></article>""")
    return f"""<section id="corridors"><h2>9. Corridors first: splitting plans by hallway (CubiCasa test)</h2>
<p><strong>Idea.</strong> Drafting happens in two steps:</p>
<ol>
<li><strong>Step 1:</strong> outline the corridors as rectangular segments, and split the plan into the regions between them.</li>
<li><strong>Step 2:</strong> the trained model drafts each region (cropped with a strip of its corridor), and the answers are stitched back into one plan.
An answer room lying mostly on a known corridor becomes that corridor, and a room seen in two crops is kept once.</li>
</ol>
<p>Cutting along corridors should split fewer rooms and hide fewer connections than cutting a plan into a grid (section 10), because the
connections across a cut are mostly room-to-corridor, and step 1 already knows the corridors.</p>
<p><strong>Test.</strong></p>
<ul>
<li><strong>Plans:</strong> 10 held-out test plans with an interior corridor at least 30% of the plan's length, one image per plan, styles alternating.</li>
<li><strong>Step 1:</strong> stood in for by the true corridor outlines, which makes this an upper bound for what hand-drawn or automatic corridors can give.</li>
<li><strong>Comparison:</strong> the same model (4-bit-matched merge, on the Mac) on the whole plan and on stitched 2×2 tiles.</li>
<li><strong>Grading:</strong> every method is graded as a whole plan against the ground truth, with connections to the outside removed on both sides,
since crops can't tell a cut edge from the outside. "Corridors removed" also drops the true corridor rooms, and answer rooms lying on them,
so it measures the other rooms, which the corridors don't give away.</li>
</ul>
<div class="summary"><strong>Result: splitting by hallway beat both the whole plan and the 2×2 tiles.</strong>
<ul>
<li><strong>Rooms F1:</strong> {f2(a['hallway']['region_f1'])}, against {f2(a['whole']['region_f1'])} for the whole plan and {f2(a['tiles']['region_f1'])} for tiles.</li>
<li><strong>Connections F1:</strong> {f2(a['hallway']['region_edge_f1'])}, against {f2(a['whole']['region_edge_f1'])} and {f2(a['tiles']['region_edge_f1'])}.</li>
<li><strong>The gain isn't just the corridors given away:</strong> with them removed, the other rooms score {f2(nc['hallway']['region_f1'])} against
{f2(nc['whole']['region_f1'])}, and their connections {f2(nc['hallway']['region_edge_f1'])} against {f2(nc['whole']['region_edge_f1'])}.</li>
<li><strong>It helps most where the whole-plan answer adds extra rooms or connects rooms wrongly</strong> (examples 1 and 2).</li>
<li><strong>It can also lose.</strong> On a clean drawing without text labels (example 3), the crops called every room just "room" and missed some connections:
each crop sees less of the flat, as in the crop test. Over the 10 plans, type accuracy is about the same as the whole plan's (62% against 61%).</li>
</ul>
These are 10 residential plans with the true corridors, so they show what the approach can give when the corridors are right; the school plans
use hand-drawn corridors instead (<code>hitl/corridors/</code>).</div>
<div class="legend">{''.join(f'<span><i style="background:{c}"></i>{esc(s_)}</span>' for s_, c in series)}</div>
{chart}
<details><summary>Table view</summary>
<table><thead><tr><th>Rooms scored</th><th>Method</th><th>Rooms F1</th><th>Types correct</th><th>Connections F1</th><th>Rooms F1 (one-to-one)</th>
<th>Connections F1 (one-to-one)</th><th>True rooms credited</th><th>Drafting minutes (Mac, 10 plans)</th></tr></thead><tbody>{rows}</tbody></table></details>
<details><summary>Per plan: hallway split better / same / worse</summary>
<table><thead><tr><th>Rooms scored</th><th>Against</th><th>Metric</th><th>Better / same / worse</th><th>Mean difference</th></tr></thead><tbody>{wl}</tbody></table>
<p class="note">10 plans: direction only, no significance tests.</p></details>
<details><summary>Per plan: rooms F1 / connections F1</summary>
<table><thead><tr><th>Plan</th><th>Size, style</th><th>Rooms</th><th>Corridors</th><th>Regions</th><th>Whole plan</th><th>2×2 tiles</th><th>Hallway split</th></tr></thead>
<tbody>{prow}</tbody></table></details>
<h3>Examples</h3>
<p class="note">Colours as in section 3: green ✓ / red ✗ = credited room with the right / wrong type; orange dashed = extra; yellow dashed = missed; blue lines = connections
that count, red = missed or wrong; grey = excused.</p>
{''.join(ex)}
<p class="note">Files: <code>scripts/corridor_pipeline.py</code> (regions, crops, stitching), <code>scripts/hallway_test.py</code> → <code>reports/hallway_test.json</code>,
<code>runs/hallway_test/</code>.</p>
</section>"""


GRID_NAME = {"1x1": "whole plan", "2x2": "2×2", "2x2up": "2×2 enlarged", "3x3": "3×3", "3x3up": "3×3 enlarged"}


def crop_section():
    """Section 7: the crop test (reports/crop_test.json, from scripts/crop_test.py)."""
    p = os.path.join(ROOT, "reports", "crop_test.json")
    if not os.path.exists(p):
        return ""
    R = json.load(open(p))
    G = {(g["difficulty"], g["grid"]): g for g in R["groups"]}
    grids = ["1x1", "2x2", "2x2up", "3x3", "3x3up"]
    zoom = {g: G[("all", g)]["zoom"] for g in grids}  # detail per room relative to the whole plan, as the model sees it
    zs = lambda z: f"{z:.2f}".rstrip("0").rstrip(".")  # noqa: E731
    name = lambda g: f"{GRID_NAME[g]} · zoom ×{zs(zoom[g])}"  # noqa: E731
    labs = [name(g) for g in grids]
    series = [("rooms (F1)", "var(--series-1)"), ("room types correct", "var(--series-2)"), ("connections (F1)", "var(--series-3)")]
    key = {"rooms (F1)": "room_f1", "room types correct": "type_acc", "connections (F1)": "conn_f1"}
    charts = []
    for dif, title in (("large", "Large plans (6 plans, 14–34 rooms)"), ("medium", "Medium plans (4 plans, 9–13 rooms)")):
        vals = {(name(g), sname): G[(dif, g)][key[sname]] for g in grids for sname, _ in series}
        charts.append(f"<h3>{title}</h3>" + multi_columns(labs, series, vals, height=150, ylabel="pooled over all tiles of each grid",
                                                           tipf=lambda l, s_, v: f"{l}, {s_}: {100 * v:.0f}%"))
    rows = "".join(
        f"<tr><td>{dif}</td><td>{GRID_NAME[g]}</td><td class='num'>×{zs(zoom[g])}</td><td class='num'>{G[(dif, g)]['tiles']}</td>"
        f"<td class='num'>{G[(dif, g)]['room_f1']:.2f}</td><td class='num'>{100 * G[(dif, g)]['type_acc']:.0f}%</td>"
        f"<td class='num'>{G[(dif, g)]['conn_f1']:.2f}</td><td class='num'>{100 * G[(dif, g)]['rooms_found_whole_plan']:.0f}%</td>"
        f"<td class='num'>{100 * G[(dif, g)]['conns_inside_a_tile']:.0f}%</td><td class='num'>{G[(dif, g)]['rooms_never_whole']}</td>"
        f"<td class='num'>{G[(dif, g)]['cut_off']}</td><td class='num'>{G[(dif, g)]['minutes']:.0f}</td></tr>"
        for dif in ("large", "medium", "all") for g in grids)
    wl = "".join(f"<tr><td>{name(r['grid'])}</td>" + "".join(f"<td class='num'>{' / '.join(map(str, r[k]))}</td>"
                 for k in ("room_f1", "type_acc", "conn_f1", "rooms_found_whole_plan")) + "</tr>" for r in R["vs_whole_plan"])
    pp = pd.DataFrame(R["per_plan"]).merge(pd.DataFrame(R["plans"]), on="plan")
    prow = ""
    for plan, d in pp.sort_values(["difficulty", "n_rooms"], ascending=[True, False]).groupby("plan", sort=False):
        d = d.set_index("grid")
        r0 = d.iloc[0]
        prow += (f"<tr><td>{plan}</td><td>{r0.difficulty}, {r0['style']}</td><td class='num'>{r0.n_rooms}</td>" +
                 "".join(f"<td class='num'>{d.loc[g, 'room_f1']:.2f} / {d.loc[g, 'conn_f1']:.2f}</td>" for g in grids) + "</tr>")
    a1, a2, a3u = G[("all", "1x1")], G[("all", "2x2")], G[("all", "3x3up")]
    big = pp[(pp.plan == "cc105")].set_index("grid")
    return f"""<section id="crops"><h2>10. Crop test: whole plan or tiles?</h2>
<p><strong>Question.</strong> Would the model draft a plan better if it saw it in pieces? The answer matters for the correction tool,
where real plans are often larger and denser than CubiCasa's. Ten held-out test plans (6 large, 4 medium; each a different plan, both styles)
were cut into 2×2 and 3×3 tiles, with neighbouring tiles overlapping by 15%. Each grid was run two ways:
<em>as cut</em> (fewer rooms per image, same detail, because CubiCasa images are already 1,024 px) and <em>enlarged</em> to 1,024 px
(fewer rooms and more detail).</p>
<p><strong>Zoom</strong> is the detail per room relative to the whole plan, as the model sees it (after shrinking to 1,024 px). It is ×1 for the whole plan and for tiles as cut,
×{zs(zoom['2x2up'])} for 2×2 tiles enlarged and ×{zs(zoom['3x3up'])} for 3×3 tiles enlarged. On a large scan, tiles as cut would also zoom in; here they can't.</p>
<p>The trained model ran all 260 tiles on the 3080, exactly as in the benchmark; the whole-plan answers are its
test-set answers.</p>
<p><strong>Scoring.</strong> The ground truth is clipped to each tile:</p>
<ul>
<li>A room at least half inside the tile is expected there, cut to the tile edge.</li>
<li>A smaller sliver is ignored, in the ground truth and in the answer.</li>
<li>Connections count when both rooms are expected and the doorway is inside the tile.</li>
<li>Connections to the outside are left out, since a tile's edge isn't the building's outside. The same applies to the whole-plan row here.</li>
</ul>
<p>Counts are pooled over all tiles, under the region grade.</p>
<div class="summary"><strong>Result: on CubiCasa-sized plans, the whole plan is best.</strong>
<ul>
<li><strong>Rooms:</strong> F1 {a1['room_f1']:.2f} on the whole plan against {a2['room_f1']:.2f} for the best grid (2×2).</li>
<li><strong>Room types:</strong> {100 * a1['type_acc']:.0f}% correct against {100 * a2['type_acc']:.0f}%. With most of the flat cut away, a living room becomes "room" or
"garage"; context matters for types.</li>
<li><strong>Connections:</strong> {a1['conn_f1']:.2f} against {a2['conn_f1']:.2f}. Cuts also hide connections: only {100 * a2['conns_inside_a_tile']:.0f}% (2×2) and
{100 * a3u['conns_inside_a_tile']:.0f}% (3×3) of a plan's connections lie whole inside any tile.</li>
<li><strong>Enlarging</strong> helps 3×3 tiles but not 2×2 ones; neither beats the whole plan.</li>
<li><strong>The exception is a plan too big for one answer.</strong> The largest plan (cc105, 34 rooms) looped and was cut off as a whole, scoring 0.
Its 2×2 tiles found {100 * big.loc['2x2', 'rooms_found_whole_plan']:.0f}% of its rooms, and its enlarged 3×3 tiles {100 * big.loc['3x3up', 'rooms_found_whole_plan']:.0f}%.</li>
</ul>
<strong>For the correction tool:</strong> draft whole plans; cut only plans whose whole-plan answer runs out of room, into as few pieces as needed.
These are CubiCasa plans at 1,024 px. Real, higher-resolution scans may behave differently, which is what the annotation zoom test checks
(<code>tools/annotator/HITL_FOLDERS.md</code>).</div>
<div class="legend">{''.join(f'<span><i style="background:{c}"></i>{esc(s_)}</span>' for s_, c in series)}</div>
{''.join(charts)}
<details><summary>Table view</summary>
<table><thead><tr><th>Plans</th><th>Grid</th><th>Zoom</th><th>Tiles</th><th>Rooms F1</th><th>Types correct</th><th>Connections F1</th>
<th>Plan's rooms found in some tile</th><th>Plan's connections inside some tile</th><th>Rooms too big for any tile</th><th>Cut off</th><th>Minutes (3080)</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">"Plan's rooms found in some tile": of the rooms at least half inside some tile, the share credited by at least one tile (mean over plans).
Connections F1 counts only connections inside a tile, so it doesn't include the ones the cuts hide.</p></details>
<details><summary>Per plan: tiles better / same / worse than the whole plan</summary>
<table><thead><tr><th>Grid</th><th>Rooms F1</th><th>Types correct</th><th>Connections F1</th><th>Rooms found in some tile</th></tr></thead><tbody>{wl}</tbody></table>
<p class="note">10 plans. With this few plans, the counts show direction only; no significance tests.</p></details>
<details><summary>Per plan: rooms F1 / connections F1</summary>
<table><thead><tr><th>Plan</th><th>Size, style</th><th>Rooms</th>{''.join(f'<th>{name(g)}</th>' for g in grids)}</tr></thead><tbody>{prow}</tbody></table></details>
<p class="note">Rebuild: <code>python scripts/crop_test.py import</code> (after copying <code>preds/crop_test.csv</code> back from the 3080), then this page.</p>
</section>"""


def examples_section(slug, base):
    rooms = {s: pd.read_csv(os.path.join(ROOT, "runs", s, f"rooms_{slug}.csv")) for s in ("val", "test")}
    graded = {s: pd.read_csv(os.path.join(ROOT, "runs", s, f"graded_{slug}.csv")) for s in ("val", "test")}
    def opt(split, kind, s_):
        p = os.path.join(ROOT, "runs", split, f"{kind}_{s_}.csv")
        return pd.read_csv(p) if base and os.path.exists(p) else None
    B = {sp: dict(rooms=opt(sp, "rooms", base), graded=opt(sp, "graded", base), rooms_l=opt(sp, "rooms", f"{base}_lenient"),
                  graded_l=opt(sp, "graded", f"{base}_lenient"), cmp=load_compare(slug, base, sp) if base else None)
         for sp in ("val", "test")}
    items = {s: pd.read_csv(os.path.join(ROOT, "runs", s, "items.csv")).drop_duplicates("img_index").set_index("img_index")
             for s in ("val", "test")}
    out_raw = {s: pd.read_csv(os.path.join(ROOT, "runs", s, f"out_{slug}.csv")).set_index("id") for s in ("val", "test")}
    h = ['<section id="examples"><h2>11. Examples</h2>',
         '<div class="key"><strong>How to read the pictures.</strong> '
         'Coloured by the region grade (section 3). '
         f'<span><i style="background:{EDGE_OK}"></i>ground truth: room credited</span>'
         f'<span><i style="background:{GOOD}"></i>✓ type right</span>'
         f'<span><i style="background:{BAD}"></i>✗ type wrong</span>'
         f'<span><i class="dash" style="border-color:{EXTRA}"></i>+ extra room (no credit)</span>'
         f'<span><i class="dash" style="border-color:{MISSED}"></i>− room not credited (missed, or merged across a wall/door)</span>'
         f'<span><i style="background:{NEUTRAL}"></i>ground truth “unknown” (type not scored)</span><br>'
         f'Lines join connected rooms: <b style="color:{EDGE_OK}">blue</b> = counts as right, '
         f'<b style="color:{BAD}">red</b> = wrong (answer) or missed (ground truth), '
         f'<b style="color:{NEUTRAL}">grey</b> = open connection inside one drawn room (excused); solid = door, dashed = open; '
         'a square marks a connection to the outside. Numbers after a type are the model’s confidence.</div>']
    for n, (split, idx, title, text) in enumerate(EXAMPLES, 1):
        meta = items[split].loc[idx]
        g = graded[split].set_index("img_index").loc[idx]
        raw = out_raw[split].loc[idx]
        fn_g, fn_p, wrong, _, _ = region_figures(split, idx, slug, "trained")
        cut_now = str(out_raw[split].loc[idx].get("finish_reason", "")) == "length"
        panels = [(fn_g, "Ground truth"),
                  (fn_p, "Trained model's answer (cut off: nothing to draw)" if cut_now else "Trained model's answer")]
        mrow = [("Trained", g)]
        bs = B[split]
        have_base = bs["graded"] is not None
        if have_base:
            gb_row = bs["graded"].set_index("img_index").loc[idx]
            cat = (bs["cmp"] or {}).get("format_b_by_id", {}).get(str(idx), "ok")
            if bs["graded_l"] is not None and cat not in ("ok", "cut off"):
                _, fn_b, _, _, _ = region_figures(split, idx, f"{base}_lenient", "base")
                cap = f"Untrained model's answer, format repaired (as written: {cat})"
                mrow.insert(0, ("Untrained (strict)", gb_row))
                mrow.insert(0, ("Untrained (format repaired)", bs["graded_l"].set_index("img_index").loc[idx]))
            else:
                _, fn_b, _, _, _ = region_figures(split, idx, base, "base")
                cap = "Untrained model's answer" + (f" ({cat})" if cat != "ok" else "")
                mrow.insert(0, ("Untrained", gb_row))
            panels.append((fn_b, cap))
        img_fn = f"{split}_{idx:05d}_input.jpg"
        im = Image.open(os.path.join(ROOT, "runs", split, "images", f"{idx:05d}.png")).convert("RGB")
        im.thumbnail((720, 720))
        im.save(os.path.join(IMG_DIR, img_fn), quality=82)
        panels.insert(0, (img_fn, "Input image"))
        figs = "".join(f'<figure><a href="{IMG_REL}/{f}"><img src="{IMG_REL}/{f}" alt="{esc(c)}"></a><figcaption>{esc(c)}</figcaption></figure>'
                       for f, c in panels)
        if not have_base:
            figs += '<figure class="placeholder"><div>Untrained model\'s answer<br><em>pending</em></div></figure>'
        cols = [("region_f1", "rooms F1"), ("region_type_acc", "types"), ("region_edge_f1", "connections F1"),
                ("room_f1", "rooms F1"), ("edge_f1", "connections F1"), ("room_miou", "shape IoU"), ("dir_acc", "directions")]
        mt = ("<table class='compact'><thead><tr><th></th><th colspan='3'>Region grade (primary)</th>"
              "<th colspan='4'>One-to-one matching</th><th></th></tr><tr><th></th>" + "".join(f"<th>{c}</th>" for _, c in cols) +
              "<th>rooms (true / answered)</th></tr></thead><tbody>")
        for lab, r in mrow:
            mt += f"<tr><td>{lab}</td>" + "".join(f"<td class='num'>{fmt(r[m], m)}</td>" for m, _ in cols) + \
                  f"<td class='num'>{int(r['n_gt_rooms'])} / {int(r['n_pred_rooms'])}</td></tr>"
        mt += "</tbody></table>"
        wr = ""
        if wrong:
            wr = "<p class='note'>Wrong types (truth → answer, confidence): " + ", ".join(
                f"{a} → {b} ({c:.2f})" if isinstance(c, (int, float)) else f"{a} → {b}" for a, b, c in wrong) + "</p>"
        resp = str(raw.raw_response)
        cut = str(raw.get("finish_reason", "")) == "length"
        bl_gt = open(os.path.join(ROOT, "runs", split, "gt", f"{idx:05d}.bl")).read()
        bl_p = os.path.join(ROOT, "runs", split, f"pred_{slug}", f"{idx:05d}.bl")
        bl_p = open(bl_p).read() if os.path.exists(bl_p) else ""
        if cut:
            answer = (f"<p>The answer ran {int(raw.generation_tokens):,} tokens ({len(resp):,} characters) and never closed its JSON. "
                      f"Its last 600 characters:</p><pre class='raw'>…{esc(resp[-600:])}</pre>"
                      f"<details><summary>Whole raw answer</summary><pre class='raw'>{esc(resp)}</pre></details>")
        else:
            answer = (f"<details><summary>Trained model's answer as buildLang ({int(raw.generation_tokens):,} tokens generated)</summary>"
                      f"<pre>{esc(bl_p)}</pre></details>"
                      f"<details><summary>Trained model's raw JSON answer</summary><pre class='raw'>{esc(resp)}</pre></details>")
        if have_base:
            ob = pd.read_csv(os.path.join(ROOT, "runs", split, f"out_{base}.csv")).set_index("id").loc[idx]
            answer += (f"<details><summary>Untrained model's raw answer ({int(ob.generation_tokens):,} tokens)</summary>"
                       f"<pre class='raw'>{esc(ob.raw_response)}</pre></details>")
        answer += f"<details><summary>Ground truth as buildLang</summary><pre>{esc(bl_gt)}</pre></details>"
        h.append(f"""<article class="example"><h3>{n}. {esc(title)}</h3>
<p class="meta">{'<span class="nh">not held out</span> ' if split == 'val' else '<span class="ho">held out</span> '}{split} image {idx} · {meta['difficulty']} · {meta['render_style']} style · {int(meta['n_rooms'])} rooms · plan {esc(meta['sample_id'])}</p>
<p>{esc(text)}</p><div class="panels">{figs}</div>{mt}{wr}{answer}</article>""")
    h.append("</section>")
    return "\n".join(h)


CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666;
 --grid:#e4e4e4;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--border:#ddd}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
 --surface-2:#232323;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--series-1:#338ced;--series-2:#e76624;
 --series-3:#00a888;--border:#3a3a3a}}
body{margin:0;background:var(--surface-1);color:var(--text-primary);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 24px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:21px;margin:40px 0 10px;padding-top:8px;border-top:1px solid var(--border)}
h3{font-size:16px;margin:22px 0 8px}p,li{max-width:820px}.sub{color:var(--text-secondary);margin:0 0 18px}
.note{color:var(--text-secondary);font-size:13px}nav a{margin-right:14px;color:var(--series-1);text-decoration:none}
.summary{background:var(--surface-2);border-radius:8px;padding:14px 18px;margin:16px 0}
.tiles{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}.tile{flex:1 1 180px;background:var(--surface-2);border-radius:8px;padding:12px 14px}
.tile .big{font-size:26px;font-weight:600}.tile .cap{color:var(--text-secondary);font-size:13px}
table{border-collapse:collapse;margin:10px 0;font-size:13.5px}th,td{padding:5px 10px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--text-secondary)}td.num{text-align:right;font-variant-numeric:tabular-nums}.n{color:var(--text-secondary);font-size:12px}
table.compact{font-size:13px}
.thumbs{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}.thumbs img{width:100%;height:170px;object-fit:contain;border:1px solid var(--border);border-radius:4px;background:#fff}
figure{margin:0}figcaption{font-size:12px;color:var(--text-secondary);text-align:center}
.panels{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin:10px 0}
.panels img{width:100%;border:1px solid var(--border);border-radius:4px;background:#fff}
.placeholder{display:flex;align-items:center;justify-content:center;border:1px dashed var(--border);border-radius:4px;min-height:180px;
 color:var(--text-secondary);text-align:center;font-size:13px}
.pending{border:1px dashed var(--border);border-radius:8px;padding:12px 16px;color:var(--text-secondary)}
.example{margin:26px 0 34px}.meta{color:var(--text-secondary);font-size:13px;margin:-4px 0 6px}
pre{background:var(--surface-2);padding:10px;border-radius:6px;overflow:auto;max-height:340px;font-size:12px}
pre.raw{white-space:pre-wrap;word-break:break-all}details{margin:6px 0}summary{cursor:pointer;color:var(--series-1)}
.chart{width:100%;max-width:700px;display:block;margin:8px 0}.chart.small{max-width:320px}
.chart .grid{stroke:var(--grid);stroke-width:1}.chart .axis{fill:var(--text-secondary);font-size:11px}.chart .lab{fill:var(--text-primary);font-size:12px}
.smallmults{display:flex;flex-wrap:wrap;gap:18px}.smallmult{flex:1 1 300px}.sm-title{font-size:13px;font-weight:600}
.wide .chart.small{max-width:640px}
.legend,.key{font-size:13px;color:var(--text-secondary);margin:6px 0}.legend span,.key span{margin-right:14px;white-space:nowrap}
.legend i,.key i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.key i.dash{background:none;border:2px dashed;width:8px;height:8px}.key{background:var(--surface-2);padding:10px 14px;border-radius:8px;line-height:1.9}
.hbars{max-width:720px;margin:8px 0}.hb-row{display:flex;align-items:center;font-size:13px;padding:2px 0}
.hb-lab{flex:none;color:var(--text-primary)}.hb-track{flex:1;margin:0 8px}.hb-bar{display:block;height:12px;border-radius:0 4px 4px 0}
.hb-val{flex:none;width:60px;text-align:right;color:var(--text-secondary);font-variant-numeric:tabular-nums}
.hb-row:hover,.col:hover{opacity:.8}
.hb-group{display:flex;align-items:center;font-size:13px;padding:3px 0}.hb-stack{flex:1;display:flex;flex-direction:column;gap:2px}
.hb-stack .hb-row{display:flex;align-items:center;padding:0}.hb-stack .hb-bar{height:9px}
#tip{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);font-size:12px;padding:4px 8px;
 border-radius:4px;display:none;z-index:9}
code{font-size:13px}
.nh,.ho{display:inline-block;font-size:11px;padding:0 6px;border-radius:9px;border:1px solid;vertical-align:1px;margin-right:4px}
.nh{border-color:#f18a59;color:#f18a59}.ho{border-color:#0aac23;color:#0aac23}
"""

JS = """
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const t=e.target.closest('[data-tip]');
 if(!t){tip.style.display='none';return}tip.textContent=t.dataset.tip;tip.style.display='block';
 tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';});
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="gpu4b_best")
    ap.add_argument("--base", default="gpu4b_base", help="slug of the untrained run on val (used if graded)")
    a = ap.parse_args()
    os.makedirs(IMG_DIR, exist_ok=True)
    sv = summary_rows("val", a.slug)
    st = summary_rows("test", a.slug)
    av, at = sv[sv.difficulty == "all"].iloc[0], st[st.difficulty == "all"].iloc[0]
    have_base = summary_rows("val", a.base) is not None
    cmp_ = load_compare(a.slug, a.base, "test") or load_compare(a.slug, a.base, "val")
    if cmp_:
        pb = cmp_["lenient"]["pooled"]["b"]
        pb = dict(pb, matched=pb["credited"])
        rf = {r["metric"]: r for r in cmp_["lenient"]["rows"]}
        rf["room_f1"], rf["edge_f1"] = rf["region_f1"], rf["region_edge_f1"]
        rs = {r["metric"]: r for r in cmp_["strict"]["rows"]}
        n = cmp_["strict"]["n_images"]
        where = "the same held-out test images" if cmp_["split"] == "test" else "validation images, not held out for the trained model"
        base_line = (f"<br><strong>Before training</strong> ({where}), even with its formatting mistakes repaired, the same model found only "
                     f"{100 * pb['matched'] / pb['gt_rooms']:.1f}% of rooms "
                     f"(room F1 {rf['room_f1']['mean_b']:.2f} vs. {rf['room_f1']['mean_a']:.2f} after; connection F1 {rf['edge_f1']['mean_b']:.3f} vs. "
                     f"{rf['edge_f1']['mean_a']:.2f}). Graded strictly, only {100 * rs['parse_ok']['mean_b']:.0f}% of its answers were in the required format. "
                     f"The trained model found more rooms on {rf['room_f1']['wins']} of {n} images and fewer on "
                     f"{rf['room_f1']['losses'] or 'none'} ({rf['room_f1']['ties']} the same; paired Wilcoxon, p &lt; 0.001).")
    else:
        base_line = "Baseline (untrained model) results are pending."
    summary = f"""<div class="summary"><strong>In short.</strong> A Qwen3.5-4B vision-language model, fine-tuned for one epoch on
41,450 CubiCasa5K floor-plan images, reads a plan and writes its room graph as JSON. On 150 unseen test plans it finds
{100 * at.region_recall:.0f}% of rooms (F1 {at.region_f1:.2f}) with {100 * at.room_miou:.0f}% mean shape overlap, types {100 * at.region_type_acc:.0f}% correctly,
and recovers {100 * at.region_edge_recall:.0f}% of connections (F1 {at.region_edge_f1:.2f}), under the region grade (section 3), which accepts open-plan
spaces drawn as one room. Under the stricter one-to-one grade: room F1 {at.room_f1:.2f}, connection F1 {at.edge_f1:.2f}. Directions and neighbour order are right 98–99% of the time for
connections it finds. Weak spots: room types on clean (label-free) drawings, with overconfident wrong answers; large plans;
and 3 answers that looped until cut off. {base_line}</div>"""
    body = "\n".join([dataset_section(), training_section(), grading_section(a.slug), results_section(a.slug, a.base), shape_section(a.slug, a.base), direction_section(a.slug), base_section(a.slug, a.base), gpt_section(), hallway_section(), crop_section(),
                      examples_section(a.slug, a.base)])
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Floor plans → semantic graphs: fine-tuned Qwen3.5-4B results</title><style>{CSS}</style></head>
<body class="viz-root"><main>
<h1>Floor plans → semantic floor graphs</h1>
<p class="sub">Fine-tuned Qwen3.5-4B on CubiCasa5K · results of 30 December 2026 · local report, not for distribution</p>
<nav><a href="#data">Data</a><a href="#training">Training</a><a href="#grading">Grading</a><a href="#results">Results</a><a href="#shapes">Room shapes</a><a href="#directions">Directions</a><a href="#baseline">Before vs. after</a><a href="#gpt">GPT-5.5</a><a href="#corridors">Corridors first</a><a href="#crops">Crop test</a><a href="#examples">Examples</a></nav>
{summary}
{body}
<p class="note" style="margin-top:40px">Data: CubiCasa5K, A. Kalervo, J. Ylioinas, M. Häikiö, A. Karhu, J. Kannala,
“CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image Analysis”, SCIA 2019. CC BY-NC 4.0: research use only.
Generated by <code>scripts/make_results_html.py</code>; details in <code>reports/gpu_4b_results.md</code>.</p>
</main><div id="tip"></div><script>{JS}</script></body></html>"""
    with open(OUT_HTML, "w") as fh:
        fh.write(doc)
    print(f"wrote {OUT_HTML} and {len(os.listdir(IMG_DIR))} pictures in {IMG_DIR}")


if __name__ == "__main__":
    main()

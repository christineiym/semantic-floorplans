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
     "same as the original (F1 0.89 / 0.87), but only 1 of the 5 rooms with a known type is typed right, and 3 of "
     "the 4 wrong ones come with confidence 1.0. Without fixtures a kitchen and an entry can look much alike."),
    ("val", 45, "Large plans are hardest",
     "A 23-room original plan with three floors drawn on one sheet. The model ignored the whole top floor "
     "(5 rooms) and garbled the hallway area of the right-hand floor, so room F1 is 0.56 and connection F1 0.14. "
     "Its clean twin scored room F1 0.89 and connection F1 0.77."),
    ("val", 15, "Rooms right, connections wrong",
     "A small clean plan. Four rooms are drawn almost exactly, but the model merged the L-shaped hallway into "
     "the kitchen. Every door opens off that hallway, so once it goes unmatched, no connection can match: "
     "connection F1 is 0. Note that here the model hedged on types, calling every room \u201croom\u201d at confidence 0.3."),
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


def example_figures(split, idx, slug, tag, rooms_df):
    """Overlay of ground truth and of one model's answer, coloured by how they match."""
    gt = load_task(os.path.join(ROOT, "runs", split, "gt", f"{idx:05d}.json"))
    pred = load_task(os.path.join(ROOT, "runs", split, f"pred_{slug}", f"{idx:05d}.json"))
    m = rooms_df[rooms_df.img_index == idx]
    p2g = dict(zip(m.pred_id, m.gt_id))
    g2p = dict(zip(m.gt_id, m.pred_id))
    gtype = dict(zip(m.gt_id, m.gt_type))
    ge, pe = edges_of(gt), edges_of(pred)
    to_gt = lambda k: (p2g.get(k[0]), "exterior") if k[1] == "exterior" else \
        tuple(sorted((p2g.get(k[0]) or "?", p2g.get(k[1]) or "?")))
    pe_mapped = {to_gt(k) for k in pe}
    ge_keys = set(ge)
    # prediction panel
    rs, wrong = {}, []
    for r in pred["rooms"]:
        conf = r.get("type_confidence")
        c = f" {conf:.1f}" if isinstance(conf, (int, float)) else ""
        if r["id"] in p2g:
            gt_t = gtype.get(p2g[r["id"]])
            if gt_t == "unknown":
                rs[r["id"]] = (NEUTRAL, f"{r['type']}{c} (gt unknown)", False)
            elif gt_t == r["type"]:
                rs[r["id"]] = (GOOD, f"✓ {r['type']}{c}", False)
            else:
                rs[r["id"]] = (BAD, f"✗ {r['type']}{c}", False)
                wrong.append((gt_t, r["type"], conf))
        else:
            rs[r["id"]] = (EXTRA, f"+ {r['type']} (extra)", True)
    es = {k: (EDGE_OK if to_gt(k) in ge_keys else BAD) for k in pe}
    fn_p = f"{split}_{idx:05d}_{tag}.jpg"
    draw_panel(os.path.join(ROOT, "runs", split, "images", f"{idx:05d}.png"), pred, rs, es,
               os.path.join(IMG_DIR, fn_p))
    # ground-truth panel (missed rooms / missed connections highlighted)
    rg = {}
    for r in gt["rooms"]:
        if r["id"] in g2p:
            rg[r["id"]] = (NEUTRAL if r["type"] == "unknown" else EDGE_OK, r["type"], False)
        else:
            rg[r["id"]] = (MISSED, f"− {r['type']} (missed)", True)
    eg = {k: (EDGE_OK if k in pe_mapped else BAD) for k in ge}
    fn_g = f"{split}_{idx:05d}_gt_{tag}.jpg"
    draw_panel(os.path.join(ROOT, "runs", split, "images", f"{idx:05d}.png"), gt, rg, eg,
               os.path.join(IMG_DIR, fn_g))
    return fn_g, fn_p, wrong


# ---------------------------------------------------------------- html helpers

def esc(s):
    return html.escape(str(s))


def fmt(v, metric=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if metric in ("type_acc", "parse_ok", "cut_off", "edge_kind_acc", "dir_acc", "order_acc"):
        return f"{100 * v:.0f}%"
    return f"{v:.2f}"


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


def column_chart(bins, height=150, color="var(--series-1)", xlabel=""):
    """Vertical columns (a histogram) as inline SVG with per-column hover tooltips."""
    n, max_v = len(bins), max(v for _, v in bins)
    W, pad_l, pad_b, gap = 640, 36, 34, 2
    bw = (W - pad_l) / n
    out = [f'<svg class="chart" viewBox="0 -12 {W} {height + pad_b + 12}" role="img" aria-label="{esc(xlabel)}">']
    for t in range(0, 5):
        y = height - height * t / 4
        val = max_v * t / 4
        out.append(f'<line x1="{pad_l}" x2="{W}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{pad_l - 6}" y="{y + 4:.1f}" class="axis" text-anchor="end">{val:,.0f}</text>')
    for i, (lab, v) in enumerate(bins):
        h = height * v / max_v if max_v else 0
        x = pad_l + i * bw + gap / 2
        r = min(4, (bw - gap) / 2, h)
        out.append(f'<g class="col" data-tip="{esc(lab)} rooms: {v:,} plans">'
                   f'<rect x="{pad_l + i * bw:.1f}" y="0" width="{bw:.1f}" height="{height}" fill="transparent"/>'
                   f'<path d="M{x:.1f},{height} V{height - h + r:.1f} q0,-{r:.1f} {r:.1f},-{r:.1f} '
                   f'H{x + bw - gap - r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} V{height} Z" fill="{color}"/></g>')
        if i % 5 == 0 or i == n - 1:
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


def grouped_bars(groups, series, values, max_v=1.0, fmtv=lambda v: f"{100 * v:.0f}%"):
    """Small grouped-column chart: groups on x, 2 series. values[(group, series)] -> float."""
    W, H, pad_b, pad_l = 300, 120, 22, 30
    gw = (W - pad_l) / len(groups)
    bw = (gw - 14) / len(series)
    out = [f'<svg class="chart small" viewBox="0 -12 {W} {H + pad_b + 12}" role="img">']
    for t in (0, 0.5, 1.0):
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
    tbl = ('<h3>Held-out scores only (test set, 150 images)</h3>'
           '<p>Neither model was trained on these images or tuned with them, so these are the numbers to quote.</p>'
           + metric_table(cols, METRICS, "Metric (test, held out)") +
           ('<p class="note">The untrained model\'s type, door/open and direction scores come only from the few rooms and connections it matched '
            '(see section 4), so they are not comparable to the trained model\'s. “Format repaired” means two mechanical fixes to the '
            'untrained answers before grading (see section 4).</p>' if bt is not None else '') +
           ('<details><summary>The same table with the untrained model graded strictly (answers exactly as written)</summary>'
            + metric_table([("Untrained (strict)", bst[bst.difficulty == "all"].iloc[0].to_dict()), ("Trained", allt)], METRICS,
                           "Metric (test, held out)") + '</details>' if bst is not None else '') +
           '<details><summary>Trained model on the validation images too (not held out)</summary>'
           + metric_table([("Validation (60, not held out*)", allv), ("Test (150, held out)", allt)], METRICS,
                          "Metric (trained model)") + HELD_NOTE + '</details>')
    charts = []
    for m, name in (("room_f1", "Rooms found (F1)"), ("type_acc", "Room type correct"), ("edge_f1", "Connections (F1)")):
        vals = {(r.difficulty, r.render_style): getattr(r, m) for r in stt.itertuples() if r.difficulty != "all"}
        charts.append(f'<div class="smallmult"><div class="sm-title">{esc(name)}</div>' +
                      grouped_bars(["small", "medium", "large"],
                                   [("original", "var(--series-1)"), ("clean", "var(--series-2)")], vals,
                                   fmtv=(lambda v: f"{100 * v:.0f}%") if m == "type_acc" else (lambda v: f"{v:.1f}"))
                      + "</div>")
    detail = stt[stt.difficulty != "all"][["difficulty", "render_style", "n"] + [m for m, _ in METRICS]]
    dt = "<table><thead><tr><th>Difficulty</th><th>Style</th><th>n</th>" + "".join(f"<th>{esc(n)}</th>" for _, n in METRICS) + "</tr></thead><tbody>"
    for r in detail.itertuples(index=False):
        d = r._asdict()
        dt += f"<tr><td>{d['difficulty']}</td><td>{d['render_style']}</td><td class='num'>{d['n']}</td>" + \
              "".join(f"<td class='num'>{fmt(d[m], m)}</td>" for m, _ in METRICS) + "</tr>"
    dt += "</tbody></table>"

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
    return f"""<section id="results"><h2>3. Results (trained model)</h2>
<p>Rooms are matched to ground truth by polygon overlap (IoU ≥ 0.5); everything else is scored through that matching.
Answers that never finished count as empty. Test scores are close to validation, so the model holds up on plans that played no part in training.</p>
{tbl}
<h3>By plan size and style (test set)</h3>
<div class="legend"><span><i style="background:var(--series-1)"></i>original</span><span><i style="background:var(--series-2)"></i>clean</span></div>
<div class="smallmults">{''.join(charts)}</div>
<details><summary>Full table by difficulty and style (test)</summary>{dt}</details>
<h3>Room types depend on the drawing style</h3>
<p>On original plans the model types {fmt(k[k.render_style == 'original'].ok.mean(), 'type_acc')} of rooms correctly; on clean renders
{fmt(c.ok.mean(), 'type_acc')}. Clean renders have no labels or fixtures, so many rooms are genuinely ambiguous. The bigger
problem is confidence: when wrong, the model still reports about {conf.loc['clean', False]:.2f} (clean) and
{conf.loc['original', False]:.2f} (original), against {conf.loc['clean', True]:.2f}/{conf.loc['original', True]:.2f} when right.
It does not say when it is guessing. Most common clean-style mistakes: {esc(confusions)}.</p>
<table><thead><tr><th>Ground-truth type</th><th>Original: correct (n)</th><th>Clean: correct (n)</th></tr></thead><tbody>{rows}</tbody></table>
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


PCT_METRICS = {"parse_ok", "type_acc", "edge_kind_acc", "dir_acc", "order_acc"}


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


def strata_table(strata):
    rows = "".join(
        f"<tr><td>{s['difficulty']}</td><td>{s['style']}</td><td class='num'>{s['n']}</td>"
        f"<td class='num'>{fmt(s['parse_ok_b'], 'parse_ok')} → {fmt(s['parse_ok_a'], 'parse_ok')}</td>"
        f"<td class='num'>{fmt(s['room_f1_b'])} → {fmt(s['room_f1_a'])}</td>"
        f"<td class='num'>{fmt(s['edge_f1_b'])} → {fmt(s['edge_f1_a'])}</td></tr>"
        for s in sorted(strata, key=lambda s: (["small", "medium", "large"].index(s["difficulty"]), s["style"])))
    return ("<table><thead><tr><th>Difficulty</th><th>Style</th><th>n</th><th>Valid JSON</th><th>Rooms F1</th>"
            f"<th>Connections F1</th></tr></thead><tbody>{rows}</tbody></table>")


def compare_block(cmp_, base):
    """Format-repaired comparison first (the test of understanding), then the strict grade, for one split."""
    split = cmp_["split"]
    nm = SPLIT_NAME[split]
    S, L = cmp_["strict"], cmp_["lenient"]
    sname = {r["metric"]: r for r in S["rows"]}
    lname = {r["metric"]: r for r in L["rows"]}
    vals = {}
    keys = [("parse_ok", "Valid JSON"), ("room_f1", "Rooms F1"), ("type_acc", "Types*"), ("edge_f1", "Conn. F1")]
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
<p class="note">Means over all {L['n_images']} {nm} images, untrained answers format-repaired; *room types are scored only on images where a room
was matched ({lname['type_acc']['n_b']} for the untrained model).</p>
<h3>Paired comparison, {nm} set (format repaired)</h3>
<p>Before grading, the untrained answers get two mechanical repairs: a bare list of rooms is wrapped as <code>{{"rooms": [...]}}</code>, and
polygons written as flat number lists are paired up into points. Nothing else changes, so this measures whether the model understood the plan,
not whether it followed the output format. The trained model's answers need no repair{"" if n_cut_a == 0 else f" ({n_cut_a} were cut off and still score 0)"}.</p>
{compare_table(L['rows'], fmt)}
<h3>By plan size and style, {nm} (format repaired; untrained → trained)</h3>
{strata_table(L['strata'])}
<h3>Strict grading, {nm} set (answers graded exactly as written)</h3>
<p>Only {n_ok} of {nb} untrained answers were well-formed as written; the rest failed on format or never finished:</p>
<table><thead><tr><th>Untrained answer format</th><th>Images</th></tr></thead><tbody>{fmt_rows}</tbody></table>
<p>Graded strictly, the untrained model gives a usable answer {fmt(sname['parse_ok']['mean_b'], 'parse_ok')} of the time (repaired:
{fmt(lname['parse_ok']['mean_b'], 'parse_ok')}), and its room F1 drops from {fmt(lname['room_f1']['mean_b'])} to {fmt(sname['room_f1']['mean_b'])}
({psb['matched']} of {psb['gt_rooms']:,} rooms) and connection F1 from {fmt(lname['edge_f1']['mean_b'])} to {fmt(sname['edge_f1']['mean_b'])}.
Either way the gap to the trained model is almost entirely about reading the plan, not the format.</p>
{compare_table(S['rows'], fmt)}
<details><summary>By plan size and style, {nm} (strict; untrained → trained)</summary>{strata_table(S['strata'])}</details>"""


def base_section(slug, base):
    T = load_compare(slug, base, "test") if base else None
    V = load_compare(slug, base, "val") if base else None
    if T is None and V is None:
        return """<section id="baseline"><h2>4. Before vs. after training</h2>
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
    return f"""<section id="baseline"><h2>4. Before vs. after training</h2>
<p>The same Qwen3.5-4B before fine-tuning, with the same prompt, image size and 6,500-token limit, on the same
{S['n_images']} {SPLIT_NAME[split]} images ({S['n_plans']} plans, each in both styles). <strong>Training made the difference between a model that
cannot do the task and one that mostly can.</strong> Even with its formatting mistakes repaired, the untrained model writes
plausible-looking rooms with sensible types but cannot place them: of {pb['gt_rooms']:,} true rooms it matches {pb['matched']} ({100 * pb['matched'] / pb['gt_rooms']:.1f}%), against
{pa['matched']:,} ({100 * pa['matched'] / pa['gt_rooms']:.0f}%) after training, and {pb['edge_tp']} of its {pb['pred_edges']:,} connections match.{med_txt}</p>
<p class="note">{held}</p>
{compare_block(main, base)}
<details><summary>How the comparison is computed</summary>
<ul>
<li><strong>Paired:</strong> both models answered the same images, so each image gives one difference (trained minus untrained).</li>
<li><strong>Test:</strong> Wilcoxon signed-rank on per-image scores (no normality assumption); exact McNemar test for the yes/no
“valid JSON” outcome. Two-sided. p-values are Holm-corrected across the metrics in each table.</li>
<li><strong>Format repair:</strong> the main tables grade the untrained answers after two mechanical fixes (bare list → wrapped; flat
coordinates → points). The strict tables grade every answer exactly as written; that is the stricter, format-sensitive view.</li>
<li><strong>95% CI:</strong> bootstrap of the mean difference, {main['bootstrap']:,} resamples, resampling <em>plans</em> rather than images,
because each plan appears twice (original and clean) and the two are not independent.</li>
<li><strong>Effect size:</strong> matched-pairs rank-biserial correlation, from −1 (untrained always better) to +1 (trained always better).</li>
<li><strong>Small n:</strong> shape overlap and room types exist only where a room was matched, so they are compared on the few images where
both models matched one; read them as indicative. Direction, door/open and order need matched connections, which the untrained model almost never has.</li>
<li><strong>Held out:</strong> the test images were used for nothing else, for either model. The validation images were not trained on,
but their loss picked the trained model's checkpoint (the final step won, so the choice changed nothing); that comparison is shown separately below.</li>
</ul></details>
{val_part}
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
    h = ['<section id="examples"><h2>5. Examples</h2>',
         '<div class="key"><strong>How to read the pictures.</strong> '
         f'<span><i style="background:{EDGE_OK}"></i>ground truth: room found</span>'
         f'<span><i style="background:{GOOD}"></i>✓ type right</span>'
         f'<span><i style="background:{BAD}"></i>✗ type wrong</span>'
         f'<span><i class="dash" style="border-color:{EXTRA}"></i>+ extra room (no match)</span>'
         f'<span><i class="dash" style="border-color:{MISSED}"></i>− missed room</span>'
         f'<span><i style="background:{NEUTRAL}"></i>ground truth “unknown” (type not scored)</span><br>'
         f'Lines join connected rooms: <b style="color:{EDGE_OK}">blue</b> = matches ground truth, '
         f'<b style="color:{BAD}">red</b> = wrong (answer) or missed (ground truth); solid = door, dashed = open; '
         'a square marks a connection to the outside. Numbers after a type are the model’s confidence.</div>']
    for n, (split, idx, title, text) in enumerate(EXAMPLES, 1):
        meta = items[split].loc[idx]
        g = graded[split].set_index("img_index").loc[idx]
        raw = out_raw[split].loc[idx]
        fn_g, fn_p, wrong = example_figures(split, idx, slug, "trained", rooms[split])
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
                _, fn_b, _ = example_figures(split, idx, f"{base}_lenient", "base", bs["rooms_l"])
                cap = f"Untrained model's answer, format repaired (as written: {cat})"
                mrow.insert(0, ("Untrained (strict)", gb_row))
                mrow.insert(0, ("Untrained (format repaired)", bs["graded_l"].set_index("img_index").loc[idx]))
            else:
                _, fn_b, _ = example_figures(split, idx, base, "base", bs["rooms"])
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
        cols = [("room_f1", "rooms F1"), ("room_miou", "shape IoU"), ("type_acc", "types"), ("edge_f1", "connections F1"),
                ("dir_acc", "directions")]
        mt = "<table class='compact'><thead><tr><th></th>" + "".join(f"<th>{c}</th>" for _, c in cols) + \
             "<th>rooms (true / answered)</th></tr></thead><tbody>"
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
        rf = {r["metric"]: r for r in cmp_["lenient"]["rows"]}
        rs = {r["metric"]: r for r in cmp_["strict"]["rows"]}
        n = cmp_["strict"]["n_images"]
        where = "the same held-out test images" if cmp_["split"] == "test" else "validation images, not held out for the trained model"
        base_line = (f"<br><strong>Before training</strong> ({where}), even with its formatting mistakes repaired, the same model found only "
                     f"{100 * pb['matched'] / pb['gt_rooms']:.1f}% of rooms "
                     f"(room F1 {rf['room_f1']['mean_b']:.2f} vs. {rf['room_f1']['mean_a']:.2f} after; connection F1 {rf['edge_f1']['mean_b']:.3f} vs. "
                     f"{rf['edge_f1']['mean_a']:.2f}). Graded strictly, only {100 * rs['parse_ok']['mean_b']:.0f}% of its answers were in the required format. "
                     f"The trained model found more rooms on {rf['room_f1']['wins']} of {n} images and fewer on none "
                     f"({rf['room_f1']['ties']} ties; paired Wilcoxon, p &lt; 0.001).")
    else:
        base_line = "Baseline (untrained model) results are pending."
    summary = f"""<div class="summary"><strong>In short.</strong> A Qwen3.5-4B vision-language model, fine-tuned for one epoch on
41,450 CubiCasa5K floor-plan images, reads a plan and writes its room graph as JSON. On 150 unseen test plans it finds
{100 * at.room_f1:.0f}% of rooms (F1 {at.room_f1:.2f}) with {100 * at.room_miou:.0f}% mean shape overlap, types {100 * at.type_acc:.0f}% correctly,
and recovers {100 * at.edge_f1:.0f}% of connections (F1 {at.edge_f1:.2f}). Directions and neighbour order are right 98–99% of the time for
connections it finds. Weak spots: room types on clean (label-free) drawings, with overconfident wrong answers; large plans;
and 3 answers that looped until cut off. {base_line}</div>"""
    body = "\n".join([dataset_section(), training_section(), results_section(a.slug, a.base), base_section(a.slug, a.base),
                      examples_section(a.slug, a.base)])
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Floor plans → semantic graphs: fine-tuned Qwen3.5-4B results</title><style>{CSS}</style></head>
<body class="viz-root"><main>
<h1>Floor plans → semantic floor graphs</h1>
<p class="sub">Fine-tuned Qwen3.5-4B on CubiCasa5K · results of 30 December 2026 · local report, not for distribution</p>
<nav><a href="#data">Data</a><a href="#training">Training</a><a href="#results">Results</a><a href="#baseline">Before vs. after</a><a href="#examples">Examples</a></nav>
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

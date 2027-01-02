"""Turn model drafts (from tools/annotator/draft.py) into buildLang text and a local HTML page with Graphviz graphs.

    python scripts/render_drafts.py --folder runs/schools/whole --out reports/schools --title "School plans"

For each image in the folder that has annotations/<name>.draft.json:
  * the model's JSON answer, converted to buildLang (src/floorgraph/buildlang.py);
  * a Graphviz drawing of the room graph: one node per room, laid out by neato starting from the room's position on the plan, moved
    apart only where labels would overlap (neato, overlap=prism); solid line = door, dashed = open, grey box = outside;
  * the plan with the answer's room outlines drawn on top, and the plan with its connections drawn through their walls.
Writes <out>/<title slug>_buildlang.txt (all plans), <out>/<title slug>.html (self-contained) and
<out>/graphs/<title slug>/<name>.{dot,svg}. Needs Graphviz's `neato` on the PATH.
"""
import argparse
import base64
import html
import io
import json
import os
import re
import subprocess
import sys

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
from convert import strip_json  # noqa: E402
from floorgraph.buildlang import task_to_buildlang  # noqa: E402
from floorgraph.grader import validate_task  # noqa: E402

# one colour per room type (fills; text stays dark)
TYPE_COL = {"bathroom": "#a8e0e0", "bedroom": "#b9d7f2", "dining": "#f2d4a8", "elevator": "#c8c8d8", "entry": "#c9e6b8",
            "garage": "#bdbdcc", "hallway": "#e0e0e0", "kitchen": "#f7e08c", "living": "#f4c7a1", "outdoor": "#d4ecc9",
            "room": "#e6d5f0", "stairs": "#d0c4b4", "storage": "#ddd6c8", "utility": "#e8cfc0", "unknown": "#f2f2f2"}
IMG_EXT = (".png", ".jpg", ".jpeg")


def col(t):
    return TYPE_COL.get(str(t), "#eeeeee")


def centroid(poly):
    a = cx = cy = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        c = x0 * y1 - x1 * y0
        a += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    if abs(a) < 1e-9:
        return sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n
    return cx / (3 * a), cy / (3 * a)


DIR_COL = {"N": "#1f5fbf", "E": "#2e7d32", "S": "#b85400", "W": "#7b3fa8"}  # wall direction, for edge-end labels
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E", "NE": "SW", "SW": "NE", "NW": "SE", "SE": "NW"}


def dir_col(d):
    return DIR_COL.get(str(d)[:1], "#555555")


def edges(task):
    """Unique connections: (a, b, kind, dir_a, dir_b); b may be 'exterior'. dir_x = compass direction of the wall
    of room x that carries the link (None if that room doesn't list it)."""
    out, side_dir = {}, {}
    for r in task["rooms"]:
        for s in r.get("sides", []):
            for l in s.get("links", []):
                side_dir.setdefault((r["id"], str(l).lstrip("|")), s.get("dir"))
    for r in task["rooms"]:
        for s in r.get("sides", []):
            for l in s.get("links", []):
                l = str(l)
                kind = "open" if l.startswith("|") else "door"
                b = l.lstrip("|")
                key = frozenset((r["id"], b)) if b != "exterior" else (r["id"], "exterior")
                if key not in out or kind == "door":
                    out[key] = (r["id"], b, kind, side_dir.get((r["id"], b)), side_dir.get((b, r["id"])))
    return list(out.values())


def to_dot(task, W, H, name):
    """Room graph with rooms at their plan positions (inches; neato -n2 keeps them)."""
    scale = 11.0 / max(W, H)  # fit the longer side into ~11 inches
    pos = {r["id"]: centroid(r["polygon"]) for r in task["rooms"]}
    lines = [f'graph "{name}" {{', '  graph [outputorder=edgesfirst, splines=true, overlap=prism, overlap_scaling=-2, sep="+3", bgcolor="white"];',
             '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=8, margin="0.03,0.01", height=0.2, width=0.3, penwidth=0.6];',
             '  edge [color="#555555", penwidth=1.1, fontname="Helvetica", labelfontsize=7, labeldistance=1.1, labelangle=30];',
             # invisible corners: the drawing spans the whole plan, so it lines up with the plan picture
             f'  corner_a [style=invis, shape=point, width=0, pos="0,0!", pin=true];',
             f'  corner_b [style=invis, shape=point, width=0, pos="{W * scale:.2f},{H * scale:.2f}!", pin=true];']
    for r in task["rooms"]:
        x, y = pos[r["id"]]
        px, py = x / 1000 * W * scale * 72, (1000 - y) / 1000 * H * scale * 72
        lines.append(f'  "{r["id"]}" [label="{r["id"]}", fillcolor="{col(r.get("type"))}", pos="{px / 72:.2f},{py / 72:.2f}"];')
    ext = 0
    for a, b, kind, da, db in edges(task):
        style = 'style=dashed' if kind == "open" else 'style=solid'
        # each end is labelled with the direction of the wall it's on, in that room
        ends = ""
        if da:
            ends += f', taillabel="{da}", labelfontcolor="{dir_col(da)}"'
        if b == "exterior":
            ext += 1
            e = f"outside_{ext}"
            x, y = pos[a]
            # place the outside marker just beyond the nearest plan edge
            dx, dy = min((x, -1, 0), (1000 - x, 1, 0), (y, 0, -1), (1000 - y, 0, 1))[1:]
            ox, oy = x + dx * 60, y + dy * 60
            px, py = ox / 1000 * W * scale * 72, (1000 - oy) / 1000 * H * scale * 72
            lines.append(f'  "{e}" [label="outside", shape=box, style="filled", fillcolor="#bbbbbb", fontsize=6, pos="{px / 72:.2f},{py / 72:.2f}"];')
            lines.append(f'  "{a}" -- "{e}" [{style}, color="#888888"{ends}];')
        elif b in pos:
            if db:
                ends += f', headlabel=<<font color="{dir_col(db)}">{db}</font>>'
            facing = da is None or db is None or OPPOSITE.get(da) == db
            colour = "#555555" if facing else "#d62728"
            tip = f"{a} ({da}) – {b} ({db})" + ("" if facing else ": the two walls don't face each other")
            lines.append(f'  "{a}" -- "{b}" [{style}, color="{colour}", tooltip="{tip}"{ends}];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def overlay_svg(img_b64, W, H, task, labels=None):
    """Plan picture with the answer's rooms. With labels (room numbers read off the plan), each number is ringed:
    blue if it named a room, red if it lies in no room of the answer; room ids then show on hover only."""
    polys = []
    for r in task["rooms"]:
        pts = " ".join(f"{p[0] / 1000 * W:.1f},{p[1] / 1000 * H:.1f}" for p in r["polygon"])
        x, y = centroid(r["polygon"])
        polys.append(f'<polygon points="{pts}" fill="{col(r.get("type"))}" fill-opacity="0.45" stroke="#1f3b73" stroke-width="{max(W, H) / 600:.1f}">'
                     f'<title>{html.escape(r["id"])} ({html.escape(str(r.get("type")))})</title></polygon>')
        if not labels:
            polys.append(f'<text x="{x / 1000 * W:.1f}" y="{y / 1000 * H:.1f}" font-size="{max(W, H) / 90:.0f}" text-anchor="middle" '
                         f'font-family="Helvetica" fill="#111" paint-order="stroke" stroke="white" stroke-width="{max(W, H) / 400:.1f}">{html.escape(r["id"])}</text>')
    for l in labels or []:
        c = "#1f6fd1" if l.get("room") else "#d62728"
        tip = f'{l["text"]} → {l["room"]}' if l.get("room") else f'{l["text"]}: in no room of the answer'
        polys.append(f'<circle cx="{l["x"] / 1000 * W:.1f}" cy="{l["y"] / 1000 * H:.1f}" r="{max(W, H) / 75:.1f}" fill="none" '
                     f'stroke="{c}" stroke-width="{max(W, H) / 450:.1f}"><title>{html.escape(tip)}</title></circle>')
    return (f'<svg viewBox="0 0 {W} {H}" class="plan"><image href="data:image/jpeg;base64,{img_b64}" width="{W}" height="{H}"/>'
            + "".join(polys) + "</svg>")


def connections_svg(img_b64, W, H, task):
    """Plan with the answer's connections drawn through their doorways: room centre -> middle of the wall the link is
    on -> middle of the neighbour's wall -> neighbour's centre. Each end is labelled with its wall's direction, just
    inside the room. Solid = door, dashed = open, red = the two walls don't face each other; outside links end in a
    small grey square at the wall."""
    u = max(W, H)
    def P(p):
        return p[0] / 1000 * W, p[1] / 1000 * H
    by = {r["id"]: r for r in task["rooms"]}
    cen = {r["id"]: P(centroid(r["polygon"])) for r in task["rooms"]}
    wall = {}  # (room, neighbour) -> (x, y) middle of the wall carrying the link
    for r in task["rooms"]:
        pts = [P(p) for p in r["polygon"]]
        for i, sd in enumerate(r.get("sides", [])):
            a, b = pts[i % len(pts)], pts[(i + 1) % len(pts)]
            for l in sd.get("links", []):
                wall.setdefault((r["id"], str(l).lstrip("|")), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    out = [f'<svg viewBox="0 0 {W} {H}" class="plan"><image href="data:image/jpeg;base64,{img_b64}" width="{W}" height="{H}" opacity="0.55"/>']
    for r in task["rooms"]:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (P(p) for p in r["polygon"]))
        out.append(f'<polygon points="{pts}" fill="none" stroke="#1f3b73" stroke-opacity="0.45" stroke-width="{u / 900:.1f}"/>')
    labels, dots = [], []
    def lab(x, y, d):
        labels.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{u / 80:.0f}" font-weight="bold" text-anchor="middle" dominant-baseline="central" '
                      f'font-family="Helvetica" fill="{dir_col(d)}" paint-order="stroke" stroke="white" stroke-width="{u / 350:.1f}">{html.escape(str(d))}</text>')
    def toward(p, q, f):
        return p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f
    for a, b, kind, da, db in edges(task):
        if a not in cen or (b != "exterior" and b not in cen):
            continue
        dash = f' stroke-dasharray="{u / 150:.1f} {u / 250:.1f}"' if kind == "open" else ""
        wa = wall.get((a, b), cen[a])
        if b == "exterior":
            out.append(f'<polyline points="{cen[a][0]:.1f},{cen[a][1]:.1f} {wa[0]:.1f},{wa[1]:.1f}" fill="none" stroke="#777" '
                       f'stroke-width="{u / 400:.1f}"{dash}><title>{html.escape(a)} ({da}) – outside</title></polyline>')
            s_ = u / 110
            dots.append(f'<rect x="{wa[0] - s_ / 2:.1f}" y="{wa[1] - s_ / 2:.1f}" width="{s_:.1f}" height="{s_:.1f}" fill="#999" stroke="white" stroke-width="{u / 800:.1f}"/>')
            if da:
                lab(*toward(wa, cen[a], 0.25), da)
            continue
        wb = wall.get((b, a), wa)
        facing = da is None or db is None or OPPOSITE.get(da) == db
        c = "#333333" if facing else "#d62728"
        tip = f"{a} ({da}) – {b} ({db})" + ("" if facing else ": the two walls don't face each other")
        out.append(f'<polyline points="{cen[a][0]:.1f},{cen[a][1]:.1f} {wa[0]:.1f},{wa[1]:.1f} {wb[0]:.1f},{wb[1]:.1f} {cen[b][0]:.1f},{cen[b][1]:.1f}" '
                   f'fill="none" stroke="{c}" stroke-width="{u / 400:.1f}" stroke-linejoin="round"{dash}><title>{html.escape(tip)}</title></polyline>')
        mid = ((wa[0] + wb[0]) / 2, (wa[1] + wb[1]) / 2)
        dots.append(f'<circle cx="{mid[0]:.1f}" cy="{mid[1]:.1f}" r="{u / 260:.1f}" fill="{c}" stroke="white" stroke-width="{u / 900:.1f}"><title>{html.escape(tip)}</title></circle>')
        if da:
            lab(*toward(wa, cen[a], 0.3), da)
        if db:
            lab(*toward(wb, cen[b], 0.3), db)
    return "".join(out + dots + labels) + "</svg>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "drafts"))
    ap.add_argument("--title", default="Model drafts")
    ap.add_argument("--note", default="One whole plan per image, shrunk to 1,024 px.", help="what these drafts are (shown at the top)")
    ap.add_argument("--sources", default=None, help="optional JSON: image stem -> original file name")
    a = ap.parse_args()
    slug = re.sub(r"[^a-z0-9]+", "_", a.title.lower()).strip("_")
    gdir = os.path.join(a.out, "graphs", slug)
    os.makedirs(gdir, exist_ok=True)
    sources = json.load(open(a.sources)) if a.sources else {}
    names = sorted(f for f in os.listdir(a.folder) if f.lower().endswith(IMG_EXT))
    txt, cards, toc = [], [], []
    for n in names:
        stem = os.path.splitext(n)[0]
        dp = os.path.join(a.folder, "annotations", stem + ".draft.json")
        if not os.path.exists(dp):
            continue
        d = json.load(open(dp))
        task = d.get("task") or (strip_json(d.get("raw", "")) if d.get("finish_reason") != "length" else None) or {"rooms": []}
        task, dropped = validate_task(task)
        im = Image.open(os.path.join(a.folder, n)).convert("RGB")
        W, H = im.size
        cut = d.get("finish_reason") == "length"
        es = edges(task)
        n_door = sum(e[2] == "door" for e in es)
        n_open = len(es) - n_door
        n_ext = sum(e[1] == "exterior" for e in es)
        types = {}
        for r in task["rooms"]:
            types[r.get("type")] = types.get(r.get("type"), 0) + 1
        src = sources.get(stem, n)
        bl = task_to_buildlang(task, building=stem) if task["rooms"] else "// no usable answer\n"
        head = (f"// {stem}  (source image: {src})\n// model: {d.get('model')}  ·  {len(task['rooms'])} rooms, {len(es)} connections "
                f"({n_door} door, {n_open} open; {n_ext} to the outside)  ·  {d.get('generation_tokens')} tokens, {d.get('seconds')} s"
                + ("  ·  CUT OFF: the answer hit the token limit, nothing usable" if cut else "") + "\n")
        graph_svg = ""
        if task["rooms"]:
            dot = to_dot(task, W, H, stem)
            dpath = os.path.join(gdir, stem + ".dot")
            open(dpath, "w").write(dot)
            svg = subprocess.run(["neato", "-Tsvg", dpath], capture_output=True, text=True, check=True).stdout
            open(os.path.join(gdir, stem + ".svg"), "w").write(svg)
            graph_svg = svg[svg.index("<svg"):]
        small = im.copy()
        small.thumbnail((1400, 1400))
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode()
        stats = (f"{len(task['rooms'])} rooms · {len(es)} connections ({n_door} door, {n_open} open; {n_ext} to the outside) · "
                 f"{d.get('generation_tokens')} tokens in {d.get('seconds')} s")
        warn = ('<p class="warn">The answer hit the 6,500-token limit before closing its JSON, so there is nothing to show. '
                'The plan is probably too large for one answer; cutting it into pieces would help.</p>' if cut else "")
        if d.get("tiles"):
            parts = [f"{html.escape(t['tile'].split('__')[-1].rsplit('.', 1)[0])}: " + ("cut off" if t["cut_off"] else f"{t['rooms']} rooms")
                     for t in d["tiles"]]
            stats += " · tiles: " + "; ".join(parts)
            head = head.rstrip("\n") + f"  ·  tiles: {'; '.join(p_.replace('&amp;', '&') for p_ in parts)}\n"
        labs_html = ""
        if d.get("labels") is not None:
            L = d["labels"]
            named = sum(1 for r in task["rooms"] if not re.search(r"_nolabel_\d+$", r["id"]))
            orphan = sorted(l["text"] for l in L if not l.get("room"))
            labs_html = (f'<p class="meta">Room numbers (Tesseract): {len(L)} read; {named} of {len(task["rooms"])} rooms named after the number '
                         f'inside them. <span style="color:#1f6fd1">Blue ring</span>: named a room. <span style="color:#d62728">Red ring</span>: '
                         f'in no room of the answer ({len(orphan)}; usually rooms the model missed): {html.escape(", ".join(orphan)) or "none"}.</p>')
            head += (f"// room numbers (Tesseract): {len(L)} read, {named} of {len(task['rooms'])} rooms named; "
                     f"numbers in no room of the answer: {', '.join(orphan) or 'none'}\n")
        txt.append(head + bl)
        tlist = ", ".join(f"{html.escape(str(t))} {c}" for t, c in sorted(types.items(), key=lambda x: -x[1]))
        toc.append(f'<a href="#{stem}">{html.escape(stem)}</a>')
        cards.append(f"""<section id="{stem}"><h2>{html.escape(stem)}</h2>
<p class="meta">Source: <code>{html.escape(src)}</code> · {stats}{' · <strong>cut off</strong>' if cut else ''}</p>{warn}
<p class="meta">Room types: {tlist or '–'}</p>{labs_html}
<div class="grid"><figure><figcaption>Plan with the model's rooms</figcaption>{overlay_svg(b64, small.width, small.height, task, d.get("labels"))}</figure>
<figure><figcaption>Room graph (Graphviz, laid out starting from the rooms' plan positions). Solid = door, dashed = open, grey box = outside.
Each end of a connection is labelled with the direction of the wall it's on, in that room
(<span style="color:#1f5fbf">N</span> <span style="color:#2e7d32">E</span> <span style="color:#b85400">S</span> <span style="color:#7b3fa8">W</span>);
<span style="color:#d62728">red</span> = the two walls don't face each other</figcaption>{graph_svg or '<p class="meta">no graph</p>'}</figure></div>
{'' if not task["rooms"] else f"""<figure class="wide"><figcaption>Connections on the plan: each line runs from a room's centre through the middle of the wall the model put the link on
(dot = the doorway, between the two rooms' walls) to the neighbour's centre. Solid = door, dashed = open, grey square = door to the outside.
Letters = the direction of that wall, in each room (<span style="color:#1f5fbf">N</span> <span style="color:#2e7d32">E</span> <span style="color:#b85400">S</span>
<span style="color:#7b3fa8">W</span>); <span style="color:#d62728">red</span> = the two walls don't face each other. The model gives the wall, not the
door's position along it, so the dot marks the middle of the wall, not the actual door.</figcaption>{connections_svg(b64, small.width, small.height, task)}</figure>"""}
<details><summary>buildLang</summary><pre>{html.escape(bl)}</pre></details>
<details><summary>Raw JSON answer</summary><pre>{html.escape(d.get('raw', '') or '')}</pre></details></section>""")
    with open(os.path.join(a.out, f"{slug}_buildlang.txt"), "w") as fh:
        fh.write("\n\n".join(txt))
    legend = "".join(f'<span><i style="background:{c}"></i>{t}</span>' for t, c in TYPE_COL.items())
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(a.title)}</title><style>
body{{font-family:-apple-system,Helvetica,sans-serif;margin:24px auto;max-width:1500px;padding:0 20px;color:#222}}
h1{{margin-bottom:4px}} h2{{margin-top:36px;border-top:1px solid #ddd;padding-top:16px}}
.meta{{color:#555;font-size:14px;margin:4px 0}} .warn{{background:#fff3cd;padding:8px 12px;border-radius:6px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}} figure{{margin:0}} figure.wide{{margin-top:16px}}
figcaption{{font-size:13px;color:#555;margin-bottom:4px}} svg{{width:100%;height:auto;border:1px solid #eee;border-radius:6px}}
pre{{background:#f6f6f6;padding:12px;border-radius:6px;font-size:12px;max-height:600px;overflow:auto}}
nav a{{margin-right:14px}} .legend span{{margin-right:12px;font-size:13px;white-space:nowrap}}
.legend i{{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:4px;vertical-align:-1px;border:1px solid #aaa}}
</style></head><body><h1>{html.escape(a.title)}</h1>
<p class="meta">Answers of the fine-tuned Qwen3.5-4B (4-bit-matched merge, MLX, on the Mac). {html.escape(a.note)}
The model writes JSON; it is shown here converted to buildLang, as a Graphviz room graph and as outlines on the plan.
Nothing here has been checked by hand. Local page, not for distribution.</p>
<p class="legend">{legend}</p><nav>{''.join(toc)}</nav>{''.join(cards)}
<p class="meta" style="margin-top:40px">Made by <code>scripts/render_drafts.py</code>. buildLang text for all plans: <code>{slug}_buildlang.txt</code>.</p></body></html>"""
    with open(os.path.join(a.out, f"{slug}.html"), "w") as fh:
        fh.write(doc)
    print(f"wrote {os.path.join(a.out, slug + '.html')} and {slug}_buildlang.txt ({len(cards)} plans)")


if __name__ == "__main__":
    main()

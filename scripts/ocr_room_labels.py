"""Read room numbers off plan images with Tesseract and name the model's rooms after them, by position.

    python scripts/ocr_room_labels.py --drafts runs/schools/stitched --out runs/schools/labelled

For each plan image with annotations/<plan>.draft.json:
  1. Tesseract reads the image in several passes (2x and 3x enlarged; sparse-text modes 11 and 12; as is and
     binarized), because each pass catches a different subset of the small labels.
  2. Reads that look like room numbers are kept: 2-4 digits with an optional prefix of up to 3 letters, a letter suffix
     or a ".1" part (014, 007A, 3100.1, FB-002). A leading "O" is read as "0". Only the plan's usual digit count is kept
     (e.g. 3 digits on "014"-style plans), which drops fragments ("17" from "3117") and 5-digit area totals.
  3. Reads at the same spot (within 1.2% of the image's long side) are one label; its text is the most frequent read
     (ties: highest confidence).
  4. Each label goes to the model's room whose outline contains the label's centre. A room with one label is named
     <type>_<number> (room_014); with several, all are kept (room_014_016: the model merged those rooms). A label in no
     room is listed as unassigned: usually a room the model missed. If two rooms get the same number, they get a/b.
Writes <out>/<plan>.png and <out>/annotations/<plan>.draft.json (renamed rooms, plus "labels": every label with its
position and room), and <out>/ocr/<plan>.json (the raw reads, reused on re-runs; --redo-ocr to read again).
Vertical labels are sometimes read (Tesseract finds some rotated text), often missed.
"""
import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict

import pandas as pd
from PIL import Image, ImageOps
from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools", "annotator"))
from convert import strip_json  # noqa: E402
from floorgraph.grader import validate_task  # noqa: E402

PAT = re.compile(r"^(?P<pre>[A-Z]{1,3}-?)?(?P<num>\d{2,4})(?P<suf>[A-Z]?)(?P<dec>\.\d{1,2})?$")
PASSES = [(2, 11, False), (2, 12, False), (3, 11, False), (3, 12, False), (3, 11, True), (3, 12, True)]
NEAR = 0.012


def clean(t):
    t = re.sub(r"[^\w.\-]", "", str(t).strip()).upper().strip(".-")
    if re.match(r"^O\d", t):
        t = "0" + t[1:]
    return t


def read_all(path):
    """All Tesseract word reads over the passes: list of (text, x, y, conf) in original-image pixels."""
    im = Image.open(path).convert("L")
    reads = []
    with tempfile.TemporaryDirectory() as tmp:
        for scale, psm, binar in PASSES:
            big = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
            if binar:
                big = ImageOps.autocontrast(big).point(lambda v: 255 if v > 150 else 0)
            p = os.path.join(tmp, "in.png")
            big.save(p)
            out = subprocess.run(["tesseract", p, "stdout", "--psm", str(psm), "tsv"], capture_output=True, text=True).stdout
            df = pd.read_csv(io.StringIO(out), sep="\t", quoting=3, dtype={"text": str})
            df = df[(df.conf > 0) & df.text.notna()]
            for _, r in df.iterrows():
                reads.append((clean(r.text), (r.left + r.width / 2) / scale, (r.top + r.height / 2) / scale, float(r.conf)))
    return reads


def labels_from_reads(reads, W, H):
    cand = [(t, x, y, c) for t, x, y, c in reads if PAT.match(t)]
    if not cand:
        return []
    ndig = Counter(len(PAT.match(t).group("num")) for t, *_ in cand).most_common(1)[0][0]
    cand = [r for r in cand if len(PAT.match(r[0]).group("num")) == ndig]
    near = NEAR * max(W, H)
    groups = []  # each: list of reads
    for r in sorted(cand, key=lambda r: -r[3]):
        for g in groups:
            gx = sum(q[1] for q in g) / len(g)
            gy = sum(q[2] for q in g) / len(g)
            if abs(r[1] - gx) <= near and abs(r[2] - gy) <= near:
                g.append(r)
                break
        else:
            groups.append([r])
    labels = []
    for g in groups:
        cnt = Counter(q[0] for q in g)
        best = max(cnt, key=lambda t: (cnt[t], max(q[3] for q in g if q[0] == t)))
        pts = [q for q in g if q[0] == best]
        labels.append({"text": best, "x": sum(q[1] for q in pts) / len(pts), "y": sum(q[2] for q in pts) / len(pts),
                       "reads": len(g), "agree": cnt[best], "conf": round(max(q[3] for q in pts), 1)})
    return labels


def rename(task, labels, W, H):
    polys = {}
    for r in task["rooms"]:
        try:
            P = Polygon([(p[0] / 1000 * W, p[1] / 1000 * H) for p in r["polygon"]]).buffer(0)
        except Exception:
            continue
        if P.area > 0:
            polys[r["id"]] = P
    per_room = defaultdict(list)
    for lab in labels:
        pt = Point(lab["x"], lab["y"])
        inside = [rid for rid, P in polys.items() if P.contains(pt)]
        # smallest containing room wins (a big room drawn around a small one)
        rid = min(inside, key=lambda i: polys[i].area) if inside else None
        lab["room"] = rid
        if rid:
            per_room[rid].append(lab)
    new_id, used = {}, Counter()
    for r in task["rooms"]:
        labs = sorted(per_room.get(r["id"], []), key=lambda l: (l["y"], l["x"]))
        if labs:
            base = f"{r.get('type') or 'room'}_" + "_".join(re.sub(r"[^A-Za-z0-9.]", "_", l["text"]) for l in labs[:3])
            base += "_etc" if len(labs) > 3 else ""
        else:
            base = f"{r.get('type') or 'room'}_nolabel"
        used[base] += 1
        new_id[r["id"]] = (base, used[base])
    total = Counter(b for b, _ in new_id.values())
    final = {}
    for old, (base, k) in new_id.items():
        if base.endswith("_nolabel"):
            final[old] = f"{base}_{k}"
        else:
            final[old] = base if total[base] == 1 else f"{base}{'abcdefghijklmnopqrstuvwxyz'[k - 1] if k <= 26 else k}"
    out = {"rooms": []}
    for r in task["rooms"]:
        sides = []
        for s in r.get("sides", []):
            links = []
            for l in s.get("links", []):
                bar = "|" if str(l).startswith("|") else ""
                t = str(l).lstrip("|")
                links.append(bar + final.get(t, t))
            sides.append(dict(s, links=links))
        out["rooms"].append(dict(r, id=final[r["id"]], sides=sides, labels=[l["text"] for l in per_room.get(r["id"], [])]))
    for lab in labels:
        lab["room"] = final.get(lab["room"]) if lab["room"] else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts", required=True, help="folder with plan images and annotations/<plan>.draft.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--redo-ocr", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "annotations"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "ocr"), exist_ok=True)
    for n in sorted(f for f in os.listdir(a.drafts) if f.lower().endswith(".png")):
        plan = os.path.splitext(n)[0]
        dp = os.path.join(a.drafts, "annotations", plan + ".draft.json")
        if not os.path.exists(dp):
            continue
        img = os.path.join(a.drafts, n)
        W, H = Image.open(img).size
        cache = os.path.join(a.out, "ocr", plan + ".json")
        if os.path.exists(cache) and not a.redo_ocr:
            reads = [tuple(r) for r in json.load(open(cache))]
        else:
            reads = read_all(img)
            json.dump(reads, open(cache, "w"))
        labels = labels_from_reads(reads, W, H)
        d = json.load(open(dp))
        task = d.get("task") or (strip_json(d.get("raw", "")) if d.get("finish_reason") != "length" else None) or {"rooms": []}
        task, _ = validate_task(task)
        named = rename(task, labels, W, H)
        for lab in labels:  # positions as 0..1000 of the plan, like the rooms
            lab["x"], lab["y"] = round(lab["x"] / W * 1000, 1), round(lab["y"] / H * 1000, 1)
        shutil.copy(img, os.path.join(a.out, n))
        out = dict(d, task=named, raw=json.dumps(named), labels=labels,
                   model=(d.get("model") or "") + " · room numbers by Tesseract")
        json.dump(out, open(os.path.join(a.out, "annotations", plan + ".draft.json"), "w"), indent=1)
        nr = len(named["rooms"])
        lab_rooms = sum(bool(r["labels"]) for r in named["rooms"])
        multi = sum(len(r["labels"]) > 1 for r in named["rooms"])
        un = sum(l["room"] is None for l in labels)
        print(f"{plan}: {len(labels)} room numbers read; {lab_rooms}/{nr} rooms named ({multi} with several numbers); "
              f"{un} numbers in no room")


if __name__ == "__main__":
    main()

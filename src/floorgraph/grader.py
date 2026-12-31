"""
sightline Grader for the floorplan -> semantic graph task.

Two gradings are written side by side:

- Region grade (primary; region_* columns, see floorgraph/regions.py): rooms are grouped by location, so an
  answer that draws two open-plan rooms as one (or one as two) keeps the credit of everything else it got right.
- One-to-one grade (the columns below): rooms are matched to ground truth by polygon IoU (Hungarian,
  IoU >= threshold), so the model is free to name rooms however it likes, and everything downstream is scored
  through that matching. Shape overlap, door/open, direction and order come only from this grade.

Per image:
  parse_ok                     response contained a usable {"rooms": [...]} object
  room_precision/recall/f1     matched rooms
  room_miou                    mean IoU over matched rooms
  type_acc                     node type correct, over matched rooms whose ground-truth type is
                               known (rooms that are "unknown" in ground truth are skipped)
  type_brier                   calibration of type_confidence on those rooms: mean of
                               (confidence - correct)^2; 0 is perfect, always-0.5 scores 0.25
  type_conf_mean               mean type_confidence on those rooms
  type_conf_coverage           share of predicted rooms that gave a usable type_confidence
  edge_precision/recall/f1     connections between matched rooms (and the exterior),
                               ignoring door/open; multi-door pairs count each door
  edge_kind_acc                door vs. open correct, over matched connections
  dir_acc / dir_acc_45         side direction of a matched connection, exact / within 45 degrees
  order_acc                    cyclic order of neighbors around each room, as the share of
                               neighbor triples whose clockwise order agrees with ground truth
  side_count_abs_err           |#sides predicted - #sides true| over matched rooms
  link_symmetry                share of predicted room-room links listed from both rooms

Cut-off answers (generation stopped before the JSON closed: finish_reason "length" when the output
CSV has that column, else an unbalanced top-level {...}) get no credit: they are graded as an empty
answer, flagged in the `cut_off` column, counted in the summary's `cut_off` rate, and written in full
to a separate CSV (`cutoff_csv`) for inspection. No partial salvage.

A connection is listed on both rooms it joins; the edge count for a pair is the
larger of the two rooms' mention counts, so listing it once is not penalized.
Direction and order are scored only for neighbors that appear exactly once around
the room in both prediction and ground truth (a pair with two doors is skipped).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from sightline.graders import Grader

from floorgraph.schema import DIRECTIONS, EXTERIOR, UNKNOWN_TYPE
from floorgraph.topology import compass_diff

METRICS = ["parse_ok", "room_precision", "room_recall", "room_f1", "room_miou", "type_acc",
           "type_brier", "type_conf_mean", "type_conf_coverage",
           "edge_precision", "edge_recall", "edge_f1", "edge_kind_acc", "dir_acc", "dir_acc_45",
           "order_acc", "side_count_abs_err", "link_symmetry"]


# ---------------- parsing / validation ----------------
def is_cut_off(raw: str, finish_reason=None) -> bool:
    """True if the answer was cut off mid-JSON: the generator reported finish_reason 'length', or the
    first '{' opens an object that is never closed (string-aware bracket count)."""
    if isinstance(finish_reason, str) and finish_reason.strip().lower() == "length":
        return True
    start = raw.find("{")
    if start < 0:
        return False  # no JSON at all: a different failure, graded as unparseable
    depth, in_str, esc = 0, False, False
    for ch in raw[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return False
    return True


def validate_task(obj) -> tuple[dict, int]:
    """Keep well-formed rooms; return (task, n_dropped)."""
    rooms_in = obj.get("rooms") if isinstance(obj, dict) else None
    if not isinstance(rooms_in, list):
        return {"rooms": []}, 0
    rooms, dropped, seen = [], 0, set()
    for r in rooms_in:
        try:
            rid = str(r["id"])
            poly = [[float(p[0]), float(p[1])] for p in r["polygon"]]
            if len(poly) < 3 or rid in seen or rid == EXTERIOR:
                raise ValueError
            sides = []
            for s in r.get("sides", []) or []:
                d = str(s.get("dir", "")).upper()
                links = [str(l).strip() for l in (s.get("links") or []) if str(l).strip()]
                sides.append({"dir": d if d in DIRECTIONS else None, "links": links})
            rooms.append({"id": rid, "type": str(r.get("type", "")).lower(), "polygon": poly, "sides": sides,
                          "type_confidence": _confidence(r.get("type_confidence"))})
            seen.add(rid)
        except Exception:
            dropped += 1
    return {"rooms": rooms}, dropped


def _confidence(v):
    """A confidence in [0, 1], or None if missing or out of range. No rescaling of percentages:
    the prompt asks for 0..1, and type_conf_coverage shows models that ignore that."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if 0.0 <= v <= 1.0 else None


def _poly(pts):
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    return p


# ---------------- structure helpers ----------------
def _link_target(l: str) -> tuple[str, str]:
    return (l[1:], "open") if l.startswith("|") else (l, "door")


def _mentions(task) -> dict:
    """room -> Counter[(neighbor, kind)] of mentions on its sides."""
    out = {}
    for r in task["rooms"]:
        c = Counter()
        for s in r["sides"]:
            for l in s["links"]:
                c[_link_target(l)] += 1
        out[r["id"]] = c
    return out


def _edges(task, rename=lambda x: x) -> Counter:
    """Counter[(frozenset pair, kind)] -> count, using max(mentions from each side). Ids mapped through rename."""
    ment = _mentions(task)
    pair_kind = defaultdict(lambda: [0, 0])  # (pair, kind) -> [count from lower id, count from higher id]
    for rid, c in ment.items():
        for (nb, kind), k in c.items():
            a, b = rename(rid), rename(nb)
            if a is None or b is None or a == b:
                continue
            key = (frozenset((a, b)), kind)
            slot = 0 if (b == EXTERIOR or str(a) < str(b)) else 1
            pair_kind[key][slot] += k
    return Counter({key: max(v) for key, v in pair_kind.items()})


def _sequence(room) -> list[tuple[str, str]]:
    """Neighbors in clockwise order with their side direction."""
    seq = []
    for s in room["sides"]:
        for l in s["links"]:
            seq.append((_link_target(l)[0], s["dir"]))
    return seq


def _cyclic(a, b, c) -> bool:
    return (a < b < c) or (b < c < a) or (c < a < b)


# ---------------- grading ----------------
def match_rooms(pred: dict, gt: dict, iou_threshold: float = 0.5) -> tuple[dict, dict]:
    """Hungarian matching on polygon IoU. Returns ({pred id: gt id}, {pred id: IoU})."""
    G, P = gt["rooms"], pred["rooms"]
    match, iou_of = {}, {}
    if not (G and P):
        return match, iou_of
    gpolys = [_poly(r["polygon"]) for r in G]
    ppolys = [_poly(r["polygon"]) for r in P]
    M = np.zeros((len(P), len(G)))
    for i, pp in enumerate(ppolys):
        for j, gp in enumerate(gpolys):
            if pp.is_empty or gp.is_empty or not pp.intersects(gp):
                continue
            inter = pp.intersection(gp).area
            M[i, j] = inter / (pp.area + gp.area - inter + 1e-9)
    ri, ci = linear_sum_assignment(-M)
    for i, j in zip(ri, ci):
        if M[i, j] >= iou_threshold:
            match[P[i]["id"]] = G[j]["id"]
            iou_of[P[i]["id"]] = float(M[i, j])
    return match, iou_of


def room_records(pred: dict, gt: dict, iou_threshold: float = 0.5) -> list[dict]:
    """One record per matched room: ground-truth id and type, the model's visual type and its
    confidence, and the IoU. For rooms that are "unknown" in ground truth this is the model's
    visual identification of the space, which type_acc cannot score."""
    match, iou_of = match_rooms(pred, gt, iou_threshold)
    gby = {r["id"]: r for r in gt["rooms"]}
    pby = {r["id"]: r for r in pred["rooms"]}
    return [{"gt_id": g, "gt_type": gby[g].get("type", ""), "pred_id": p, "pred_type": pby[p]["type"],
             "type_confidence": pby[p].get("type_confidence"), "iou": round(iou_of[p], 4)}
            for p, g in match.items()]


def grade_pair(pred: dict, gt: dict, iou_threshold: float = 0.5) -> dict:
    m = {k: np.nan for k in METRICS}
    m.update(parse_ok=float(len(pred["rooms"]) > 0), n_gt_rooms=len(gt["rooms"]), n_pred_rooms=len(pred["rooms"]))
    G, P = gt["rooms"], pred["rooms"]
    match, iou_of = match_rooms(pred, gt, iou_threshold)
    ious = list(iou_of.values())
    tp = len(match)
    m["room_precision"] = tp / len(P) if P else 0.0
    m["room_recall"] = tp / len(G) if G else np.nan
    pr, rc = m["room_precision"], m["room_recall"]
    m["room_f1"] = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
    m["room_miou"] = float(np.mean(ious)) if ious else np.nan
    gby = {r["id"]: r for r in G}
    pby = {r["id"]: r for r in P}
    if P:
        m["type_conf_coverage"] = float(np.mean([r.get("type_confidence") is not None for r in P]))
    known = [(p, g) for p, g in match.items() if gby[g].get("type") != UNKNOWN_TYPE]
    if known:
        correct = [float(pby[p]["type"] == gby[g]["type"]) for p, g in known]
        m["type_acc"] = float(np.mean(correct))
        conf = [(pby[p].get("type_confidence"), ok) for (p, _), ok in zip(known, correct)]
        conf = [(c, ok) for c, ok in conf if c is not None]
        if conf:
            m["type_brier"] = float(np.mean([(c - ok) ** 2 for c, ok in conf]))
            m["type_conf_mean"] = float(np.mean([c for c, _ in conf]))
    m["n_unknown_matched"] = len(match) - len(known)
    if match:
        m["side_count_abs_err"] = float(np.mean([abs(len(pby[p]["sides"]) - len(gby[g]["sides"]))
                                                 for p, g in match.items()]))

    # edges
    rename = lambda x: EXTERIOR if x == EXTERIOR else match.get(x)
    ge, pe = _edges(gt), _edges(pred, rename)
    unmapped = _edges(pred, lambda x: x)
    n_pred_edges = sum(unmapped.values())
    g_pairs, p_pairs = Counter(), Counter()
    for (pair, kind), k in ge.items():
        g_pairs[pair] += k
    for (pair, kind), k in pe.items():
        p_pairs[pair] += k
    etp = sum(min(k, p_pairs[pair]) for pair, k in g_pairs.items())
    n_gt_edges = sum(g_pairs.values())
    m["edge_precision"] = etp / n_pred_edges if n_pred_edges else (np.nan if n_gt_edges == 0 else 0.0)
    m["edge_recall"] = etp / n_gt_edges if n_gt_edges else np.nan
    ep, er = m["edge_precision"], m["edge_recall"]
    if not (np.isnan(ep) or np.isnan(er)):
        m["edge_f1"] = 2 * ep * er / (ep + er) if (ep + er) > 0 else 0.0
    if etp:
        kind_ok = sum(min(k, pe[key]) for key, k in ge.items())
        m["edge_kind_acc"] = kind_ok / etp
    m.update(n_gt_edges=n_gt_edges, n_pred_edges=n_pred_edges, n_edge_tp=etp)

    # symmetry of predicted room-room links
    pm = _mentions(pred)
    sym_total = sym_ok = 0
    for rid, c in pm.items():
        for (nb, kind) in c:
            if nb == EXTERIOR or nb not in pm:
                continue
            sym_total += 1
            sym_ok += any(n2 == rid for (n2, _) in pm[nb])
    if sym_total:
        m["link_symmetry"] = sym_ok / sym_total

    # direction + cyclic order around matched rooms
    d_tot = d_ok = d_ok45 = 0
    o_tot = o_ok = 0
    for pid, gid in match.items():
        gseq = _sequence(gby[gid])
        pseq = [(rename(n), d) for n, d in _sequence(pby[pid])]
        gcount = Counter(n for n, _ in gseq)
        pcount = Counter(n for n, _ in pseq if n is not None)
        common = [n for n in gcount if gcount[n] == 1 and pcount.get(n) == 1]
        gpos = {n: i for i, (n, _) in enumerate(gseq) if n in common}
        ppos = {n: i for i, (n, _) in enumerate(pseq) if n in common}
        gdir = {n: d for n, d in gseq if n in common}
        pdir = {n: d for n, d in pseq if n in common}
        for n in common:
            d_tot += 1
            if pdir[n] is not None and gdir[n] is not None:
                d_ok += pdir[n] == gdir[n]
                d_ok45 += compass_diff(pdir[n], gdir[n]) <= 1
        for a, b, c in combinations(common, 3):
            o_tot += 1
            o_ok += _cyclic(gpos[a], gpos[b], gpos[c]) == _cyclic(ppos[a], ppos[b], ppos[c])
    if d_tot:
        m["dir_acc"], m["dir_acc_45"] = d_ok / d_tot, d_ok45 / d_tot
    if o_tot:
        m["order_acc"] = o_ok / o_tot
    m.update(n_dir=d_tot, n_triples=o_tot)
    return m


class FloorGraphGrader(Grader):
    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold

    def grade(self, model_output_csv, ground_truth_csv=None, out_csv: str | None = None,
              summary_csv: str | None = None, id_column: str = "img_index", rooms_csv: str | None = None,
              cutoff_csv: str | None = None):
        gt_df = pd.read_csv(ground_truth_csv).drop_duplicates("img_index")
        out = pd.read_csv(model_output_csv)
        out = out.drop_duplicates("id", keep="last")  # run_test appends; keep the latest answer per item
        by_id = {int(r["id"]): r for _, r in out.iterrows()}
        rows, room_rows, cut_rows = [], [], []
        for _, g in gt_df.iterrows():
            with open(g["gt_path"]) as fh:
                gt = json.load(fh)
            resp = by_id.get(int(g[id_column]))
            raw = "" if resp is None or pd.isna(resp["raw_response"]) else str(resp["raw_response"])
            fr = resp.get("finish_reason") if resp is not None else None
            cut = bool(raw) and is_cut_off(raw, None if fr is None or pd.isna(fr) else fr)
            obj = Grader.response_to_JSON_object(raw) if raw and not cut else {}
            pred, dropped = validate_task(obj)
            if cut:
                cut_rows.append({"img_index": int(g["img_index"]), "sample_id": g["sample_id"],
                                 "difficulty": g["difficulty"], "render_style": g["render_style"],
                                 "n_gt_rooms": len(gt["rooms"]), "response_chars": len(raw), "raw_response": raw})
            m = grade_pair(pred, gt, self.iou_threshold)
            from floorgraph.regions import grade_regions  # here, not at the top: regions imports this module
            m.update(grade_regions(pred, gt))
            if rooms_csv:
                room_rows += [{"img_index": int(g["img_index"]), "sample_id": g["sample_id"], **rec}
                              for rec in room_records(pred, gt, self.iou_threshold)]
            m.update(img_index=int(g["img_index"]), sample_id=g["sample_id"], difficulty=g["difficulty"],
                     render_style=g["render_style"], answered=resp is not None, invalid_rooms=dropped, cut_off=float(cut))
            rows.append(m)
        res = pd.DataFrame(rows)
        if rooms_csv:
            pd.DataFrame(room_rows, columns=["img_index", "sample_id", "gt_id", "gt_type", "pred_id", "pred_type",
                                             "type_confidence", "iou"]).to_csv(rooms_csv, index=False)
        if cutoff_csv:
            pd.DataFrame(cut_rows, columns=["img_index", "sample_id", "difficulty", "render_style", "n_gt_rooms",
                                            "response_chars", "raw_response"]).to_csv(cutoff_csv, index=False)
        if out_csv:
            res.to_csv(out_csv, index=False)
        summ = summarize(res)
        if summary_csv:
            summ.to_csv(summary_csv, index=False)
        return res, summ


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric (NaN-skipping) per difficulty x render_style, plus an 'all' row."""
    groups = [("all", "all", res)] + [(d, s, g) for (d, s), g in res.groupby(["difficulty", "render_style"])]
    rows = []
    for d, s, g in groups:
        row = {"difficulty": d, "render_style": s, "n": len(g)}
        from floorgraph.regions import REGION_METRICS
        for k in REGION_METRICS + METRICS:
            if k in g:
                row[k] = g[k].mean(skipna=True)
        if "cut_off" in g:
            row["cut_off"] = g["cut_off"].mean()
        rows.append(row)
    return pd.DataFrame(rows)

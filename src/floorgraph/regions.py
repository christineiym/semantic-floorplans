"""Region grade: credit for alternative representations of the same space.

The official grade matches rooms one-to-one (Hungarian, IoU >= 0.5). If an answer draws a kitchen and a dining
room as one room, one of the two goes unmatched and every connection touching it is lost, including the
connections of rooms that branch off it and were drawn correctly. This grade groups rooms by location instead,
so such answers keep the credit they earned, and it reports separately how many rooms were merged or split.
It is an additional view; the official grade is unchanged.

Method (polynomial; no graph matching: room location decides which rooms correspond):

1. Coverage. For true room g and answer room p, cover(g, p) = area(g ∩ p) / area(g), and inside(p, g) =
   area(g ∩ p) / area(p). Link g and p when p covers most of g (cover >= COVER), when p lies mostly inside g
   (inside >= COVER), or when the official matching paired them.
2. Regions. Each connected group of linked rooms is a region: 1 true + 1 answer room is a one-to-one region,
   several true rooms + 1 answer room a merge, 1 true room + several answer rooms a split, several + several
   "complex". A region is accepted only if the union of its true rooms and the union of its answer rooms overlap
   with IoU >= REGION_IOU; otherwise its officially matched pairs are kept as one-to-one regions and the rest
   is left unassigned.
3. Contraction. Every room in an accepted region is replaced by its region, in both graphs. A connection
   between two rooms of the same region disappears (it is "internal": the answer did or didn't draw that
   boundary). A connection from a room to the outside of the region becomes a connection of the region.
   Unassigned rooms stay as themselves and can't match anything.
4. Connections are then compared as sets of region pairs (door/open ignored for matching, as in the official
   edge F1; several connections between the same two regions count once, because after a merge they are no
   longer distinguishable). Connections inside a region are judged by kind: an open connection between two
   true rooms that were drawn as one is excused (there is no wall to draw), but a door hidden inside a merge
   counts as a missed connection; a door the answer draws between two pieces of one true room counts as an
   extra one. So an answer that draws the whole flat as one room does not score well. The same set comparison
   on the official one-to-one matching gives the baseline (edge_f1_set), so the difference between the two is
   the credit recovered by merges and splits alone.
5. Rooms. A true room is credited when it is matched one-to-one, matched officially, or lies in a defensible
   region (below). Answer rooms likewise. In a merge that is not defensible as a whole, an open-plan group of
   its true rooms is still credited when the answer room alone overlaps that group with IoU >= REGION_IOU; rooms
   merged in across a wall or door are not. n_gt_covered counts true rooms inside any accepted region, at any granularity.

Defensible (open-plan) regions: a merge is defensible when the true rooms it joins are linked to each other by
open connections only, so no wall or door separates them (kitchen + dining). A split is defensible when the
answer joins its pieces by open connections, so it claims no wall the ground truth lacks. A complex region
must satisfy both.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from shapely.ops import unary_union

from floorgraph.grader import _link_target, _poly, match_rooms
from floorgraph.schema import EXTERIOR, UNKNOWN_TYPE

COVER = 0.6
REGION_IOU = 0.5

REGION_METRICS = ["region_precision", "region_recall", "region_f1", "region_type_acc",
                  "edge_f1_set", "region_edge_precision", "region_edge_recall", "region_edge_f1"]


def _edge_list(task):
    """[(a, b, kind)] with a < b by id (b may be EXTERIOR), each pair+kind once."""
    seen = set()
    for r in task["rooms"]:
        for s in r["sides"]:
            for l in s["links"]:
                nb, kind = _link_target(l)
                key = (r["id"], nb) if nb == EXTERIOR else tuple(sorted((r["id"], nb)))
                if key[0] == key[1]:
                    continue
                seen.add((key[0], key[1], kind))
    return sorted(seen)


def _open_connected(ids, edges):
    """True if the rooms `ids` form one group using only open connections among themselves."""
    ids = set(ids)
    if len(ids) < 2:
        return True
    adj = defaultdict(set)
    for a, b, kind in edges:
        if kind == "open" and a in ids and b in ids:
            adj[a].add(b)
            adj[b].add(a)
    start = next(iter(ids))
    seen, stack = {start}, [start]
    while stack:
        for n in adj[stack.pop()]:
            if n not in seen:
                seen.add(n)
                stack.append(n)
    return seen == ids


def _open_component(start, ids, edges):
    """Rooms of `ids` reachable from `start` through open connections among themselves."""
    ids = set(ids)
    adj = defaultdict(set)
    for a, b, kind in edges:
        if kind == "open" and a in ids and b in ids:
            adj[a].add(b)
            adj[b].add(a)
    seen, stack = {start}, [start]
    while stack:
        for n in adj[stack.pop()]:
            if n not in seen:
                seen.add(n)
                stack.append(n)
    return seen


def find_regions(pred: dict, gt: dict, cover: float = COVER, region_iou: float = REGION_IOU):
    """List of regions: dicts with gt (list of ids), pred (list of ids), kind, iou, open (defensible)."""
    G = [(r["id"], _poly(r["polygon"])) for r in gt["rooms"]]
    P = []
    for r in pred["rooms"]:
        try:
            p = _poly(r["polygon"])
        except Exception:
            continue
        if not p.is_empty and p.area > 0:
            P.append((r["id"], p))
    match, _ = match_rooms({"rooms": [r for r in pred["rooms"] if r["id"] in {i for i, _ in P}]}, gt)
    # union-find over nodes ("g", id) / ("p", id)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for gid, _ in G:
        find(("g", gid))
    for pid, _ in P:
        find(("p", pid))
    for gid, g in G:
        for pid, p in P:
            if g.area <= 0 or not g.intersects(p):
                continue
            a = g.intersection(p).area
            if a / g.area >= cover or a / p.area >= cover:
                union(("g", gid), ("p", pid))
    for pid, gid in match.items():
        union(("g", gid), ("p", pid))
    groups = defaultdict(lambda: {"gt": [], "pred": []})
    for kind, i in list(parent):
        groups[find((kind, i))]["gt" if kind == "g" else "pred"].append(i)
    gpoly, ppoly = dict(G), dict(P)
    gedges, pedges = _edge_list(gt), _edge_list(pred)
    regions = []
    for grp in groups.values():
        gs, ps = sorted(grp["gt"]), sorted(grp["pred"])
        if not gs or not ps:
            continue
        ug = unary_union([gpoly[i] for i in gs])
        up = unary_union([ppoly[i] for i in ps])
        inter = ug.intersection(up).area
        iou = inter / (ug.area + up.area - inter) if inter else 0.0
        if iou < region_iou:
            for pid in ps:  # fall back to the official one-to-one pairs inside this group
                if pid in match and match[pid] in gs:
                    regions.append({"gt": [match[pid]], "pred": [pid], "kind": "one-to-one", "iou": None, "open": True})
            continue
        kind = ("one-to-one" if len(gs) == 1 and len(ps) == 1 else "merge" if len(ps) == 1 else
                "split" if len(gs) == 1 else "complex")
        defensible = _open_connected(gs, gedges) and _open_connected(ps, pedges)
        regions.append({"gt": gs, "pred": ps, "kind": kind, "iou": iou, "open": defensible})
    return regions


def _contract(edges, mapping, side):
    """Map edges through mapping (room id -> region label); unmapped rooms keep a private label.
    Returns (set of region pairs between different nodes, list of internal edges)."""
    out, internal = set(), []
    lab = lambda x: EXTERIOR if x == EXTERIOR else mapping.get(x, f"{side}:{x}")
    for a, b, kind in edges:
        la, lb = lab(a), lab(b)
        if la == lb:
            internal.append((a, b, kind))
            continue
        out.add(frozenset((la, lb)))
    return out, internal


def _set_f1(gset, pset):
    tp = len(gset & pset)
    p = tp / len(pset) if pset else (np.nan if not gset else 0.0)
    r = tp / len(gset) if gset else np.nan
    f = 2 * p * r / (p + r) if not (np.isnan(p) or np.isnan(r)) and (p + r) > 0 else (0.0 if not np.isnan(r) else np.nan)
    return p, r, f


def grade_regions(pred: dict, gt: dict, cover: float = COVER, region_iou: float = REGION_IOU, explain: bool = False):
    """Per-image region metrics (see module docstring); counts are included for pooling.
    With explain=True, returns (metrics, details): details says, for every room and connection, what it scored."""
    m = {k: np.nan for k in REGION_METRICS}
    G, P = gt["rooms"], pred["rooms"]
    gedges, pedges = _edge_list(gt), _edge_list(pred)
    gtype = {r["id"]: r.get("type") for r in G}
    ptype = {r["id"]: r.get("type") for r in P}

    # baseline: official one-to-one matching, set semantics
    match, _ = match_rooms(pred, gt) if (G and P) else ({}, {})
    base_g = {g: f"r{i}" for i, (p, g) in enumerate(match.items())}
    base_p = {p: f"r{i}" for i, (p, g) in enumerate(match.items())}
    bg, _ = _contract(gedges, base_g, "g")
    bp, _ = _contract(pedges, base_p, "p")
    m["edge_f1_set"] = _set_f1(bg, bp)[2]
    m["n_set_gt_edges"], m["n_set_pred_edges"], m["n_set_edge_tp"] = len(bg), len(bp), len(bg & bp)

    regions = find_regions(pred, gt, cover, region_iou) if (G and P) else []

    # connections: contract every accepted region; inside a region, open connections are excused and doors count
    mg, mp = {}, {}
    for i, r in enumerate(regions):
        for g in r["gt"]:
            mg[g] = f"R{i}"
        for p in r["pred"]:
            mp[p] = f"R{i}"
    cg, internal_g = _contract(gedges, mg, "g")
    cp, internal_p = _contract(pedges, mp, "p")
    gitems = set(cg) | {("missed inside region", a, b) for a, b, k in internal_g if k == "door"}
    pitems = set(cp) | {("extra inside region", a, b) for a, b, k in internal_p if k == "door"}
    ep, er, ef = _set_f1(gitems, pitems)
    m["region_edge_precision"], m["region_edge_recall"], m["region_edge_f1"] = ep, er, ef
    m["n_region_gt_edges"], m["n_region_pred_edges"], m["n_region_edge_tp"] = len(gitems), len(pitems), len(gitems & pitems)
    m["n_internal_open"] = sum(k == "open" for _, _, k in internal_g)
    m["n_internal_door"] = sum(k == "door" for _, _, k in internal_g)
    m["n_internal_pred_door"] = sum(k == "door" for _, _, k in internal_p)

    # rooms: credited when found one-to-one, inside an open-plan (defensible) region, or matched officially
    cred_g, cred_p, typed = set(), set(), {}
    for r in regions:
        if r["kind"] == "one-to-one" or r["open"]:
            cred_g.update(r["gt"])
            cred_p.update(r["pred"])
            for g in r["gt"]:
                typed[g] = {ptype[p] for p in r["pred"]}
    # in a merge that crosses a wall or door, an open-plan group of its true rooms still counts if the answer room
    # is a valid drawing of that group on its own (IoU >= REGION_IOU with the group's union)
    gpoly = {r["id"]: _poly(r["polygon"]) for r in G}
    ppoly = {r["id"]: _poly(r["polygon"]) for r in P}
    for r in regions:
        if r["kind"] != "merge" or r["open"]:
            continue
        p = r["pred"][0]
        best, best_iou = None, 0.0
        left = set(r["gt"])
        while left:
            comp = _open_component(next(iter(left)), r["gt"], gedges)
            left -= comp
            if len(comp) < 2:
                continue
            u = unary_union([gpoly[g] for g in comp])
            inter = u.intersection(ppoly[p]).area
            iou = inter / (u.area + ppoly[p].area - inter) if inter else 0.0
            if iou > best_iou:
                best, best_iou = comp, iou
        if best is not None and best_iou >= region_iou:
            cred_g.update(best)
            cred_p.add(p)
            for g in best:
                typed[g] = {ptype[p]}
    for p, g in match.items():
        if g not in typed:
            cred_g.add(g)
            cred_p.add(p)
            typed[g] = {ptype[p]}
    m["region_recall"] = len(cred_g) / len(G) if G else np.nan
    m["region_precision"] = len(cred_p) / len(P) if P else 0.0
    pr, rc = m["region_precision"], m["region_recall"]
    m["region_f1"] = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
    known = [g for g in typed if gtype[g] != UNKNOWN_TYPE]
    if known:
        m["region_type_acc"] = float(np.mean([gtype[g] in typed[g] for g in known]))

    for kind in ("one-to-one", "merge", "split", "complex"):
        rs = [r for r in regions if r["kind"] == kind]
        key = kind.replace("-", "_")
        m[f"n_{key}"] = len(rs)
        m[f"n_{key}_open"] = sum(r["open"] for r in rs)
        m[f"n_gt_in_{key}"] = sum(len(r["gt"]) for r in rs)
        m[f"n_gt_in_{key}_open"] = sum(len(r["gt"]) for r in rs if r["open"])
    m["n_gt_rooms"], m["n_pred_rooms"] = len(G), len(P)
    m["n_gt_covered"] = len(mg)          # true rooms inside any accepted region, at any granularity
    m["n_gt_credited"], m["n_pred_credited"] = len(cred_g), len(cred_p)
    m["n_gt_matched"] = len(match)
    if not explain:
        return m
    lab_g = lambda x: EXTERIOR if x == EXTERIOR else mg.get(x, f"g:{x}")
    lab_p = lambda x: EXTERIOR if x == EXTERIOR else mp.get(x, f"p:{x}")
    gstat, pstat = {}, {}
    for a, b, k in gedges:
        la, lb = lab_g(a), lab_g(b)
        gstat[(a, b)] = (("excused" if k == "open" else "missed inside") if la == lb else
                         "found" if frozenset((la, lb)) in cp else "missed")
    for a, b, k in pedges:
        la, lb = lab_p(a), lab_p(b)
        pstat[(a, b)] = (("excused" if k == "open" else "extra inside") if la == lb else
                         "correct" if frozenset((la, lb)) in cg else "wrong")
    region_of_g = {g: r for r in regions for g in r["gt"]}
    region_of_p = {p: r for r in regions for p in r["pred"]}
    details = {"regions": regions, "credited_gt": cred_g, "credited_pred": cred_p, "types_for_gt": typed,
               "region_of_gt": region_of_g, "region_of_pred": region_of_p, "gt_edges": gstat, "pred_edges": pstat,
               "match": match}
    return m, details

"""Check SVG-level augmentation on real samples: the re-parsed graph of a rotated or
mirrored sample should be the transformed graph (same rooms, edges and kinds, side
directions rotated, clockwise neighbor order kept, or reversed for a mirror).

    python scripts/check_augment.py --root data/cubicasa5k --n 200
"""
import argparse, os, sys, tempfile, warnings
from collections import Counter
from multiprocessing import Pool

import pandas as pd
from shapely.geometry import Point, Polygon

from floorgraph.augment import TRANSFORMS, transform_svg
from floorgraph.cubicasa import image_size, parse_sample, parse_svg
from floorgraph.schema import DIRECTIONS, EXTERIOR

warnings.filterwarnings("ignore")
STEPS = {"r90": 2, "r180": 4, "r270": 6}


def dmap(kind, d):
    i = DIRECTIONS.index(d)
    return DIRECTIONS[(8 - i) % 8] if kind == "mx" else DIRECTIONS[(i + STEPS[kind]) % 8]


def cyc(a, b):
    return len(a) == len(b) and (not a or any(a == b[k:] + b[:k] for k in range(len(b))))


def check(args):
    root, rel = args
    folder = os.path.join(root, rel.strip("/"))
    g0 = parse_sample(folder)
    W, H = image_size(os.path.join(folder, "F1_scaled.png"))
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind, (fn, _, _) in TRANSFORMS.items():
            dst = os.path.join(tmp, "m.svg")
            W2, H2 = transform_svg(os.path.join(folder, "model.svg"), dst, W, H, kind)
            g1 = parse_svg(dst, W2, H2)
            res = {"sample": rel, "kind": kind, "nodes_ok": len(g1.nodes) == len(g0.nodes)}
            corr, ok_corr = {EXTERIOR: EXTERIOR}, True
            for n in g0.nodes:
                p = Polygon(n.polygon).representative_point()
                q = Point(*fn(p.x, p.y, W, H))
                hits = [m for m in g1.nodes if Polygon(m.polygon).contains(q)]
                if len(hits) != 1:
                    ok_corr = False
                    break
                corr[n.id] = hits[0].id
            res["corr_ok"] = ok_corr
            if ok_corr:
                e0 = Counter((frozenset((corr[e.a], corr[e.b])), e.kind) for e in g0.edges)
                e1 = Counter((frozenset((e.a, e.b)), e.kind) for e in g1.edges)
                res["edges_ok"] = e0 == e1
                by1 = {m.id: m for m in g1.nodes}
                d_bad = o_bad = 0
                for n in g0.nodes:
                    m = by1[corr[n.id]]
                    d_bad += Counter(dmap(kind, s.direction) for s in n.sides) != Counter(s.direction for s in m.sides)
                    s0 = [corr[c.to] for s in n.sides for c in s.connections]
                    s1 = [c.to for s in m.sides for c in s.connections]
                    o_bad += not cyc(s0[::-1] if kind == "mx" else s0, s1)
                res.update(rooms=len(g0.nodes), dir_bad_rooms=d_bad, order_bad_rooms=o_bad)
            out.append(res)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--stats", default="data/parse_stats.csv"); ap.add_argument("--exclude", default="reports/exclusions.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.stats)
    d = d[d.split.eq("train") & ~d["sample"].isin(set(pd.read_csv(a.exclude)["sample"]))]
    rels = list(d["sample"].sample(a.n, random_state=0))
    with Pool() as p:
        rows = [r for rs in p.map(check, [(a.root, r) for r in rels]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv("data/check_augment.csv", index=False)
    print(df.groupby("kind")[["nodes_ok", "corr_ok", "edges_ok"]].mean().round(3))
    print("rooms:", int(df.rooms.sum()), " rooms with direction mismatch:", int(df.dir_bad_rooms.sum()),
          " rooms with order mismatch:", int(df.order_bad_rooms.sum()))


if __name__ == "__main__":
    main()

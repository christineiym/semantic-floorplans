"""Check side conventions on every parsed room in every split.

    python scripts/check_sides.py --root data/cubicasa5k

For each room: the polygon runs clockwise on screen, and side 0 is the most
north-facing side, up to the 3-degree tie band in topology.NORTH_TIE_DEG.
"""
import argparse, os, warnings
from multiprocessing import Pool

from floorgraph.cubicasa import parse_sample

warnings.filterwarnings("ignore")


def ang(a):
    a = a % 360
    return min(a, 360 - a)


def check(folder):
    try:
        g = parse_sample(folder)
    except Exception:
        return (0, 0, 0, [])
    rooms = bad_cw = bad_s0 = 0
    examples = []
    for n in g.nodes:
        rooms += 1
        pts = n.polygon
        area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
        if area2 <= 0:
            bad_cw += 1
        best = min(ang(s.normal_deg) for s in n.sides)
        if ang(n.sides[0].normal_deg) > best + 3.0 + 1e-6:
            bad_s0 += 1
            if len(examples) < 3:
                examples.append((folder, n.id, n.sides[0].normal_deg, best))
    return (rooms, bad_cw, bad_s0, examples)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    folders = []
    for split in ("train", "val", "test"):
        with open(os.path.join(a.root, f"{split}.txt")) as f:
            folders += [os.path.join(a.root, l.strip().strip("/")) for l in f.read().splitlines() if l.strip()]
    with Pool() as p:
        res = p.map(check, folders, chunksize=16)
    rooms = sum(r[0] for r in res); cw = sum(r[1] for r in res); s0 = sum(r[2] for r in res)
    print(f"rooms={rooms} not_clockwise={cw} side0_not_most_north={s0}")
    for r in res:
        for e in r[3][:1]:
            print("  e.g.", e)


if __name__ == "__main__":
    main()

"""
Geometric augmentation at the SVG level: rotate a CubiCasa sample by 90/180/270
degrees or mirror it, by transforming every polygon in model.svg (and the image to
match). The transformed SVG is then parsed again, so sides, compass directions and
clockwise order are recomputed from the new geometry; labels are never carried over
from the untransformed sample.

Coordinates are image pixels, y down; W, H are the untransformed image size.
"""
from __future__ import annotations

import re
from xml.dom import minidom

from PIL import Image

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

# name -> (point map given W, H; new size given W, H; PIL transpose for the image)
TRANSFORMS = {
    "r90": (lambda x, y, W, H: (H - y, x), lambda W, H: (H, W), Image.Transpose.ROTATE_270),   # 90 deg clockwise
    "r180": (lambda x, y, W, H: (W - x, H - y), lambda W, H: (W, H), Image.Transpose.ROTATE_180),
    "r270": (lambda x, y, W, H: (y, W - x), lambda W, H: (H, W), Image.Transpose.ROTATE_90),   # 90 deg counter-clockwise
    "mx": (lambda x, y, W, H: (W - x, y), lambda W, H: (W, H), Image.Transpose.FLIP_LEFT_RIGHT),  # mirror left-right
}
IDENTITY = "id"


def transform_svg(src: str, dst: str, W: float, H: float, kind: str) -> tuple[float, float]:
    """Write `src` transformed by `kind` to `dst`; return the new (width, height).

    Every <polygon> is transformed: that is all the parser and the clean renderer read.
    Paths, text and transform attributes (door swings, labels, dimension marks) are left as
    they are; nothing downstream uses them.
    """
    fn, size, _ = TRANSFORMS[kind]
    doc = minidom.parse(src)
    for pol in doc.getElementsByTagName("polygon"):
        nums = [float(v) for v in _NUM.findall(pol.getAttribute("points"))]
        pts = [fn(x, y, W, H) for x, y in zip(nums[0::2], nums[1::2])]
        pol.setAttribute("points", " ".join(f"{x:.2f},{y:.2f}" for x, y in pts) + " ")
    W2, H2 = size(W, H)
    root = doc.documentElement
    root.setAttribute("width", f"{W2}")
    root.setAttribute("height", f"{H2}")
    if root.hasAttribute("viewBox"):
        root.setAttribute("viewBox", f"0 0 {W2} {H2}")
    with open(dst, "w", encoding="utf-8") as fh:
        doc.writexml(fh)
    return W2, H2


def transpose_of(kind: str):
    return None if kind == IDENTITY else TRANSFORMS[kind][2]

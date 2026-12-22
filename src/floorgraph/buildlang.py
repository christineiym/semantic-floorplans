"""
Emit buildLang (polaris-maps/buildLang) from the benchmark's task format.

The task format already mirrors buildLang: each room has ordered sides, each side
an ordered list of links, "|" marks an open (doorless) link. buildLang has no
syntax for side directions, so each side carries its compass direction as a
trailing comment, which the buildLang scanner skips.
"""
from __future__ import annotations

import re

_IDENT = re.compile(r"[^A-Za-z0-9_.]")


def _ident(s: str) -> str:
    s = _IDENT.sub("_", str(s))
    if not s or not s[0].isalpha():
        s = "r_" + s
    return s


def task_to_buildlang(task: dict, building: str = "building_0", direction_comments: bool = True) -> str:
    rooms = task.get("rooms", [])
    floors: dict[int, list] = {}
    for r in rooms:
        floors.setdefault(int(r.get("floor", 0)), []).append(r)
    if not floors:
        floors = {0: []}

    lines = [f"building {_ident(building)} {{"]
    for fi, f in enumerate(sorted(floors)):
        lines.append(f"    floor {f} {{")
        decls = []
        for r in floors[f]:
            body = [f"        {_ident(r['id'])} {{"]
            for s in r.get("sides", []):
                links = []
                for l in s.get("links", []):
                    l = str(l)
                    bar = l.startswith("|")
                    links.append(("|" if bar else "") + _ident(l[1:] if bar else l))
                comment = f"  // {s.get('dir', '?')}" if direction_comments else ""
                body.append(f"            {', '.join(links)};{comment}")
            body.append("        }")
            decls.append("\n".join(body))
        lines.append(",\n".join(decls))
        lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"

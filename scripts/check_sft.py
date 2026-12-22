"""Validate every record of a fine-tuning JSONL file.

    python scripts/check_sft.py runs/train/sft.jsonl

Checks: one image per record and the file exists; the user turn starts with <image>; the
answer parses; ids are unique and match <type>_<n>; types are visual types (never "unknown");
type_confidence is in [0, 1]; one side per polygon vertex; directions are compass points;
coordinates are within 0..1000; every link names a room in the answer or "exterior".
"""
import json
import os
import sys
from collections import Counter

from floorgraph.schema import DIRECTIONS, VISUAL_TYPES


def main(path):
    problems, conf, types = Counter(), Counter(), Counter()
    n = 0
    examples = {}
    with open(path) as fh:
        for line in fh:
            n += 1
            r = json.loads(line)
            def bad(kind):
                problems[kind] += 1
                examples.setdefault(kind, r["images"][0] if r.get("images") else n)
            m = r["messages"]
            if len(r.get("images", [])) != 1 or not os.path.exists(r["images"][0]):
                bad("image missing")
            if not m[1]["content"].startswith("<image>"):
                bad("no <image> placeholder")
            try:
                t = json.loads(m[2]["content"])
            except json.JSONDecodeError:
                bad("answer does not parse")
                continue
            ids = [x["id"] for x in t["rooms"]]
            if len(set(ids)) != len(ids):
                bad("duplicate ids")
            ids = set(ids)
            for x in t["rooms"]:
                types[x["type"]] += 1
                conf[x.get("type_confidence")] += 1
                if x["type"] not in VISUAL_TYPES:
                    bad("type not a visual type")
                if not x["id"].startswith(x["type"] + "_"):
                    bad("id does not match type")
                c = x.get("type_confidence")
                if not isinstance(c, (int, float)) or not 0 <= c <= 1:
                    bad("bad type_confidence")
                if len(x["sides"]) != len(x["polygon"]):
                    bad("sides != polygon vertices")
                if any(not 0 <= v <= 1000 for p in x["polygon"] for v in p):
                    bad("coordinate outside 0..1000")
                for s in x["sides"]:
                    if s["dir"] not in DIRECTIONS:
                        bad("bad direction")
                    for l in s["links"]:
                        if l.lstrip("|") != "exterior" and l.lstrip("|") not in ids:
                            bad("link to a room not in the answer")
    print(f"{n} records")
    print("problems:", dict(problems) if problems else "none")
    for k, v in examples.items():
        print(f"  e.g. {k}: {v}")
    print("type_confidence values:", dict(conf))
    print("types:", dict(types.most_common()))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

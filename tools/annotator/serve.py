"""Local correction tool for floor-graph annotations. Standard library only (plus the repo's own code).

    python tools/annotator/serve.py --folder ~/floorplans_to_check          # then open http://localhost:8770

The folder holds the plan images (.png/.jpg/.jpeg). The tool never changes them. Everything it writes goes to
<folder>/annotations/:
    <name>.draft.json   the model's draft (written by draft.py): raw answer plus parsed rooms
    <name>.edit.json    your working copy: rooms, connections, status, notes (saved on every save)
    <name>.json         the corrected answer in ground-truth format, with sides/directions derived (on every save)
    status.csv          one row per image: status, times, counts and, for finished images, how the draft scored
                        against your correction
Status: "todo" (nothing yet) -> "draft" (model draft ready) -> "in progress" (you saved) -> "done" (you marked it).
Only this machine can reach the server (it listens on 127.0.0.1).
"""
from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import sys
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from convert import from_task, strip_json, to_task  # noqa: E402
from floorgraph.schema import VISUAL_TYPES  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg")
STATUSES = ("todo", "draft", "in progress", "done")


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


class Store:
    def __init__(self, folder, types):
        self.folder = os.path.abspath(os.path.expanduser(folder))
        self.ann = os.path.join(self.folder, "annotations")
        os.makedirs(self.ann, exist_ok=True)
        self.types = types

    def images(self):
        return sorted(f for f in os.listdir(self.folder) if f.lower().endswith(IMG_EXT) and not f.startswith("."))

    def path(self, name, kind):
        stem = os.path.splitext(name)[0]
        return os.path.join(self.ann, f"{stem}.{kind}.json" if kind != "final" else f"{stem}.json")

    def _read(self, p):
        if os.path.exists(p):
            with open(p) as fh:
                return json.load(fh)
        return None

    def status_of(self, name):
        ed = self._read(self.path(name, "edit"))
        if ed:
            return ed
        return {"status": "draft" if os.path.exists(self.path(name, "draft")) else "todo"}

    def listing(self):
        out = []
        for n in self.images():
            st = self.status_of(n)
            out.append({"name": n, "status": st.get("status", "todo"), "updated": st.get("updated"),
                        "n_rooms": len(st.get("rooms", [])) if "rooms" in st else None,
                        "draft_scores": st.get("draft_scores")})
        return out

    def load(self, name):
        W, H = image_size(os.path.join(self.folder, name))
        draft = self._read(self.path(name, "draft"))
        draft_ed = None
        if draft:
            task = draft.get("task") or strip_json(draft.get("raw", "")) or {"rooms": []}
            draft_ed = from_task(task, W, H)
        ed = self._read(self.path(name, "edit"))
        if ed is None:
            ed = dict(draft_ed or {"rooms": [], "connections": []})
            ed.update(status="draft" if draft else "todo", notes="", source="model draft" if draft else "empty")
        return {"name": name, "width": W, "height": H, "edit": ed, "draft": draft_ed,
                "draft_info": {k: draft.get(k) for k in ("model", "finish_reason", "generation_tokens", "seconds", "created")} if draft else None,
                "types": self.types}

    def save(self, name, ed):
        W, H = image_size(os.path.join(self.folder, name))
        if ed.get("status") not in STATUSES:
            ed["status"] = "in progress"
        ed["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        task, warnings = to_task(ed, W, H)
        ed["warnings"] = warnings
        if ed["status"] == "done":
            ed["draft_scores"] = self.score_draft(name, task)
        _write_json(self.path(name, "edit"), ed)
        _write_json(self.path(name, "final"), {**task, "image": name, "width": W, "height": H,
                                               "status": ed["status"], "updated": ed["updated"]})
        self.write_status_csv()
        return {"ok": True, "warnings": warnings, "updated": ed["updated"], "draft_scores": ed.get("draft_scores")}

    def score_draft(self, name, final_task):
        """How the model's draft scores against the corrected answer (the corrected answer as ground truth)."""
        draft = self._read(self.path(name, "draft"))
        if not draft:
            return None
        try:
            from floorgraph.grader import grade_pair, validate_task
        except Exception:  # grader needs the main repo environment
            return None
        task = draft.get("task") or strip_json(draft.get("raw", "")) or {"rooms": []}
        pred, _ = validate_task(task)
        m = grade_pair(pred, final_task)
        keep = ("room_f1", "room_miou", "type_acc", "edge_f1", "edge_kind_acc", "dir_acc", "order_acc")
        return {k: (None if m[k] != m[k] else round(float(m[k]), 3)) for k in keep}

    def write_status_csv(self):
        rows = self.listing()
        with open(os.path.join(self.ann, "status.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            keys = ("room_f1", "room_miou", "type_acc", "edge_f1")
            w.writerow(["image", "status", "updated", "n_rooms"] + [f"draft_{k}" for k in keys])
            for r in rows:
                ds = r.get("draft_scores") or {}
                w.writerow([r["name"], r["status"], r["updated"] or "", r["n_rooms"] if r["n_rooms"] is not None else ""] +
                           [ds.get(k, "") if ds.get(k) is not None else "" for k in keys])


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def make_handler(store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _name(self, part):
            name = urllib.parse.unquote(part)
            if "/" in name or name.startswith(".") or name not in store.images():
                raise FileNotFoundError(name)
            return name

        def do_GET(self):
            try:
                u = urllib.parse.urlparse(self.path)
                p = u.path
                if p in ("/", "/index.html"):
                    with open(os.path.join(HERE, "index.html"), "rb") as fh:
                        return self._send(200, fh.read(), "text/html; charset=utf-8")
                if p == "/api/list":
                    return self._send(200, {"folder": store.folder, "items": store.listing()})
                if p.startswith("/api/item/"):
                    return self._send(200, store.load(self._name(p[len("/api/item/"):])))
                if p.startswith("/img/"):
                    name = self._name(p[len("/img/"):])
                    with open(os.path.join(store.folder, name), "rb") as fh:
                        return self._send(200, fh.read(), mimetypes.guess_type(name)[0] or "application/octet-stream")
                return self._send(404, {"error": "not found"})
            except FileNotFoundError as e:
                return self._send(404, {"error": f"no such image: {e}"})
            except Exception as e:  # keep the tool alive; show the error in the page
                return self._send(500, {"error": repr(e)})

        def do_POST(self):
            try:
                p = urllib.parse.urlparse(self.path).path
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if p.startswith("/api/item/"):
                    return self._send(200, store.save(self._name(p[len("/api/item/"):]), body))
                return self._send(404, {"error": "not found"})
            except FileNotFoundError as e:
                return self._send(404, {"error": f"no such image: {e}"})
            except Exception as e:
                return self._send(500, {"error": repr(e)})
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="folder with the plan images")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--types", default="", help="extra room types offered in the menu, comma-separated "
                                                "(e.g. classroom,office,corridor). The model only knows the standard ones.")
    a = ap.parse_args()
    types = list(VISUAL_TYPES) + [t.strip() for t in a.types.split(",") if t.strip() and t.strip() not in VISUAL_TYPES]
    store = Store(a.folder, types)
    if not store.images():
        print(f"warning: no .png/.jpg images in {store.folder}")
    store.write_status_csv()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store))
    print(f"Correction tool for {store.folder} ({len(store.images())} images)\n"
          f"Open http://localhost:{a.port}   (Ctrl-C to stop; your work is saved on every save)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

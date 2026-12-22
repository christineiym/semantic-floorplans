"""
Semantic floor graph: rooms are nodes with polygons; doors and open (wall-less)
connections are edges. Each room's boundary is split into ordered sides
(clockwise as seen on screen, starting from the most north-facing side), and
each side lists its connections in clockwise travel order -- the same shape as
a buildLang room declaration:

    hallway_1 {
        bedroom_1, bath_1;     // side 0 (N)
        |living_1;             // side 1 (E), "|" = open connection, no door
        exterior;              // side 2 (S)
        ;                      // side 3 (W), nothing on it
    }

Coordinates inside a FloorGraph are image pixels (y down). The "task" JSON that
models read and write uses integers normalized to 0..1000 on both axes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Optional

EXTERIOR = "exterior"
DOOR = "door"
OPEN = "open"

# 8-way compass, image up = north.
DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

# CubiCasa5K "Space <Class>" names -> benchmark node types.
CUBICASA_TYPE_MAP = {
    "HallWay": "hallway", "Hall": "hallway",
    "Entry": "entry", "DraughtLobby": "entry",
    "Bedroom": "bedroom",
    "Bath": "bathroom", "Sauna": "bathroom",
    "Kitchen": "kitchen",
    "LivingRoom": "living", "Lounge": "living",
    "Dining": "dining", "EatingArea": "dining",
    "Storage": "storage", "Closet": "storage", "DressingRoom": "storage", "Pantry": "storage",
    "Garage": "garage", "CarPort": "garage",
    "Outdoor": "outdoor",
    "StairWell": "stairs",
    "Elevator": "elevator",
    "Utility": "utility", "TechnicalRoom": "utility", "ServiceRoom": "utility",
    # Added after checking the plans' own name labels on real data (Phase 2):
    "Den": "living",          # "TH", takkahuone: fireplace room
    "Alcove": "bedroom",      # "ALKOVI": sleeping alcove
    "Attic": "storage",       # "ULLAKKO", "VINTTI"
    "Basement": "storage",    # "KELLARI": cellar
    "Garbage": "utility",
    # CubiCasa's "Undefined" spaces are hallways, stairs, saunas, even bathrooms,
    # and their annotation carries no name. Ground truth calls them "unknown":
    # models still give a visual type (with a confidence) and type_acc skips them.
    "Undefined": "unknown",
}
DEFAULT_NODE_TYPE = "room"    # Room, UserDefined, Office, Library, RecreationRoom, ...
UNKNOWN_TYPE = "unknown"
# Types a model may answer with: everything except "unknown", which exists only in ground truth.
VISUAL_TYPES = sorted((set(CUBICASA_TYPE_MAP.values()) | {DEFAULT_NODE_TYPE}) - {UNKNOWN_TYPE})
# Every type ground truth can contain.
NODE_TYPES = sorted(set(VISUAL_TYPES) | {UNKNOWN_TYPE})

# Spaces that are annotated in CubiCasa but are not walkable rooms.
NON_NAVIGABLE_CLASSES = {"OpenToBelow", "Skylights", "Below150cm", "Elevated"}


def cubicasa_to_type(cls: str) -> str:
    return CUBICASA_TYPE_MAP.get(cls, DEFAULT_NODE_TYPE)


@dataclass
class Connection:
    """One opening on one side of a room."""
    edge_id: int
    to: str                       # neighbor node id (or EXTERIOR)
    kind: str                     # DOOR or OPEN
    t: float                      # 0..1 position along the side, in clockwise travel direction


@dataclass
class Side:
    p0: list[float]
    p1: list[float]
    direction: str                # outward-facing compass direction
    normal_deg: float             # outward normal, degrees clockwise from north
    connections: list[Connection] = field(default_factory=list)


@dataclass
class Node:
    id: str
    type: str
    cubicasa_class: str
    polygon: list[list[float]]    # clockwise on screen, not closed
    floor: int = 0
    sides: list[Side] = field(default_factory=list)


@dataclass
class Edge:
    id: int
    a: str
    b: str
    kind: str
    position: list[float]         # door center / middle of shared open boundary
    floor: int = 0


@dataclass
class FloorGraph:
    width: float
    height: float
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    source: str = ""
    warnings: list[str] = field(default_factory=list)

    def node(self, node_id: str) -> Optional[Node]:
        return next((n for n in self.nodes if n.id == node_id), None)

    @property
    def floors(self) -> list[int]:
        return sorted({n.floor for n in self.nodes})

    # ---------- serialization ----------
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)

    @staticmethod
    def from_dict(d: dict) -> "FloorGraph":
        nodes = []
        for n in d["nodes"]:
            sides = [Side(s["p0"], s["p1"], s["direction"], s["normal_deg"],
                          [Connection(**c) for c in s["connections"]]) for s in n["sides"]]
            nodes.append(Node(n["id"], n["type"], n["cubicasa_class"], n["polygon"], n.get("floor", 0), sides))
        edges = [Edge(**e) for e in d["edges"]]
        return FloorGraph(d["width"], d["height"], nodes, edges, d.get("source", ""), d.get("warnings", []))

    # ---------- task format (what models read/write) ----------
    def to_task(self) -> dict:
        """Answer in the benchmark's output format (normalized 0..1000 coordinates)."""
        def norm(p):
            return [int(round(p[0] / self.width * 1000)), int(round(p[1] / self.height * 1000))]

        rooms = []
        for n in self.nodes:
            sides = []
            for s in n.sides:
                links = [("|" if c.kind == OPEN else "") + c.to for c in s.connections]
                sides.append({"dir": s.direction, "links": links})
            room = {"id": n.id, "type": n.type, "polygon": [norm(p) for p in n.polygon], "sides": sides}
            if len(self.floors) > 1:
                room["floor"] = n.floor
            rooms.append(room)
        return {"rooms": rooms}

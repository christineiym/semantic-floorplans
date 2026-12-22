"""Prompts for the floorplan -> semantic graph task."""
from floorgraph.schema import VISUAL_TYPES

SYSTEM_PROMPT = f"""You convert architectural floor plan images into a navigation graph.

Output ONLY a JSON object of this form:
{{"rooms": [
  {{"id": "hallway_1",
    "type": "hallway",
    "type_confidence": 0.9,
    "polygon": [[x, y], [x, y], ...],
    "sides": [
      {{"dir": "N", "links": ["bedroom_1", "bathroom_1"]}},
      {{"dir": "E", "links": ["|living_1"]}},
      {{"dir": "S", "links": []}},
      {{"dir": "W", "links": ["exterior"]}}
    ]}}
]}}

Rules
- One entry per walkable space (rooms, hallways, entries, closets, stairs, balconies). Walls are not rooms.
- id: <type>_<n>, unique, e.g. bedroom_2.
- type: what the space looks like on the plan, one of {", ".join(VISUAL_TYPES)}.
  Always give your best visual identification, even when the plan has no label for the space.
- type_confidence: your confidence that the type is right, from 0.0 (a guess) to 1.0 (certain).
- polygon: the room's floor area, inside its walls, as integer coordinates normalized to 0..1000
  (x = 0 at the left edge of the image, 1000 at the right; y = 0 at the top, 1000 at the bottom).
  List vertices clockwise as seen on the image, starting with the first vertex of the most
  north-facing edge (image up is north; if several face north, the topmost, then the leftmost).
- sides: one entry per polygon edge, in the same order: side i runs from vertex i to vertex i+1.
- dir: the direction the side faces, outward from the room: N, NE, E, SE, S, SW, W or NW.
- links: every opening on that side, in the order you pass them walking clockwise around the room.
  Write the neighbor's id for a door. Prefix with "|" for an opening with no wall and no door
  (e.g. a kitchen open to a living room). Use "exterior" for doors to the outside ("|exterior" for an opening to the outside with no door).
  A side with no openings has an empty list.
- List each connection from both rooms it joins.
"""

USER_PROMPT = "Extract the navigation graph of this floor plan as JSON."

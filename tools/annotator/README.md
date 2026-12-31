# Correction tool

A local, browser-based editor for checking and correcting floor-graph answers on your own plan images. The fine-tuned model drafts each plan. You fix the rooms, types and connections; the tool saves your correction in the same format as the benchmark's ground truth. Everything stays on this Mac.

**Where to put images, and the zoom/crop test:** see [HITL_FOLDERS.md](HITL_FOLDERS.md). Tiles are made by `make_crops.py` and scored by `zoom_report.py`.

## Quick start

```bash
cd ~/semantic-floorplans

# 1. Put your plan images (.png / .jpg) in a folder, for example ~/floorplans_to_check

# 2. Draft every image with the fine-tuned model (about 1.5-2 min per image; safe to stop and re-run)
.venv-mlx/bin/python tools/annotator/draft.py --folder ~/floorplans_to_check

# 3. Start the tool, then open http://localhost:8770
.venv/bin/python tools/annotator/serve.py --folder ~/floorplans_to_check
#    offer extra room types in the menu, e.g. for schools:
#    .venv/bin/python tools/annotator/serve.py --folder ~/floorplans_to_check --types classroom,office,corridor
```

Step 2 is optional: without drafts you start from an empty plan and draw everything yourself.

## What it writes

The images are never changed. Everything goes into `<folder>/annotations/`:

| File | What it is |
|---|---|
| `<name>.draft.json` | The model's draft: its raw answer plus the parsed rooms (from `draft.py`) |
| `<name>.edit.json` | Your working copy: rooms, connections, status, notes |
| `<name>.json` | **The corrected answer** in ground-truth format. Sides, compass directions and neighbour order are derived from your outlines, so it can be graded directly. Rewritten on every save. |
| `status.csv` | One row per image: status, last save, room count and, for finished images, how the model's draft scored against your correction |

**Status:**
- **todo:** nothing yet.
- **draft:** the model's draft is ready.
- **in progress:** you saved.
- **done:** you pressed *Mark done*.

Done images get a ✓ in the list. The list header shows how many are done and the model's average score on them.

## Editing

**Modes:**

| Mode | Key | What it does |
|---|---|---|
| Select | `V` | Click a room to select it.<br>Drag a corner to move it; it snaps to nearby corners of other rooms, hold Alt to stop snapping.<br>Click a small square on an edge to add a corner.<br>Shift-drag a room to move it.<br>Drag the background to pan; scroll to zoom. |
| Draw room | `R` | Click the corners. Click the first corner, press Enter or double-click to finish.<br>Backspace removes the last corner; Esc cancels. |
| Connect | `C` | Click a room, then its neighbour: a door. Hold Shift for an open connection with no wall and no door.<br>Click outside any room, or press `E`, for a door to the outside. |

**Other keys:**

| Key | Action |
|---|---|
| `1`–`9`, `0` | Set the type of the selected room, or of new rooms |
| `K` | Switch the selected connection between door and open |
| `Delete` | Remove the selected corner or connection |
| `Shift-Delete` | Remove the selected room |
| `S` | Save; it also autosaves every 30 s |
| `D` | Mark done, then go to the next unfinished image |
| `[` / `]` | Previous / next image |
| `G` | Show the model's draft as dashed outlines |
| `F` | Fit the plan to the window |
| `Cmd-Z` / `Shift-Cmd-Z` | Undo / redo |

**Connections:**
- Each connection has a marker. A circle is a connection between rooms; a square is a connection to the outside. Filled means a door, hollow means open.
- Drag a marker to the actual doorway. Its position decides which side of each room the link goes on.

**Room types:**
- The menu offers the 14 types the model knows.
- Add others with `--types` or the *other type…* box. The model can't produce those types until it's retrained with them.

**Checks:** each save lists problems to look at: outlines that cross themselves, rooms with fewer than 3 corners, and rooms with no connection.

## Notes

- **Only this machine can reach the server:** it listens on 127.0.0.1. Stop it with Ctrl-C; your work is saved on every save.
- **Image size:** `draft.py` shrinks each image to 1,024 px on its long side, the size the model was trained on. Coordinates are stored relative to the image (0–1000), so this doesn't affect the saved answers.
- **The model is weakest on large plans** (14+ rooms) and has rarely seen hallways labelled as such; it tends to say `room` or `entry`. Splitting big plans into pieces of about 10–30 rooms helps.
- **Self-test:** `http://localhost:8770/?selftest=1` simulates clicks and **edits and saves the first image**. Only use it on a scratch folder.
- **Tests:** `pytest tests/test_annotator.py` checks that converting ground truth to the editable form and back reproduces it.

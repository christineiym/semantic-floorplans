# Where to put plan images for correction (human in the loop)

Everything lives under `hitl/` at the top of the repo. That folder is in `.gitignore`, so images and annotations stay on this Mac and never go into git. The tool's controls are described in [README.md](README.md).

```
semantic-floorplans/
└── hitl/
    ├── sources.csv                  (optional) one row per plan: where it came from, permission/licence, notes
    ├── originals/                   ① put your full plan images here: never edited
    │   ├── school_a.png
    │   └── office_b.jpg
    ├── zoom_test/                   ② step 1: a few plans, each cut several ways (made by make_crops.py)
    │   ├── school_a/
    │   │   ├── 1x1/                 the whole plan, as one image
    │   │   │   ├── school_a__1x1.png
    │   │   │   ├── tiles.json       where each tile sits in the original
    │   │   │   └── annotations/     drafts (draft.py) and corrections (serve.py)
    │   │   │       ├── school_a__1x1.draft.json
    │   │   │       ├── school_a__1x1.edit.json   ← the one plan you correct in step 1
    │   │   │       └── school_a__1x1.json
    │   │   ├── 2x2/                 4 overlapping tiles
    │   │   │   ├── school_a__2x2_r1c1.png … school_a__2x2_r2c2.png
    │   │   │   ├── tiles.json
    │   │   │   └── annotations/     drafts only
    │   │   └── 3x3/                 9 overlapping tiles
    │   ├── zoom_scores.csv          one row per tile (made by zoom_report.py)
    │   └── zoom_summary.csv         one row per plan and grid
    └── pilot/                       ③ step 2: the chosen crops of ~5 plans (about 20 images), in one flat folder
        ├── school_a__2x2_r1c1.png
        ├── …
        ├── tiles.json
        └── annotations/             drafts, your corrections and status.csv
```

**Naming rules:**
- A plan's file name becomes its id. Use letters, digits, `-` and `_`, and don't use `__` (two underscores), which separates plan from tile.
- Images can be `.png`, `.jpg` or `.jpeg`. The highest resolution you have is best: the scripts shrink when needed, but can't add detail.
- One floor per image. Crop multi-floor sheets into one image per floor before putting them in `originals/`.
- In `sources.csv`, note where each plan came from and whether you may use it. Annotations made from these images inherit the image's terms.

## Step 1: zoom/crop test (2–3 plans)

**What the CubiCasa crop test found** (main report, "Crop test"): on CubiCasa-sized plans at 1,024 px, whole plans drafted best.
- Tiles lost room types (context) and hid connections that cross the cuts.
- Tiles only helped a plan too big for one answer.
- Enlarging small tiles (zoom ×2.7) helped them, but not enough to beat the whole plan.

So start from the whole plan, and test cutting on your own plans only if they're much larger, denser or higher-resolution than CubiCasa's, or if their whole-plan drafts get cut off.

**Question:** how much of a plan should the model see at once?
- The model was trained on whole CubiCasa plans of about 5–25 rooms, shown at 1,024 px.
- Bigger, denser plans get less accurate and can run out of room in the answer.
- Cutting a plan into tiles gives fewer rooms per image and, on a large scan, more detail per room. But cuts split rooms, and the model then sees a tile's edge, not the building's outside.

**Which plans:** choose 2–3 that look like the rest of your set, including at least one large or crowded one.

1. **Put the plans in `hitl/originals/`.**
2. **Cut each one three ways:** whole, 2×2 and 3×3, with 15% overlap between neighbouring tiles.
   ```bash
   .venv/bin/python tools/annotator/make_crops.py hitl/originals/school_a.png hitl/originals/office_b.png
   ```
   - The output prints each tile's "detail" relative to the whole plan. A large scan cut 2×2 shows rooms at about twice the detail.
   - If an original is already small (about 1,024 px or less), tiles gain no detail, only fewer rooms. To test true zoom on such plans, add enlarged versions of the tiles:
     ```bash
     .venv/bin/python tools/annotator/make_crops.py hitl/originals/school_a.png --grids 2x2,3x3 --upscale   # -> 2x2up/, 3x3up/
     ```
   - Other grids work too, for example `--grids 1x2,2x1` for long, narrow plans, and `--overlap 0.25`.
3. **Draft every tile with the model.** It takes about 1–1½ minutes per tile, so roughly 20–30 minutes per plan for 1 + 4 + 9 tiles. It's safe to stop and re-run.
   ```bash
   for d in hitl/zoom_test/*/*/; do .venv-mlx/bin/python tools/annotator/draft.py --folder "$d"; done
   ```
4. **Correct only the whole plan:** the `1x1` image of each plan.
   ```bash
   .venv/bin/python tools/annotator/serve.py --folder hitl/zoom_test/school_a/1x1
   ```
   This one correction is the reference for every tile, so the tiles themselves never need correcting. Make it complete: every room, and every connection, with its marker on the doorway.
5. **Score:**
   ```bash
   .venv/bin/python tools/annotator/zoom_report.py
   ```
   For each plan and grid, it reports:
   - the region grade (primary) and one-to-one grade, averaged over tiles;
   - the share of the plan's rooms that at least one tile gets right;
   - rooms too big for the tiles;
   - cut-off answers and drafting time.

   **How tiles are scored:**
   - The reference is clipped to each tile. A room at least half inside the tile is expected there.
   - A sliver of a room cut off by the edge is ignored, in the reference and in the answer.
   - Connections to the outside aren't scored for tiles.
6. **Look at the drafts too:** run `serve.py --folder hitl/zoom_test/school_a/2x2` and press `G` to see each draft. The numbers say how good a draft is; looking shows how much work it would be to fix.

**Choosing:** take the largest tile that keeps scores near the best grid's. Larger tiles mean fewer cuts, fewer rooms annotated twice in overlaps, and fewer images. Different plan sizes may need different grids: say, whole for small plans and 2×2 for large ones.

## Step 2: pilot set (~5 plans, ~20 images)

1. **Put the pilot plans in `hitl/originals/`** (the step-1 plans can be among them).
2. **Cut them with the chosen grid** into one flat folder:
   ```bash
   .venv/bin/python tools/annotator/make_crops.py hitl/originals/{school_a,office_b,clinic_c,library_d,lab_e}.png --grids 2x2 --into hitl/pilot
   ```
   - Hand-cut crops work too: for example one wing of a building per image. Put them straight into `hitl/pilot/` as `<plan>__<piece>.png`.
   - These have no `tiles.json`, so it isn't recorded where they sit in the plan.
3. **Draft and correct:**
   ```bash
   .venv-mlx/bin/python tools/annotator/draft.py --folder hitl/pilot
   .venv/bin/python tools/annotator/serve.py --folder hitl/pilot
   ```
   Each tile is corrected as its own image. A room in an overlap appears in two tiles, and is corrected in both.

## Notes

- **Which model drafts:** `draft.py` uses the 4-bit-matched merge, `checkpoints/qwen3.5-4b-floorplan-nf4-mlx`, by default. On the test set it scores the same as the 3080 model; the older plain merge scored lower (`reports/mac_vs_3080.md`). Use the same model for every variant of the zoom test.
- **One model run at a time:** drafting while another model run uses the Mac slows both down.
- **Joining tiles back into a whole-plan graph** (merging rooms seen in two tiles) isn't built yet. The pilot doesn't need it.

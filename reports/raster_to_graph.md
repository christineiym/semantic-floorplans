# Raster-to-Graph as a non-VLM baseline (Phase 4, step 4)

**Verdict: not usable as a baseline as it stands, and not worth adapting now.** The review took about 40 minutes of the 1-hour budget.

## What it is

`~/Raster-to-Graph` is the official code for Hu et al., *Raster-to-Graph* (Eurographics 2024), licensed GPL-3.0. Its checkpoint `checkpoint0299.pth` is already on disk.

**What it predicts:**
- Wall junctions and wall segments, built up autoregressively as a graph.
- Room semantics attached to the wall edges, in 11 classes: living room, kitchen, bedroom, bathroom, restroom, balcony, closet, corridor, washing room, PS, outside.
- No doors, windows or openings.

**What it's trained on:** LIFULL HOME'S Japanese rental floor plans, preprocessed to centered 512 × 512 images. The CUDA deformable-attention kernel is needed for training.

## Can it run here?

Yes, on CPU, at about 1.3 s per image, after I patched a scratch copy. Your checkout and its venv are untouched.
- The deformable attention now uses the repo's own pure-PyTorch fallback.
- The device is set to CPU.
- The checkpoint loads with `weights_only=True`, allowlisting only `argparse.Namespace`.
- `Image.ANTIALIAS` is replaced with `Image.LANCZOS`.
- Your existing venv's OpenCV is broken: it links an ffmpeg version Homebrew no longer has.

## How it does on CubiCasa

I tried 4 test plans, cropped to the plan and padded to a centered 512 × 512:
- **Three** (two architectural drawings, and even the simplest clean studio, `high_quality/14892`) gave **empty predictions**: no junctions above threshold.
- **The fourth** gave a wall graph that only loosely follows the plan, with almost every room labelled "no type".

That's a large domain gap. Its Japanese rental plans don't look like Finnish architectural drawings.

## Why adapting it isn't worth it now

- **It can't produce our edges.** It has no doors or openings, so a converter could fill in rooms, polygons and types, but never doors, openings, side order or directions. At best it would be a room-detection baseline (`room_f1`, `room_miou`, `type_acc`).
- **Retraining is expensive.** It would need CubiCasa converted to its junction-graph annotation format, a 300-epoch training run on a CUDA GPU, and the compiled CUDA kernel.
- **Total cost:** roughly 1–2 days of work plus GPU time, for a baseline that covers only part of the task.

**Recommendation:** use the zero-shot VLMs and the oracle as baselines. If a room-detection-only reference is ever needed, CubiCasa's own multi-task model (`floortrans`), which is trained on this exact dataset, is a better candidate than Raster-to-Graph.

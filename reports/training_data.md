# Training data (Phase 3)

**Status:** done on 2026-12-22. The fine-tuning file has 41,450 records, and every one passes validation. The test and validation benchmarks are generated. No paid calls were made.

## What's in it

| Set | Command | Images | Plans | Notes |
|---|---|---|---|---|
| train | `export-train` | 41,580 (41,450 in `sft.jsonl`) | 4,158 | every non-excluded train plan × 2 styles × 5 augmentations |
| val | `generate --reps 10` | 60 | 30 | paired by style, 10 per difficulty × style |
| test | `generate --reps 25` | 150 | 75 | paired by style, 25 per difficulty × style; 1,824 ground-truth rooms |

The training split by difficulty is 15,720 small, 11,880 medium and 13,980 large. The files are in `runs/` (8.6 GB for train), which is kept out of git.

**Commands to rebuild everything:**

```bash
python scripts/run_benchmark.py export-train --root data/cubicasa5k --split train --out runs/train          # ~9 min, 12 cores
python scripts/run_benchmark.py sft --out runs/train --max-tokens 6144 --tokenizer checkpoints/qwen3.5-4b-tok
python scripts/run_benchmark.py generate --root data/cubicasa5k --split test --reps 25 --out runs/test
python scripts/run_benchmark.py generate --root data/cubicasa5k --split val  --reps 10 --out runs/val
python scripts/check_sft.py runs/train/sft.jsonl
python scripts/token_lengths.py --sft runs/train/sft.jsonl --model checkpoints/qwen3.5-4b-tok
```

## How it's built

- **Every sample.** `export-train` walks the whole split. `generate` caps each bin to the smallest one, which suits a balanced test set but would throw away most training plans. `export-train` writes the same files and `items.csv` columns as `generate`, plus an `augment` column, so `sft.py` works unchanged.
- **One renderer.** Image rendering and ground-truth writing now live in `generator.write_example`, which both `generate` and `export-train` call.
- **Render styles.**
  - Training uses `original` and `clean`; validation and test are exactly what `generate` produces.
  - The clean renderer now draws a doorway with no leaf as a plain gap, so the image agrees with its `|` label.
- **Augmentation, at the SVG level** (`floorgraph/augment.py`).
  - The transforms are rotation by 90°, 180° and 270°, and a left–right mirror.
  - Every polygon in `model.svg` is transformed, and the result is parsed again. Sides, compass directions and clockwise order are always recomputed from the transformed geometry, never carried over.
  - The original PNG is downsized first, then rotated to match. That avoids writing about 25 GB of full-size rotated copies.
- **Training targets** (`sft.sft_target`, option A, decided 2026-12-22):
  - Every room gets a `type_confidence`: 1.0 for annotated types.
  - Rooms that are `unknown` in ground truth (CubiCasa "Undefined") train as `room` with confidence 0.3, and their ids and all links to them are renamed to `room_<n>`.
  - The ground-truth files used for grading keep `unknown`.
- **Synthetic warm-up:** skipped. 41k real examples is plenty for a first SFT run, and synthetic plans look nothing like real scans.

## How it was checked

1. **Unit tests:** 72 pass.
   - Synthetic plans under each transform: the re-parsed graph must be exactly the transformed graph. That means the same rooms, edges and kinds, side directions rotated (or mirrored), and clockwise neighbour order kept (or reversed for the mirror).
   - `export-train` end-to-end, and the SFT relabeling.
2. **Real plans** (`scripts/check_augment.py`, 200 plans × 4 transforms):
   - Identical rooms, edges and edge kinds.
   - Neighbour order correct in all 9,260 rooms.
   - 8 rooms (0.09%) get one short extra side in one orientation; see the addendum in `parser_validation.md`.
3. **Every record of `sft.jsonl`** (`scripts/check_sft.py`): images exist; the answer parses; ids are unique and match `<type>_<n>`; types are visual types only; confidence is in 0–1; there's one side per vertex; directions are valid; coordinates are in 0–1000; and every link names a room in the answer. **0 problems in 41,450 records.**
4. **By eye:**
   - Ground truth drawn over one plan's 5 augmentations and a clean render.
   - 6 random training records drawn straight from `sft.jsonl` onto their images.
   - Everything lines up, including the rotated and mirrored records.
5. **Oracle:** `oracle:0` scores 1.0 on every metric on the test set.

**The checks found three more ground-truth problems, now fixed.** Details are in the addendum to [parser_validation.md](parser_validation.md):
- **Rooms outside the image.** In 1,750 records, some coordinates fell outside 0–1000. Room polygons are now clipped to the image, and rooms less than half visible are dropped.
- **Misaligned annotations.** A new alignment check found 6 train plans whose whole annotation is shifted off the drawing, and they're now excluded. This takes the exclusion list from 48 to 55, including one validation plan affected by the clipping. **This goes beyond the 48 exclusions you approved; say if you'd rather keep them.**
- **Spikes from sliver edges.** 2,112 rooms had a fake side; 4 remain.

## Sequence length (Qwen3.5-4B tokenizer and image processor)

The model is `Qwen/Qwen3.5-4B`: Apache-2.0, not gated. Only its tokenizer and processor configs were downloaded, to `checkpoints/qwen3.5-4b-tok/`. The image processor uses 16 px patches merged 2×2, so one image token covers 32 × 32 px.

Measured on 3,000 random training records:

| | p50 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|
| answer (target) | 1,207 | 2,446 | 2,835 | 3,771 | 4,676 |
| image | 738 | 962 | 994 | 1,026 | 1,026 |
| total (+ 604 prompt tokens) | 2,554 | 3,748 | 4,200 | 5,185 | 6,055 |

- **About 116 answer tokens per room.**
- **Recommended `cutoff_len`: 6144.** It covers everything left in `sft.jsonl`. The 130 longer records (13 very large plans × 10 variants) were dropped, not truncated, since truncated JSON teaches the model to stop mid-answer. They're listed in `runs/train/sft.jsonl.dropped.json`.
- **p95 is moderate (2.8k), so I haven't changed the output format.** If memory gets tight, dropping `dir` saves 18% of answer tokens and a 0–100 coordinate grid saves 9%. Both change what the model learns, so I'd ask first.
- **At inference,** `max_tokens` should be at least 5,000 for the answer. The largest test plans need about 4,700.

## Notes for later phases

- **Thinking mode.** Qwen3.5's chat template turns thinking on by default. Training records render with an empty `<think></think>` block, which matches `enable_thinking=False`. Serving the fine-tuned model (vLLM: `chat_template_kwargs={"enable_thinking": false}`) and the zero-shot Qwen baseline must both use that setting. Otherwise the model reasons at length first, which costs time and, on paid APIs, money.
- **Generic `room` dominates.** It's the most frequent type in training (110k room instances), because Undefined, UserDefined and plain "Room" all map to it. `hallway` is rare (1,330) and `stairs` never occurs. Hallways and stairs are hiding in Undefined.
- **Larger test set possible.** The test set uses 75 of the 395 test plans. With the tercile bins, `--reps` could go up to 115 per bin, but paid baselines cost proportionally more.

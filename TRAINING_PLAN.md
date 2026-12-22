# Training plan: CubiCasa5K → semantic floor graph VLM

Instructions for Claude Code. Read this file and `README.md` before doing anything. Work through the phases in order, and stop at each **CHECKPOINT** to report to Christine and wait for her go-ahead.

## Ground rules

- **No publishing.** Never push this repo, upload data or weights (no Hugging Face Hub, no W&B public projects), or share results anywhere. Local commits at milestones are fine.
- **No messages to anyone.** If something needs to go to a person, write a draft and tell Christine.
- **Don't spend money without approval.** API calls (OpenRouter) and GPU rentals each need a budget approved at a checkpoint first.
- **Keep large files out of git.** Add `.gitignore` entries before downloading: `data/`, `runs/`, `checkpoints/`, `*.safetensors`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`.
- **License.** CubiCasa5K is CC BY-NC 4.0. Research use only, and cite Kalervo et al. 2019.
- **Reports.** Write them as local Markdown or HTML under `reports/`, not as hosted artifacts.
- **When unsure, ask.** If a choice changes what gets trained or what it costs, ask rather than guess.

## What already exists (see README.md)

- `src/floorgraph/`:
  - `cubicasa.py` turns `model.svg` into a graph: room nodes with polygons, door and open edges, clockwise sides with compass directions.
  - `generator.py` is a sightline Generator that renders images and writes ground truth.
  - `grader.py` scores room IoU matching, edges, door vs. open, directions, and cyclic order.
  - `models.py` has `OpenRouterModel` and `OracleModel`.
  - `sft.py` exports fine-tuning JSONL.
  - `synth.py` makes synthetic samples in CubiCasa's format.
  - `viz.py` draws parser overlays.
- 49 tests pass, but **only on synthetic data**. The parser has never seen real CubiCasa5K, so Phase 2 is not optional.
- Sibling checkouts may exist on this machine: `~/sightline`, `~/buildLang`, `~/Raster-to-Graph`. Prefer them over cloning.

## Phase 0: Environment

1. Create a venv (Python ≥3.10). Then install:
   - `pip install -e ../sightline"[ollama,openai]"`, falling back to `git+https://github.com/christineiym/sightline` if the sibling checkout isn't there. Both extras are required, because `sightline.models` imports `ollama` and `openai` at class-definition time.
   - `pip install -e ".[test]"`
2. Run `pytest tests`. All 49 tests should pass.
3. Add the `.gitignore` above and make an initial local commit of the existing code.
4. Record the hardware in `reports/env.md`: `nvidia-smi` (if present), the output of `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"`, free disk space, and RAM. Christine's laptop is an Apple-silicon Mac. It's fine for data prep, evaluation plumbing and tiny smoke tests, but **not for real VLM training** (see Phase 5).

## Phase 1: Download CubiCasa5K

- **Source:** Zenodo record 2613548, file `cubicasa5k.zip` (5.5 GB). URL: `https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1`. MD5: `0ce0b203d1e3c125b51087b219bd23b9`.
- Download to `data/` with `curl -L -C -` so it can resume. Verify the MD5, then unzip.
- Find the dataset root: the folder that contains `train.txt`, `val.txt` and `test.txt`. Each line in those files is a relative folder like `/high_quality_architectural/2003/`, and each such folder holds `F1_scaled.png`, `F1_original.png` and `model.svg`. Write the root path into `reports/env.md`.
- Count the lines in each split and confirm every listed folder exists.

## Phase 2: Validate the parser on real data (most important phase)

The ground truth is only as good as `cubicasa.py`, which was written against CubiCasa's own loader (`floortrans/loaders/house.py`) but never run on the real files.

1. Write `scripts/parse_report.py`. For every sample in all three splits, it should:
   - run `parse_sample`;
   - record node count, edge count by kind, number of exterior doors, floors, warnings and exceptions;
   - save everything to `data/parse_stats.csv`.
2. Summarize the stats in `reports/parser_validation.md`:
   - samples that fail to parse;
   - the share of samples with dropped-door warnings or overlap warnings;
   - samples with zero exterior doors;
   - isolated rooms, meaning nodes with no edges;
   - room-count distribution, to check whether the difficulty bins in `generator.DIFFICULTY_BINS` still make sense (rebalance them if not).
3. Make overlays with `python -m floorgraph.viz` for about 30 samples: 10 random per difficulty bin, plus the 10 worst by warning count. **Look at every one of them yourself.** Check that:
   - the room polygons line up with the image;
   - each door edge connects the rooms it actually joins;
   - open edges appear only where there is truly no wall;
   - side 0 (drawn thick) is the most north-facing side.
4. Known risks to check first:
   - **SVG/PNG alignment.** CubiCasa's loader uses `F1_scaled.png` dimensions for SVG coordinates. If the overlays are offset or scaled, look for `transform` attributes or a `viewBox` in `model.svg`.
   - **Door geometry.** Door polygons may not be clean rectangles, may have more than 4 points, or may sit off the wall line. Tune `probe_offsets`.
   - **Fragmented or nested spaces.** Overlapping space polygons, such as a closet inside a bedroom, or large rooms split into pieces.
   - **Open-plan thresholds.** Tune `touch_tol` and `min_open_len`.
   - **Multi-floor samples.** Check what the `Floor` grouping actually looks like in the real SVGs.
   - **Space classes.** Unmapped classes in `schema.CUBICASA_TYPE_MAP`. List every class seen, with counts, and propose mappings.
5. Fix what you find. For each fix, add a regression test, using a small real SVG snippet if it is short enough to include. Re-run steps 1–3 until the overlays look right.

**CHECKPOINT A.** Show Christine:
- the validation report;
- 6–8 representative overlays;
- the parameter values you settled on;
- any samples you propose to exclude, with reasons.

Don't build training data until she agrees the ground truth looks right.

## Phase 3: Build the training data

1. **Fix a gap first.** `generate` caps repetitions to the *smallest* difficulty bin, which suits a balanced test set but would drop most training samples. Add a command (for example `export-train`) that walks **every** sample in a split directly. It should reuse `CubiCasaGenerator.generate_image` for rendering and ground truth, and write the same `items.csv` columns, so that `sft.py` works unchanged.
2. **Render styles.** Use both `original` and `clean` for train. Keep val and test exactly as `generate` produces them, so they stay paired by style.
3. **Augmentation (train split only).** Rotate by 90°, 180° and 270°, and mirror. Do it **at the SVG level**: transform every polygon in `model.svg` (and the PNG to match), then re-parse. Re-parsing recomputes sides, directions and clockwise order, so the labels stay consistent. Mirroring reverses clockwise order, and re-parsing handles that. Never rotate the image alone while keeping the old labels.
4. **Measure target length.** Tokenize the minified JSON targets with the chosen model's tokenizer and report the p50, p95 and max token counts. Set the training max length to cover p99 (image tokens + prompt + target). If p95 is very long, raise it with Christine before training: options include rounding coordinates to a coarser grid or dropping `dir` (it can be derived from the polygon).
5. **Synthetic warm-up (optional).** `floorgraph.synth` can produce unlimited clean samples. Keep them at 20% or less of the mix, or use them only as a short warm-up stage.
6. Export with `run_benchmark.py sft` (format: `messages` + `images`, with an `<image>` placeholder). Check a few records by hand.

## Phase 4: Baselines (before any training)

1. Generate the test benchmark:
   ```
   python scripts/run_benchmark.py generate --root <root> --split test --reps 25 --out runs/test
   ```
   Also generate a smaller `runs/val` for checkpoint selection.
2. Run `oracle:0` and `oracle:0.3` to confirm the pipeline works on real data (`oracle:0` must score 1.0).
3. **Zero-shot baselines.**
   - Through OpenRouter (key in `OPENROUTER_API_KEY`; `OpenRouterModel` logs tokens and cost to `usage_*.jsonl`): one strong frontier VLM and the base model you plan to fine-tune.
   - Locally, the base model through a vLLM OpenAI-compatible server (see Phase 6 for wiring).
4. If `~/Raster-to-Graph` exists, read it and judge whether it can serve as a non-VLM baseline, which would need an output converter to the task format. Report back; don't sink more than an hour into it.

**CHECKPOINT B.** Before any paid API calls, give Christine:
- the item count;
- estimated tokens and cost per model, using a few calls on 3 items to estimate;
- the models you propose.

Run the baselines only after she approves a budget.

## Phase 5: Model choice and training

### Recommendation

**Start with Qwen3.5-4B, LoRA SFT. Scale to Qwen3.5-9B if 4B plateaus.**

Why:
- **License and support.** Qwen3.5 small models (0.8B/2B/4B/9B, released March 2026) are open-weight under Apache 2.0, natively multimodal, and supported by the major fine-tuning stacks (LLaMA-Factory, ms-swift, TRL, NeMo AutoModel).
- **Closest prior work.** FloorplanVLM (arXiv 2602.06507) fine-tuned Qwen2.5-VL-3B to emit floorplan structure as JSON:
  - JSON beat a Python-DSL output format.
  - Clean, pixel-aligned targets mattered most.
  - A GRPO stage after SFT gave the largest single gain (validity 90% → 96%), using a reward gated on the outer boundary IoU before rewarding interior structure.
  - This repo's task (rooms + ordered topology) is a close cousin, so the same recipe should transfer.
- **Data size.** CubiCasa5K has about 4.2k training plans, which is small. A 4B model with LoRA plus augmentation is the right size to start with. Their data scaled log-linearly up to 2M samples, so data, not model size, will likely be the bottleneck.

Confirm the exact Hugging Face model IDs and that your installed framework version supports them before writing configs. If support is missing, fall back to Qwen2.5-VL-3B/7B, which is supported everywhere.

### Hardware

- **Laptop (Apple silicon):** use it only for a smoke test, such as 20 steps on 50 examples, via MLX-VLM if it supports the model, or skip this entirely.
- **Real training needs a CUDA GPU:** 4B LoRA fits on one 24–48 GB GPU; 9B LoRA wants 48–80 GB.
- If no GPU is available locally, prepare everything (configs, a launch script, a data tarball manifest), then stop and ask Christine where to run it: lab cluster, university HPC or a cloud GPU. Don't rent anything yourself.

### Stage 1: SFT

Use LLaMA-Factory or ms-swift; `sft.jsonl` already matches their format. Starting points, to adjust after the smoke test:
- LoRA on the language model (r 64, alpha 128) plus the vision-language merger/projector; vision tower frozen at first.
- Learning rate 1e-4 with cosine decay and 3% warmup; bf16; 3 epochs over the augmented train set.
- Image longest side 1024, matching `--max-side`.
- Evaluate on `runs/val` with the grader every epoch, and keep the best checkpoint by mean `edge_f1` and `room_f1`, not by loss.

### Stage 2: GRPO (only after SFT is solid)

Use `grader.grade_pair` as the reward. FloorplanVLM's gating is a good template:
- `0.1 × parse_ok`
- `+ 0.4 × room_f1 × room_miou`
- `+ α × 0.5 × mean(edge_f1, order_acc, dir_acc)`, where α rises from 0 to 1 as room F1 goes from 0.3 to 0.7, so topology is only rewarded once rooms are found.

Group size 8 and KL 0.01 are reasonable starting values. ms-swift and TRL both support GRPO for Qwen VLMs; check the version.

**CHECKPOINT C.** Before any training run longer than about an hour, show Christine:
- the smoke-test results (loss going down, sample outputs that parse);
- the config;
- the hardware;
- the expected wall-clock time.

## Phase 6: Evaluate the fine-tuned model

- Serve the merged model or adapter with vLLM: `vllm serve <path> --port 8000`.
- `OpenRouterModel` accepts `base_url`, so point it at the server: `base_url="http://localhost:8000/v1"` with any API key. Add a `vllm:<name>` option to `make_model` in `scripts/run_benchmark.py` that does this. The cost field will be empty for local runs.
- Run and grade `runs/test` the same way as the baselines.
- Write `reports/results.md` (or a local HTML file) with:
  - metrics by difficulty × render style for each baseline and each checkpoint;
  - 5 good and 5 bad predictions, as overlays of the predicted graph next to ground truth (extend `viz.py` to draw a task-format prediction);
  - an error breakdown: rooms missed vs. merged, door vs. open confusions, direction errors.
- Spot-check that some predicted `.bl` files in `runs/test/pred_*` parse with buildLang: `tools/validate_buildlang.sh ../buildLang <files>`.

## Things to know about the code

- `Model.run_test` appends to its output CSV. The grader keeps the last answer per item, but delete stale outputs before re-running a model.
- `items.csv` has one row per ground-truth room. Use `id_column="img_index"` and `image_column="image_path"`.
- Hallways are nodes with ordered sides (as in buildLang), not edges. Keep that unless Christine says otherwise.
- Lengths and metric distances are intentionally out of scope for now.

# Floor-plan VLM: GPU probe and training

**Training (4B, one epoch): jump to [Training](#training).** The probe sections below were the first step.

This folder tests whether this machine's GPU can fine-tune the floor-plan model, and how long a full run would take. It tries two setups:

- **4b-q4:** Qwen3.5-4B, with the language model loaded in 4-bit.
- **2b-bf16:** Qwen3.5-2B at full precision (bf16).

For each setup, the probe does three things:

- runs a few real training steps and measures their speed;
- tries the longest training examples, to find the longest one that fits in memory;
- writes 256 tokens of an answer, to measure generation speed.

Nothing is uploaded. The only network use is installing packages and downloading the two public models from Hugging Face. No login is needed.

Tested for: Ubuntu 24.04, an NVIDIA RTX 3080 (10 GB), driver 580 (CUDA 13.0), and about 57 GB of free disk.

## Time and disk

| Step | Time | Disk |
|---|---|---|
| `setup.sh` | 5–15 min | about 8 GB (`.venv`) plus uv's cache |
| `download_models.sh` | depends on the connection | 13.5 GB (`models/`) |
| `probe.py` | about 20–40 min | under 1 MB of results |

## Commands

Run these one at a time. Each is safe to re-run if it stops partway.

```bash
# 0. Unpack (in the folder where you copied the .tar.gz)
tar xzf floorplan_gpu_probe.tar.gz
cd floorplan_gpu_probe

# 1. Check for a C compiler (Triton, used by the fast attention kernels, needs one)
gcc --version || sudo apt install -y build-essential

# 2. Install Python 3.12 and the pinned packages into ./.venv, then check the setup.
#    Expected result: "ALL REQUIRED CHECKS PASSED". The models show WARN until step 3.
./setup.sh

# 3. Download the models (about 13.5 GB; re-run to resume)
./download_models.sh

# 4. Check again: everything should now pass
.venv/bin/python check_env.py

# 5. Run the probe. Close other programs that use the GPU first (games, browsers with
#    GPU video, other training). The login screen alone is fine.
.venv/bin/python probe.py 2>&1 | tee probe_log.txt
```

**Send back `probe_summary.txt`.** If anything failed, also send `probe_log.txt` and the output of `check_env.py`.

## If something goes wrong

| What you see | What to do |
|---|---|
| `setup.sh` stops with "gcc not found" | Run `sudo apt install -y build-essential`, then run `./setup.sh` again. |
| `check_env.py` says FAIL for `flash-linear-attention kernel` | Run the uninstall command it prints, then run `check_env.py` again. Training then uses a slower PyTorch path. The probe still runs and measures how much slower. |
| `check_env.py` says FAIL for `CUDA visible to PyTorch` | Check that `nvidia-smi` works. If it does, send me the `check_env.py` output. |
| One setup fails in `probe.py` | The other one still runs. The summary shows the error line. Send the log. |
| `OUT OF MEMORY` in the probe log | Not a failure: this is what the probe is measuring. It stops trying longer examples for that setup and moves on. |
| 2b-bf16 runs out of memory even on median examples | Also try `.venv/bin/python probe.py --configs 2b-q4` and send both summaries. |
| Disk is getting full | `uv cache clean` frees uv's download cache after setup. You can delete `models/` once we've decided which model to use. |

## Optional extra runs

Only run these if the main run worked and you have time. Each takes 10–20 minutes. Send the summaries.

```bash
# A smaller LoRA (rank 32 instead of 64): less memory and slightly faster
.venv/bin/python probe.py --configs 4b-q4 --lora-r 32
cp probe_summary.txt probe_summary_r32.txt
```

## Files

- `probe.py`: the probe.
- `train_lora.py`: the trainer. The probe uses the same code, so its numbers apply to the real run.
- `train.sh`, `stop.sh`, `status.sh` (with `status.py`), `smoke_test.sh`, `_run_training.sh`: start, stop and monitor training.
- `predict.py`, `predict.sh`: write answers in the grader's format.
- `check_env.py`: environment checks.
- `setup.sh`, `requirements.txt`, `download_models.sh`: installation, with pinned versions and model revisions.
- `probe_data/`: 15 training examples, chosen by length, and 2 validation images. `stats.json` holds the size of a full training epoch (41,450 examples, 114M tokens), which the probe uses to project training time.

## Training

Training uses Qwen3.5-4B, loaded in 4-bit, for 1 epoch over 41,450 examples. That's 2,591 optimizer steps of 16 examples each, and it takes **about 28–30 hours** on the RTX 3080. It runs in the background: you can close the terminal or log out, and `./status.sh` shows how it's going at any time.

### 1. Unpack (in the existing `floorplan_gpu_probe` folder)

Copy `floorplan_code.tar.gz` (small) and `floorplan_data.tar` (about 7.4 GB) to your home folder. Then:

```bash
cd ~/floorplan_gpu_probe
tar xzf ~/floorplan_code.tar.gz      # new scripts; replaces the probe's copies
tar xf ~/floorplan_data.tar          # creates data/ (about 7.4 GB)
rm ~/floorplan_data.tar              # frees 7.4 GB once unpacked
rm -rf models/qwen3.5-2b             # optional: frees 4.6 GB (only the 4B model is used)
.venv/bin/python check_env.py        # the data lines at the end should all say PASS
```

### 2. Smoke test (5–10 minutes)

```bash
./smoke_test.sh
```

This runs the real code on 48 examples: it trains, saves a checkpoint, resumes from it and writes one answer. It must end with **`SMOKE TEST PASSED`**. If it doesn't, send me its output before starting the long run.

### 3. Start training

```bash
./train.sh
```

The first step takes about a minute while the GPU kernels compile. After that, each optimizer step takes about 35–40 seconds.

### 4. Check on it

```bash
./status.sh                # once
watch -n 60 ./status.sh    # refresh every minute (Ctrl-C to leave; training keeps going)
```

`status.sh` shows:

- **Status:** RUNNING, FINISHED, STOPPED, FAILED, or NOT RUNNING (it ended without finishing).
- **A progress bar**, the step number, the time left and the expected finish time.
- **The training loss trend.** It should drift down from about 0.4. Single readings are noisy.
- **Validation loss** every 200 steps (about every 2 hours). The checkpoint with the lowest validation loss is kept as `best_val_loss`.
- **The last checkpoint** (saved every 50 steps, about every 30 minutes). That's how far back you lose progress if something crashes.
- **GPU** use, memory and temperature, and free disk space.
- **If something went wrong:** the error, the last lines of the log and what to do.

A desktop notification also pops up when training finishes or fails, if your desktop supports it.

| What you see | What it means / what to do |
|---|---|
| `RUNNING` | All fine. |
| `WARNING: no progress for over 20 minutes` | It may be stuck. Look at the log lines. If nothing moves, run `./stop.sh --now`, then `./train.sh`. |
| `NOT RUNNING (it ended without finishing...)` | A crash, reboot, power cut or kill. Run `./train.sh`: it resumes from the last checkpoint. |
| `FAILED` with "loss became NaN" | Don't resume. Send `runs/lora_4b/status.json` and `runs/lora_4b/train.log`. |
| `FAILED`, anything else | Run `./train.sh` once to resume. If it fails the same way again, send those two files. |
| `Skipped examples: N` | A few examples ran out of GPU memory and were skipped; this is logged. Training stops by itself if more than 50 are skipped. |
| `Free disk ... WARNING` | Free some space. Checkpoints need about 2 GB at a time, plus 0.5 GB for each kept copy. |
| After a reboot | Log in and run `./train.sh`. |

The computer must not go to sleep while training. `train.sh` blocks sleep automatically when the system allows it. If the log starts with `WARNING: could not block sleep`, turn off automatic sleep in the power settings for the duration.

Light desktop use is fine. Avoid games and other GPU-heavy programs: they compete for the GPU's 10 GB.

### Stop and resume

```bash
./stop.sh        # finishes the current step, saves a checkpoint, exits (can take a few minutes)
./train.sh       # resumes from the last checkpoint
```

### 5. Write the answers (after training finishes)

```bash
./predict.sh     # best checkpoint: 60 validation images (~1.5 h), then 150 test images (~4 h)
./status.sh      # shows prediction progress too
```

If prediction stops partway, run `./predict.sh` again: it continues where it left off. To stop it: `./stop.sh predict`.

Optionally, `./predict.sh base` writes the untuned model's answers on the validation images and then the test images (about 1 h + 2.5 h) for comparison. If validation is already done, it is skipped and only test runs.

### 6. Send back

These are small files; the trained adapters stay on this machine:

```
preds/val_best.csv  preds/test_best.csv  (and preds/val_base.csv, preds/test_base.csv if you ran it)
runs/lora_4b/log.jsonl  runs/lora_4b/status.json  runs/lora_4b/trainer_state.json  runs/lora_4b/train_*.log
```

### Where things are

- `runs/lora_4b/latest/`: the most recent checkpoint (adapter plus optimizer state; the resume point).
- `runs/lora_4b/best_val_loss/`: the adapter with the lowest validation loss. `predict.sh` uses it.
- `runs/lora_4b/step_000400/`, `step_000800/` and so on: permanent copies every 400 steps (about 0.5 GB each).
- `runs/lora_4b/log.jsonl`: every progress line and validation loss.
- `runs/lora_4b/train.log`: the full output of the latest start.
- `runs/lora_4b/DONE` or `runs/lora_4b/FAILED`: end markers. `FAILED` contains the traceback.

## License

The code is MIT (see `LICENSE`). The images in `probe_data/` come from CubiCasa5K: CC BY-NC 4.0, research use only, cite Kalervo et al. 2019 (see `NOTICE`). Don't redistribute them.

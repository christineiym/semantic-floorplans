# Floor-plan VLM: GPU probe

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
- `check_env.py`: environment checks.
- `setup.sh`, `requirements.txt`, `download_models.sh`: installation, with pinned versions and model revisions.
- `probe_data/`: 15 training examples, chosen by length, and 2 validation images. `stats.json` holds the size of a full training epoch (41,450 examples, 114M tokens), which the probe uses to project training time.

## License

The code is MIT (see `LICENSE`). The images in `probe_data/` come from CubiCasa5K: CC BY-NC 4.0, research use only, cite Kalervo et al. 2019 (see `NOTICE`). Don't redistribute them.

"""Progress and health of the training run and of prediction. Run through ./status.sh.

Reads runs/lora_4b/status.json, log.jsonl and the log file, and preds/*.status.json; asks nvidia-smi
about the GPU. Changes nothing.
"""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs", "lora_4b")
PREDS = os.path.join(HERE, "preds")
STALL_MIN = 20  # no progress update for this long while "running" -> warn


def load(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def alive(pid_file):
    try:
        pid = int(open(pid_file).read().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def tail(path, n=25):
    try:
        with open(path, errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except OSError:
        return "(no log)"


def ago(ts):
    s = time.time() - ts
    return f"{s / 60:.0f} min ago" if s < 7200 else f"{s / 3600:.1f} h ago"


def bar(pct, width=40):
    k = int(round(width * pct / 100))
    return "[" + "#" * k + "." * (width - k) + f"] {pct:5.1f}%"


def gpu_line():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
        u, used, tot, temp, pw = [x.strip() for x in q.split(",")]
        return f"GPU: {u}% busy, {float(used) / 1024:.1f}/{float(tot) / 1024:.1f} GB, {temp} C, {pw} W"
    except Exception:
        return "GPU: (nvidia-smi not available)"


def training():
    print("=" * 70)
    print("TRAINING (runs/lora_4b)")
    print("=" * 70)
    st = load(os.path.join(OUT, "status.json"))
    if st is None:
        log_path = os.path.join(OUT, "train.log")
        if alive(os.path.join(OUT, "train.pid")):
            print("Status: STARTING\n" + tail(log_path, 8))
        elif os.path.exists(log_path):
            print("Status: FAILED BEFORE STARTING. Last lines of the log:\n" + tail(log_path, 30))
        else:
            print("Not started yet. Start it with ./train.sh")
        return
    pid = alive(os.path.join(OUT, "train.pid"))
    state = st.get("state")
    log_path = os.path.join(OUT, "train.log")
    logs = []
    try:
        with open(os.path.join(OUT, "log.jsonl")) as fh:
            logs = [json.loads(l) for l in fh if l.strip()]
    except OSError:
        pass
    vals = [(r["step"], r["val_loss"]) for r in logs if "val_loss" in r]
    trains = [r for r in logs if "loss" in r and "of" in r]

    if os.path.exists(os.path.join(OUT, "DONE")):
        verdict = "FINISHED"
    elif state == "failed" or os.path.exists(os.path.join(OUT, "FAILED")):
        verdict = "FAILED"
    elif state == "stopped" and not pid:
        verdict = "STOPPED (on request)"
    elif pid:
        verdict = "RUNNING" if state == "running" else f"STARTING (process {pid})"
    else:
        verdict = "NOT RUNNING (it ended without finishing: crash, reboot, power loss or kill)"
    print(f"Status: {verdict}")

    if trains:
        last = trains[-1]
        pct = 100 * last["example"] / max(1, st.get("n_examples", 1))
        print(bar(pct))
        print(f"Step {last['step']} of {last['of']}  (example {last['example']} of {st.get('n_examples')})")
        upd = last.get("time")
        if upd:
            print(f"Last progress update: {ago(upd)}")
        if verdict == "RUNNING":
            eta = last.get("eta_h")
            if eta is not None:
                fin = dt.datetime.now() + dt.timedelta(hours=eta)
                print(f"Time left: about {eta:.1f} h  (finishes around {fin:%a %d %b %H:%M})")
            if upd and time.time() - upd > STALL_MIN * 60:
                print(f"WARNING: no progress for over {STALL_MIN} minutes. It may be stuck. Look at the log "
                      f"below; if nothing is moving, run ./stop.sh --now and then ./train.sh to resume.")
        # loss trend: average of each tenth of the logged steps so far
        k = max(1, len(trains) // 10)
        trend = [sum(r["loss"] for r in trains[i:i + k]) / len(trains[i:i + k]) for i in range(0, len(trains), k)]
        print("Training loss trend (oldest -> newest): " + "  ".join(f"{x:.3f}" for x in trend[-10:]))
        print(f"Latest: loss {last['loss']:.3f}, grad norm {last['grad_norm']:.2f}, lr {last['lr']:.2e}, "
              f"{last['tok_per_s']:.0f} tokens/s, peak GPU memory {last['peak_gb']:.1f} GB")
    if vals:
        best = min(vals, key=lambda v: v[1])
        print("Validation loss (step: loss): " + "  ".join(f"{s}: {v:.3f}" for s, v in vals[-8:]) +
              f"   best {best[1]:.3f} at step {best[0]}")
    if st.get("last_checkpoint_step") is not None:
        print(f"Last checkpoint (resume point): step {st['last_checkpoint_step']} at {st.get('last_checkpoint_time')}")
    ts = load(os.path.join(OUT, "trainer_state.json"), {})
    if ts.get("skipped"):
        print(f"Skipped examples: {len(ts['skipped'])} (details in runs/lora_4b/trainer_state.json)")
    if verdict == "RUNNING":
        print(gpu_line())

    if verdict == "FAILED":
        print("\nError: " + str(st.get("error", "?")))
        tb = st.get("traceback", "")
        if "FloatingPointError" in tb or "loss is nan" in tb.lower():
            print("The loss became NaN/infinite. Don't just resume: send runs/lora_4b/status.json and runs/lora_4b/train.log back for diagnosis.")
        else:
            print("Resume from the last checkpoint with ./train.sh. If it fails again the same way, send "
                  "runs/lora_4b/status.json and runs/lora_4b/train.log.")
        print("\nLast lines of the log:\n" + tail(log_path, 30))
    elif verdict.startswith("NOT RUNNING"):
        print("\nResume from the last checkpoint with ./train.sh")
        print("\nLast lines of the log:\n" + tail(log_path, 20))
    elif verdict.startswith("STOPPED"):
        print("\nResume with ./train.sh")
    elif verdict == "FINISHED":
        print("\nNext: ./predict.sh   (writes answers for the validation and test images)")
    elif verdict.startswith("STARTING"):
        print("\nLoading the model (takes a minute or two). Last lines of the log:\n" + tail(log_path, 8))


def prediction():
    stats = sorted(f for f in os.listdir(PREDS) if f.endswith(".status.json")) if os.path.isdir(PREDS) else []
    if not stats:
        return
    print("\n" + "=" * 70)
    print("PREDICTION (preds/)")
    print("=" * 70)
    pid = alive(os.path.join(PREDS, "predict.pid"))
    print("Prediction process: " + (f"running (process {pid})" if pid else "not running"))
    for f in stats:
        s = load(os.path.join(PREDS, f), {})
        name = f[: -len(".status.json")]
        done, total = s.get("done", 0), s.get("total", 0)
        line = f"{name}: {done}/{total} images"
        if s.get("state") == "finished":
            line += f", finished; {s.get('cut_off', 0)} hit the token cap"
        elif s.get("state") == "failed":
            line += f", FAILED: {s.get('error', '?')}"
        elif pid and s.get("eta_h") is not None:
            line += f", about {s['eta_h']:.1f} h left ({s.get('sec_per_image', 0):.0f} s/image)"
        if s.get("updated"):
            line += f"  [updated {s['updated']}]"
        print(line)
    if pid:
        print(gpu_line())
    log = os.path.join(PREDS, "predict.log")
    if not pid and os.path.exists(log) and any(load(os.path.join(PREDS, f), {}).get("state") != "finished" for f in stats):
        print("\nNot all finished and nothing running. Re-run ./predict.sh to continue. Last lines of the log:")
        print(tail(log, 20))


def main():
    training()
    prediction()
    free = shutil.disk_usage(HERE).free / 2**30
    print(f"\nFree disk: {free:.0f} GB" + ("   WARNING: low; checkpoints may fail to save" if free < 5 else ""))


if __name__ == "__main__":
    sys.exit(main())

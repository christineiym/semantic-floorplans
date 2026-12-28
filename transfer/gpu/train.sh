#!/usr/bin/env bash
# Start the 4B training run in the background, or resume it after a crash, reboot or stop.
# It keeps running if you close the terminal or log out. Check on it with ./status.sh.
#   ./train.sh                 start or resume
#   ./train.sh --no-resume     start over from scratch (asks first)
set -euo pipefail
cd "$(dirname "$0")"
OUT=runs/lora_4b
mkdir -p "$OUT"

if [ -f "$OUT/train.pid" ] && kill -0 "$(cat "$OUT/train.pid")" 2>/dev/null; then
  echo "Training is already running (process $(cat "$OUT/train.pid")). See ./status.sh"; exit 1
fi
if [ -f "$OUT/DONE" ] && [ "${1:-}" != "--no-resume" ]; then
  echo "Training already finished ($(cat "$OUT/DONE")). See ./status.sh"; exit 0
fi
if [ "${1:-}" = "--no-resume" ]; then
  read -r -p "This discards the progress in $OUT and starts over. Type yes to continue: " ans
  [ "$ans" = "yes" ] || { echo "Cancelled."; exit 1; }
  mv "$OUT" "${OUT}_old_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT"
fi
for f in data/train/train.jsonl data/val/val.jsonl models/qwen3.5-4b/config.json; do
  [ -f "$f" ] || { echo "Missing $f (see README: unpack the data / run download_models.sh)"; exit 1; }
done

LOG="$OUT/train_$(date +%Y%m%d_%H%M%S).log"
ln -sf "$(basename "$LOG")" "$OUT/train.log"
nohup setsid ./_run_training.sh "$@" > "$LOG" 2>&1 < /dev/null &
echo $! > "$OUT/train.pid"
sleep 2
if kill -0 "$(cat "$OUT/train.pid")" 2>/dev/null; then
  echo "Training started in the background (process $(cat "$OUT/train.pid"))."
  echo "Log: $LOG"
  echo "Check progress:  ./status.sh      (or: watch -n 60 ./status.sh)"
  echo "Stop cleanly:    ./stop.sh        (resume later with ./train.sh)"
else
  echo "Training exited immediately. Last lines of the log:"; tail -n 30 "$LOG"; exit 1
fi

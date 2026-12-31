#!/usr/bin/env bash
# Write the trained model's answers for the validation (60) and test (150) images, in the background.
# Uses the checkpoint with the best validation loss. About 1.5 h (validation) + 4 h (test).
# Re-running continues where it stopped. Check with ./status.sh; stop with ./stop.sh predict.
#   ./predict.sh                     best checkpoint: validation, then test
#   ./predict.sh latest              the final checkpoint instead
#   ./predict.sh base                the untuned 4B model on validation, then test, for comparison
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p preds
if [ -f preds/predict.pid ] && kill -0 "$(cat preds/predict.pid)" 2>/dev/null; then
  echo "Prediction is already running (process $(cat preds/predict.pid)). See ./status.sh"; exit 1
fi
if [ -f runs/lora_4b/train.pid ] && kill -0 "$(cat runs/lora_4b/train.pid)" 2>/dev/null; then
  echo "Training is still running; the GPU can't do both. Wait for it to finish (./status.sh)."; exit 1
fi
which="${1:-best}"
shift || true
EXTRA="$*"   # further options go to predict.py (e.g. --limit 5)
case "$which" in
  best)   AD=runs/lora_4b/best_val_loss; JOBS="val test" ;;
  latest) AD=runs/lora_4b/latest;        JOBS="val test" ;;
  base)   AD="";                         JOBS="val test" ;;
  *) echo "usage: ./predict.sh [best|latest|base]"; exit 1 ;;
esac
if [ -n "$AD" ] && [ ! -f "$AD/adapter_config.json" ]; then echo "No checkpoint at $AD yet."; exit 1; fi

cat > preds/_job.sh <<JOB
#!/usr/bin/env bash
cd "$(pwd)"
for split in $JOBS; do
  echo "[predict] \$split ($which) started \$(date)"
  if [ -n "$AD" ]; then ADARG="--adapter $AD"; else ADARG="--base-only"; fi
  .venv/bin/python -u predict.py \$ADARG --items data/\$split/items.csv --out preds/\${split}_${which}.csv $EXTRA || {
    echo "[predict] \$split FAILED \$(date)"
    command -v notify-send >/dev/null && notify-send -u critical "Floor-plan prediction" "FAILED on \$split. Run ./status.sh" 2>/dev/null
    exit 1; }
done
echo "[predict] all done \$(date)"
command -v notify-send >/dev/null && notify-send "Floor-plan prediction" "Finished. Answers are in preds/" 2>/dev/null
exit 0
JOB
chmod +x preds/_job.sh
if command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep:idle --who=floorplan --why=check true >/dev/null 2>&1; then
  RUN=(systemd-inhibit --what=sleep:idle --who=floorplan-predict --why="prediction" preds/_job.sh)
else RUN=(preds/_job.sh); fi
nohup setsid "${RUN[@]}" >> preds/predict.log 2>&1 < /dev/null &
echo $! > preds/predict.pid
echo "Prediction started in the background (process $(cat preds/predict.pid)): $JOBS with '$which'."
echo "Log: preds/predict.log    Progress: ./status.sh    Stop: ./stop.sh predict"

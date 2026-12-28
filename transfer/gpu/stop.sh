#!/usr/bin/env bash
# Ask the running job (training or prediction) to stop cleanly. Training saves a checkpoint
# first (this can take a few minutes: it finishes the current step); resume with ./train.sh.
#   ./stop.sh          stop training
#   ./stop.sh predict  stop prediction (it resumes where it left off when restarted)
#   ./stop.sh --now    stop training immediately (loses progress since the last checkpoint)
cd "$(dirname "$0")"
if [ "${1:-}" = "predict" ]; then PID_FILE=preds/predict.pid; else PID_FILE=runs/lora_4b/train.pid; fi
if ! [ -f "$PID_FILE" ] || ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then echo "Nothing is running."; exit 0; fi
PID=$(cat "$PID_FILE")
if [ "${1:-}" = "--now" ] || [ "${1:-}" = "predict" ]; then
  kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID"; echo "Sent stop signal to process group $PID."; exit 0
fi
touch runs/lora_4b/STOP
echo "Asked training to stop after the current step and save a checkpoint. Waiting..."
for i in $(seq 1 600); do
  kill -0 "$PID" 2>/dev/null || { echo "Stopped. Resume any time with ./train.sh"; exit 0; }
  sleep 2
done
echo "Still running after 20 minutes; use ./stop.sh --now to force it."

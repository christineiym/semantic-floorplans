#!/usr/bin/env bash
# Called by train.sh. Runs the trainer (keeping the computer from sleeping if allowed), then
# shows a desktop notification when it ends.
cd "$(dirname "$0")"
OUT=runs/lora_4b
ARGS=(--model models/qwen3.5-4b --quant4 --train data/train/train.jsonl --val data/val/val.jsonl --out "$OUT")
for a in "$@"; do [ "$a" = "--no-resume" ] || ARGS+=("$a"); done
CMD=(.venv/bin/python -u train_lora.py "${ARGS[@]}")
if command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep:idle --who=floorplan --why=check true >/dev/null 2>&1; then
  echo "[train] keeping the computer awake while training (systemd-inhibit)"
  CMD=(systemd-inhibit --what=sleep:idle --who=floorplan-training --why="LoRA training" "${CMD[@]}")
else
  echo "[train] WARNING: could not block sleep; make sure the computer does not suspend"
fi
echo "[train] started $(date)"
"${CMD[@]}"
code=$?
echo "[train] exited with code $code at $(date)"
if [ -f "$OUT/DONE" ]; then msg="Floor-plan training finished."
elif [ -f "$OUT/FAILED" ]; then msg="Floor-plan training FAILED. Run ./status.sh"
else msg="Floor-plan training stopped (code $code). Run ./status.sh"; fi
command -v notify-send >/dev/null 2>&1 && notify-send -u critical "Floor-plan training" "$msg" 2>/dev/null || true
exit $code

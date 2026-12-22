#!/bin/bash
# Start race training the moment baseline training logs "done". Survives the chat session, not a reboot.
cd "$(dirname "$0")/../.."
LOG=checkpoints/chain.log
echo "$(date) chain armed" >> $LOG
until grep -q '"kind": "done"' checkpoints/baseline/progress.jsonl 2>/dev/null; do
  if ! pgrep -f "er.train.run --model baseline" >/dev/null; then
    sleep 60  # allow a dashboard resume to come back
    pgrep -f "er.train.run --model baseline" >/dev/null || grep -q '"kind": "done"' checkpoints/baseline/progress.jsonl || { echo "$(date) baseline stopped without done; waiting" >> $LOG; }
  fi
  sleep 60
done
if pgrep -f "er.train.run --model race" >/dev/null || [ -f checkpoints/race/progress.jsonl ]; then
  echo "$(date) race already started; nothing to do" >> $LOG; exit 0
fi
echo "$(date) baseline done; starting race" >> $LOG
nohup uv run python -m er.train.run --model race --out checkpoints/race > checkpoints/race.log 2>&1 &
echo "$(date) race pid $!" >> $LOG

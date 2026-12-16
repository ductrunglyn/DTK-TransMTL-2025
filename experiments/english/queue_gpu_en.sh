#!/usr/bin/env bash
# R1.2 - order of the English runs on one 32 GB GPU (peak memory: TransMTL ~14.5 GB, TransMTL-Sum ~7.5 GB,
# BART-large-CNN ~5.5 GB). Three lanes run side by side:
#   lane A: TransMTL (multi-task)                       -> then BART-base One2Seq fine-tuning, Qwen3-8B
#   lane B: TransMTL-Sum (already running, PID file)    -> then TransMTL-Key
#   lane C: BART-large-CNN, PEGASUS-CNN/DM (batch 8)
# Run from the repository root: nohup bash experiments/english/queue_gpu_en.sh > logs/english/queue.log 2>&1 &
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs/english
ts() { date '+%F %T'; }

( echo "[$(ts)] lane A: TransMTL"
  $P experiments/english/run_english.py --mode full --task both > $L/run_EN_TransMTL.log 2>&1
  echo "[$(ts)] lane A: TransMTL exit $?"
  (cd experiments/english && $P baselines_en.py bart-kp --batch 16) > $L/baselines_bart_kp.log 2>&1
  echo "[$(ts)] lane A: bart-kp exit $?"
  (cd experiments/english && $P baselines_en.py qwen --n 2000 --batch 16) > $L/baselines_qwen.log 2>&1
  echo "[$(ts)] lane A: qwen exit $?" ) &

( SUM_PID=$(cat $L/run_sum.pid 2>/dev/null)
  if [ -n "$SUM_PID" ]; then while kill -0 "$SUM_PID" 2>/dev/null; do sleep 60; done; fi
  echo "[$(ts)] lane B: TransMTL-Sum finished; TransMTL-Key"
  $P experiments/english/run_english.py --mode full --task key > $L/run_EN_TransMTL_key.log 2>&1
  echo "[$(ts)] lane B: TransMTL-Key exit $?" ) &

( sleep 120   # let lane A allocate first
  echo "[$(ts)] lane C: BART-large-CNN, PEGASUS"
  (cd experiments/english && $P baselines_en.py bart-cnn pegasus-cnn --batch 8) > $L/baselines_sum.log 2>&1
  echo "[$(ts)] lane C: exit $?" ) &

wait
echo "[$(ts)] queue finished"

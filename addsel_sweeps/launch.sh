#!/usr/bin/env bash
# Launch addsel_sweeps (§14.185 step 1, the added-dataset reference runs; gp_reward-priors HANDOFF 14.196) as W&B grid sweeps.
#
# Run from the REPO ROOT.
#
# Usage:
#   ./addsel_sweeps/launch.sh [SWEEP] [GPU_LIST] [AGENTS_PER_GPU]
#
#   SWEEP           a single addsel sweep (no "all"): full path,
#                   basename with/without .yaml.
#   GPU_LIST        space-separated GPU ids (quote it).      Default: "0 1 2 3 4 5"
#   AGENTS_PER_GPU  wandb agents to launch on each GPU.      Default: 1
#
# Concurrency = (#GPUs) * AGENTS_PER_GPU. Each concurrent run's eval uses
# n_envs=25 CPU workers, so the script warns if concurrency*25 exceeds
# TOTAL_CORES (default 255). Agent slots are round-robined across the sweeps.
#
# Examples:
#   ./addsel_sweeps/launch.sh task_lift_mh "0 1" 2   # one sweep, 4 concurrent
#   Normally through the queue:  ./stage4_queue.sh "0 1 2 3 4" 1 addsel:task_lift_mh
#
# A robomimic sweep (its config under configs/offline/iql/robomimic/) runs in the pt_robo clone,
# which has robosuite 1.2.0 (handoff §14.193-§14.195): its bin goes first on PATH, so the wandb
# agent and the python it starts are pt_robo's.  Locomotion sweeps run in pt, unchanged.
set -euo pipefail

if [[ ! -d addsel_sweeps || ! -f algorithms/offline/iql.py ]]; then
  echo "ERROR: run this from the iqlpref repo root:  ./addsel_sweeps/launch.sh" >&2
  exit 1
fi

SWEEP_ARG="${1:-all}"
GPU_LIST="${2:-0 1 2 3 4 5}"
AGENTS_PER_GPU="${3:-1}"
TOTAL_CORES="${TOTAL_CORES:-255}"
CPU_PER_RUN=25
LOGDIR="addsel_sweeps/logs"; mkdir -p "$LOGDIR"

# --- resolve sweep yaml(s) ---
SWEEP_YAMLS=()
if [[ "$SWEEP_ARG" == "all" ]]; then
  echo "ERROR: addsel_sweeps has no 'all': queue each file with stage4_queue.sh (addsel:<file>)" >&2
  exit 1
else
  y="$SWEEP_ARG"
  [[ "$y" == *.yaml ]] || y="${y}.yaml"
  [[ "$y" == */* ]] || y="addsel_sweeps/${y}"
  if [[ ! -f "$y" ]]; then
    echo "ERROR: sweep yaml not found: $y" >&2
    exit 1
  fi
  SWEEP_YAMLS=("$y")
fi

# --- robomimic runs in pt_robo (robosuite 1.2.0); everything else in the calling environment ---
if grep -q "configs/offline/iql/robomimic/" "${SWEEP_YAMLS[0]}"; then
  ROBO_BIN="${PT_ROBO_BIN:-$HOME/anaconda3/envs/pt_robo/bin}"
  if [[ ! -x "$ROBO_BIN/wandb" || ! -x "$ROBO_BIN/python" ]]; then
    echo "ERROR: $ROBO_BIN has no wandb / python (the pt_robo clone, handoff 14.193)" >&2
    exit 1
  fi
  export PATH="$ROBO_BIN:$PATH"
  echo "robomimic sweep: wandb $(command -v wandb), python $(command -v python)"
fi

# --- concurrency / CPU check ---
read -ra GPUS <<< "$GPU_LIST"
CONCURRENCY=$(( ${#GPUS[@]} * AGENTS_PER_GPU ))
CORES_USED=$(( CONCURRENCY * CPU_PER_RUN ))
echo "Sweeps:      ${#SWEEP_YAMLS[@]}   GPUs: ${GPUS[*]}   agents/GPU: $AGENTS_PER_GPU"
echo "Concurrency: $CONCURRENCY runs  ->  ~$CORES_USED / $TOTAL_CORES CPU cores at eval"
if (( CORES_USED > TOTAL_CORES )); then
  echo "WARNING: $CONCURRENCY concurrent evals need $CORES_USED cores (> $TOTAL_CORES);" >&2
  echo "         CPUs will be oversubscribed when evals sync. Lower AGENTS_PER_GPU or #GPUs." >&2
fi

# --- create the sweeps, capture their ids (entity/project/id) ---
SWEEP_IDS=()
for y in "${SWEEP_YAMLS[@]}"; do
  id=$(wandb sweep "$y" 2>&1 | tee /dev/stderr \
        | grep -oE 'wandb agent [^[:space:]]+' | tail -1 | awk '{print $3}')
  if [[ -z "${id:-}" ]]; then
    echo "ERROR: failed to parse sweep id for $y" >&2
    exit 1
  fi
  SWEEP_IDS+=("$id")
done

echo "Created sweeps:"; printf '  %s\n' "${SWEEP_IDS[@]}"

# --- launch agents: AGENTS_PER_GPU per GPU, round-robin sweeps across slots ---
slot=0
for gpu in "${GPUS[@]}"; do
  for ((a=0; a<AGENTS_PER_GPU; a++)); do
    id="${SWEEP_IDS[$(( slot % ${#SWEEP_IDS[@]} ))]}"
    logf="$LOGDIR/agent_${id##*/}_g${gpu}_a${a}.log"
    echo "GPU $gpu  <-  $id  ($logf)"
    CUDA_VISIBLE_DEVICES=$gpu nohup wandb agent "$id" > "$logf" 2>&1 &
    slot=$(( slot + 1 ))
  done
done

echo "Launched $slot agents."
echo "Monitor:  watch -n5 nvidia-smi   |   tail -f $LOGDIR/*.log"
wait

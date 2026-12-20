#!/usr/bin/env bash
# goalprog_launch.sh -- launch the positive control's 72 IQL cells on nine lanes GA-GI (handoff §14.213, §14.215).
#
# §14.213's timing: after the replication (with EL), C-lite and §14.185 step 1, on the author's go-ahead.
# Checks first and changes NOTHING if any check fails:
#   - no replication lane (repl:) and no step-1 lane (addsel:) is running;
#   - all 270 reward models trained on the simulated labels exist (best_model.pt; MR, PT, NMR x
#     gp / gpr64 / gpr16 x medium_play / medium_diverse / large_play x seeds 101-110);
#   - every queued file exists with the GOALPROG lineage mark, and the nine queues validate;
#   - no goalprog lane asked for runs or has a log;
#   - the box stays within nine lanes: running queue scripts (any family), plus one for C-lite if it
#     runs, plus the lanes asked for <= 9
#     (§14.231: the 2x2 may hold six).  LANES="GA GB ..." starts a subset.
# Run from the iqlpref repo root on the box, in pt:
#   DRY_RUN=1 ./queues/goalprog_launch.sh     # checks only
#   ./queues/goalprog_launch.sh               # checks, then launches GA-GI
set -uo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
  echo "ERROR: needs bash >= 4 (associative arrays); found $BASH_VERSION" >&2; exit 1
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }

read -ra LANES <<< "${LANES:-GA GB GC GD GE GF GG GH GI}"   # a subset may start now, the rest later (§14.231)
MAX_LANES=9
declare -A GPUS=([GA]="0 1 2 3 4" [GB]="1 2 3 4 5" [GC]="0 1 3 4 5" [GD]="5 0 1 2 3" [GE]="0 1 2 4 5"
                 [GF]="2 3 4 5 0" [GG]="4 5 0 1 2" [GH]="3 4 5 0 1" [GI]="0 2 3 4 5")
MODELS="${MODELS:-$HOME/iqlpref/exp/reward_learning}"

fail=0
n=$(pgrep -fc 'stage4_queue[.]sh .*repl[:]');   [[ "$n" == 0 ]] || { echo "CHECK FAILED: $n replication lane(s) still running"; fail=1; }
n=$(pgrep -fc 'stage4_queue[.]sh .*addsel[:]'); [[ "$n" == 0 ]] || { echo "CHECK FAILED: $n step-1 lane(s) still running (§14.213: after step 1)"; fail=1; }
running=$(pgrep -fc 'stage4_queue[.]sh ')
clite=$(pgrep -fc 'calibration_clite[.]py run')          # C-lite holds a lane's place while it runs (§14.164, §14.232)
(( clite > 0 )) && running=$(( running + 1 ))
if (( running + ${#LANES[@]} > MAX_LANES )); then
  echo "CHECK FAILED: $running lane(s) in use now (queue scripts, plus C-lite if it runs) (the 2x2's lanes included); adding ${#LANES[@]} would exceed" \
       "$MAX_LANES. Start fewer: LANES=\"...\" with at most $(( MAX_LANES - running ))"; fail=1
fi
for L in "${LANES[@]}"; do
  pgrep -f "stage4_queue[.]sh .* goalprog[:]$(grep -v '^#' "queues/goalprog_$L.txt" | head -1 | cut -d: -f2)" > /dev/null \
    && { echo "CHECK FAILED: goalprog lane $L already running"; fail=1; }
done
missing=0
for fam in mr pt nmr; do
  for c in gp gpr64 gpr16; do
    for v in medium_play medium_diverse large_play; do
      for s in $(seq 101 110); do
        [[ -f "$MODELS/antmaze_${v}_${fam}_${c}_eval_${s}/best_model.pt" ]] || missing=$((missing + 1))
      done
    done
  done
done
[[ "$missing" == 0 ]] || { echo "CHECK FAILED: $missing of 270 simulated-label models missing under $MODELS (train them first, §14.215)"; fail=1; }
for L in "${LANES[@]}"; do
  [[ -e "stage4_queue_$L.log" ]] && { echo "CHECK FAILED: stage4_queue_$L.log exists (launched before?)"; fail=1; }
  for item in $(grep -v '^#' "queues/goalprog_$L.txt"); do
    f="goalprog_sweeps/${item#goalprog:}.yaml"
    if [[ ! -f "$f" ]] || ! grep -q "Lineage: GOALPROG" "$f"; then echo "CHECK FAILED: $f missing or not GOALPROG (git pull?)"; fail=1; fi
  done
  if ! DRY_RUN=1 ./stage4_queue.sh "${GPUS[$L]}" 1 $(grep -v '^#' "queues/goalprog_$L.txt") > /dev/null; then
    echo "CHECK FAILED: queues/goalprog_$L.txt does not validate"; fail=1
  fi
done
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed: replication and step 1 finished; 270 models present; $running lane(s) in use (C-lite: $(( clite > 0 ? 1 : 0 ))) + ${#LANES[@]} <= $MAX_LANES."
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would launch ${LANES[*]}."; exit 0; fi

for L in "${LANES[@]}"; do
  nohup ./stage4_queue.sh "${GPUS[$L]}" 1 $(grep -v '^#' "queues/goalprog_$L.txt") > "stage4_queue_$L.log" 2>&1 &
  echo "lane $L: 8 cells on \"${GPUS[$L]}\" (log stage4_queue_$L.log)"
done
sleep 2
echo "goalprog lanes now: $(pgrep -fc 'stage4_queue[.]sh .*goalprog[:]')"

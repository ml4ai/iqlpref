#!/usr/bin/env bash
# addsel_launch.sh -- launch §14.185 step 1's 75 reference-reward IQL runs on three lanes (handoff §14.196).
#
# 15 sweeps (addsel.py: hopper / walker2d medium-replay, Lift / Can / Square mh x task / zero / mean,
# seeds 201-205), five per lane, one sweep at a time per lane:
#   FA on "0 1 2 3 4"   hopper x 3, walker2d task and zero
#   FB on "1 2 3 4 5"   walker2d mean, Lift x 3, Can task
#   FC on "0 1 3 4 5"   Can zero and mean, Square x 3
# Robomimic sweeps run in the pt_robo clone (addsel_sweeps/launch.sh); locomotion in pt.
#
# §14.185: step 1 runs AFTER the replication finishes and with the author's go-ahead.  So this
# checks first and changes NOTHING if any check fails:
#   - no replication lane (EA-EI) is running;
#   - no addsel lane is running already, and no addsel log exists;
#   - every queued file exists with the ADDSEL lineage mark, and the three queues validate
#     (stage4_queue.sh DRY_RUN);
#   - the pt_robo clone has wandb and python.
# Run from the iqlpref repo root on the box, in pt:
#   DRY_RUN=1 ./queues/addsel_launch.sh     # checks only
#   ./queues/addsel_launch.sh               # checks, then launches FA, FB, FC
set -uo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
  echo "ERROR: needs bash >= 4 (associative arrays); found $BASH_VERSION" >&2; exit 1
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }

LANES=(FA FB FC)
declare -A GPUS=([FA]="0 1 2 3 4" [FB]="1 2 3 4 5" [FC]="0 1 3 4 5")
ROBO_BIN="${PT_ROBO_BIN:-$HOME/anaconda3/envs/pt_robo/bin}"

fail=0
n=$(pgrep -fc 'stage4_queue[.]sh .*repl[:]')
if [[ "$n" != 0 ]]; then echo "CHECK FAILED: $n replication lane(s) still running -- step 1 waits for the replication (§14.185)"; fail=1; fi
n=$(pgrep -fc 'stage4_queue[.]sh .*addsel[:]')
if [[ "$n" != 0 ]]; then echo "CHECK FAILED: $n addsel lane(s) already running"; fail=1; fi
for L in "${LANES[@]}"; do
  [[ -e "stage4_queue_$L.log" ]] && { echo "CHECK FAILED: stage4_queue_$L.log exists (launched before?)"; fail=1; }
  for item in $(grep -v '^#' "queues/addsel_$L.txt"); do
    f="addsel_sweeps/${item#addsel:}.yaml"
    if [[ ! -f "$f" ]] || ! grep -q "Lineage: ADDSEL" "$f"; then echo "CHECK FAILED: $f missing or not ADDSEL (git pull?)"; fail=1; fi
  done
  if ! DRY_RUN=1 ./stage4_queue.sh "${GPUS[$L]}" 1 $(grep -v '^#' "queues/addsel_$L.txt") > /dev/null; then
    echo "CHECK FAILED: queues/addsel_$L.txt does not validate"; fail=1
  fi
done
if [[ ! -x "$ROBO_BIN/wandb" || ! -x "$ROBO_BIN/python" ]]; then echo "CHECK FAILED: $ROBO_BIN has no wandb / python (pt_robo)"; fail=1; fi
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed: the replication has finished; no addsel lane runs; 15 ADDSEL sweeps queued; pt_robo ready."
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would launch FA, FB, FC."; exit 0; fi

for L in "${LANES[@]}"; do
  nohup ./stage4_queue.sh "${GPUS[$L]}" 1 $(grep -v '^#' "queues/addsel_$L.txt") > "stage4_queue_$L.log" 2>&1 &
  echo "lane $L: 5 sweeps on \"${GPUS[$L]}\" (log stage4_queue_$L.log)"
done
sleep 2
echo "addsel lanes now: $(pgrep -fc 'stage4_queue[.]sh .*addsel[:]') (expect 3)"

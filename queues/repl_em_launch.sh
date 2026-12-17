#!/usr/bin/env bash
# repl_em_launch.sh -- launch the replication's repair lane EM (handoff §14.216) on a finished lane.
#
# EM re-runs whole the 2 n045 cells that each lost one seed on 2026-12-16 21:35:51 UTC (§14.73).
# Lanes EA-EI have begun to finish, so EM needs no waiter: it takes the GPU list of a lane whose
# queue has ENDED and that neither C-lite (clite_waiter.log) nor EL (repair_waiter_EL.log) took,
# so the box's load does not grow beyond the replication's nine lanes.
# Checks first and changes NOTHING if any check fails.
# Run from the iqlpref repo root on the box, in pt:
#   DRY_RUN=1 ./queues/repl_em_launch.sh     # checks only; names the lane it would use
#   ./queues/repl_em_launch.sh
set -uo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
  echo "ERROR: needs bash >= 4 (associative arrays); found $BASH_VERSION" >&2; exit 1
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }

Q=EM
LANES=(EA EB EC ED EE EF EG EH EI)
declare -A GPUS=([EA]="0 1 2 3 4" [EB]="1 2 3 4 5" [EC]="0 1 3 4 5" [ED]="5 0 1 2 3" [EE]="0 1 2 4 5"
                 [EF]="2 3 4 5 0" [EG]="4 5 0 1 2" [EH]="3 4 5 0 1" [EI]="0 2 3 4 5")
pat() {                                   # a lane's queue script, by its GPU list and first item
  local first; first=$(grep -v '^#' "queues/repl_$1.txt" | head -1)
  echo "stage4_queue[.]sh ${GPUS[$1]} 1 repl[:]${first#repl:}"
}
clite=$(grep -oE 'lane E[A-I] has freed' clite_waiter.log 2>/dev/null | head -1 | awk '{print $2}')
el=$(grep -oE 'lane E[A-I] has freed' repair_waiter_EL.log 2>/dev/null | head -1 | awk '{print $2}')

fail=0
[[ -n "$clite" ]] || { echo "CHECK FAILED: clite_waiter.log names no freed lane (has C-lite started?)"; fail=1; }
[[ -n "$el" ]] || { echo "CHECK FAILED: repair_waiter_EL.log names no freed lane (has EL started?)"; fail=1; }
if [[ -e "stage4_queue_$Q.log" ]] || pgrep -f "stage4_queue[.]sh .*repl[:]std_n045_antmaze_large_play_ens_mean@" > /dev/null; then
  echo "CHECK FAILED: stage4_queue_$Q.log exists or EM's first cell is already queued (launched before?)"; fail=1
fi
lane=""
for L in "${LANES[@]}"; do
  [[ "$L" == "$clite" || "$L" == "$el" ]] && continue
  if ! pgrep -f "$(pat "$L")" > /dev/null; then lane="$L"; break; fi
done
[[ -n "$lane" ]] || { echo "CHECK FAILED: no finished lane is free (C-lite has ${clite:-?}, EL has ${el:-?})"; fail=1; }
if ! DRY_RUN=1 ./stage4_queue.sh "1 2 3 4 5" 1 $(grep -v '^#' "queues/repl_$Q.txt") > /dev/null; then
  echo "CHECK FAILED: queues/repl_$Q.txt does not validate (git pull?)"; fail=1
fi
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed: C-lite has $clite, EL has $el; lane $lane has finished; $Q (2 cells) on \"${GPUS[$lane]}\"."
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would launch $Q."; exit 0; fi

echo "[$(date -u +%FT%TZ)] lane $lane has freed; $Q on \"${GPUS[$lane]}\"" > "repair_launch_$Q.log"
nohup ./stage4_queue.sh "${GPUS[$lane]}" 1 $(grep -v '^#' "queues/repl_$Q.txt") > "stage4_queue_$Q.log" 2>&1 &
sleep 2
echo "EM launched on \"${GPUS[$lane]}\" (log stage4_queue_$Q.log)"

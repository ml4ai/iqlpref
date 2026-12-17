#!/usr/bin/env bash
# repl_em_launch.sh -- launch the replication's repair lane EM (handoff §14.216) on a finished lane.
#
# EM re-runs whole the 2 n045 cells that each lost one seed on 2026-12-16 21:35:51 UTC (§14.73).
# Lanes EA-EI have begun to finish, so EM needs no waiter: it takes the GPU list of a lane that NO
# running queue script uses (the lane's own queue, EL's, or any other) and that C-lite is not on,
# so the box's load does not grow beyond the replication's nine lanes.  Both are read from the
# running processes, not from logs (§14.217): a queue script's command line starts with its GPU
# list, and calibration_clite.py's --gpus are the first four of its lane's list.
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
procs="${PROCS_FOR_TEST:-$(ps -eo args=)}"   # the test hook replaces the process list, nothing else
EM_ITEMS="$(grep -v '^#' "queues/repl_$Q.txt" | xargs)"
queue_on() {                              # the queue scripts running on a lane's GPU list
  grep -E "stage4_queue[.]sh ${GPUS[$1]} 1 repl:" <<< "$procs" | grep -oE 'repl:[^ @]+' | head -1
}
clite_args=$(grep -E 'calibration_clite[.]py run' <<< "$procs" | grep -v grep | head -1)
clite=""
if [[ -n "$clite_args" ]]; then
  cg=$(sed -E 's/.*--gpus +([0-9 ]+).*/\1/' <<< "$clite_args" | xargs)
  for L in "${LANES[@]}"; do
    read -ra g <<< "${GPUS[$L]}"
    [[ "${g[*]:0:4}" == "$cg" ]] && clite="$L"
  done
fi

fail=0
if [[ -n "$clite_args" && -z "$clite" ]]; then
  echo "CHECK FAILED: C-lite runs (--gpus \"$cg\") but on no lane's GPU list"; fail=1
fi
if [[ -e "stage4_queue_$Q.log" ]] || grep -qF " 1 $EM_ITEMS" <<< "$procs"; then     # EM's own queue: its two cells in order
  echo "CHECK FAILED: stage4_queue_$Q.log exists or an EM queue runs (launched before?)"; fail=1
fi
echo "Lanes now:"
lane=""
for L in "${LANES[@]}"; do
  q=$(queue_on "$L")
  if [[ -n "$q" ]]; then echo "  $L \"${GPUS[$L]}\": queue running (at ${q#repl:})"
  elif [[ "$L" == "$clite" ]]; then echo "  $L \"${GPUS[$L]}\": C-lite"
  else echo "  $L \"${GPUS[$L]}\": free"; [[ -z "$lane" ]] && lane="$L"
  fi
done
[[ -n "$clite" ]] || echo "  (no C-lite process running)"
[[ -n "$lane" ]] || { echo "CHECK FAILED: no lane is free"; fail=1; }
if ! DRY_RUN=1 ./stage4_queue.sh "1 2 3 4 5" 1 $(grep -v '^#' "queues/repl_$Q.txt") > /dev/null; then
  echo "CHECK FAILED: queues/repl_$Q.txt does not validate (git pull?)"; fail=1
fi
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed: lane $lane is free; $Q (2 cells) on \"${GPUS[$lane]}\"."
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would launch $Q."; exit 0; fi

echo "[$(date -u +%FT%TZ)] lane $lane has freed; $Q on \"${GPUS[$lane]}\"" > "repair_launch_$Q.log"
nohup ./stage4_queue.sh "${GPUS[$lane]}" 1 $(grep -v '^#' "queues/repl_$Q.txt") > "stage4_queue_$Q.log" 2>&1 &
sleep 2
echo "EM launched on \"${GPUS[$lane]}\" (log stage4_queue_$Q.log)"

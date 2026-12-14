#!/usr/bin/env bash
# repl_repair_waiter.sh -- run a replication repair lane on the SECOND replication lane to free
# (handoff §14.198, the author's choice (a); generalized §14.206: REPAIR_Q names the lane, default EK).
#   REPAIR_Q=EL ./queues/repl_repair_waiter.sh     # the §14.206 repair (queues/repl_EL.txt)
#
# EK re-runs whole the two cells with a lost seed: std_r64 and cand_r64 antmaze_large_play_nmr
# (§14.73's rule).  The first lane of EA-EI to free goes to C-lite (queues/clite_waiter.sh, which writes
# "lane XX has freed" to clite_waiter.log).  This waiter starts EK once C-lite has taken its lane AND
# another of EA-EI has freed, on that other lane's GPUs.  So the load stays at nine lanes.
#
# Checks first and changes NOTHING if a check fails:
#   - EJ is stopped (queues/repl_ej_stop.sh);
#   - the C-lite waiter is running, or has already started C-lite (clite_waiter.log exists);
#   - no repair waiter runs already, and stage4_queue_EK.log does not exist;
#   - queues/repl_EK.txt validates (stage4_queue.sh DRY_RUN).
# Run from the iqlpref repo root on the box, in pt, AFTER repl_ej_stop.sh:
#   DRY_RUN=1 ./queues/repl_repair_waiter.sh     # checks only
#   ./queues/repl_repair_waiter.sh               # checks, then launches the waiter (log repair_waiter.log)
set -uo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
  echo "ERROR: needs bash >= 4 (associative arrays); found $BASH_VERSION" >&2; exit 1
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }

Q="${REPAIR_Q:-EK}"                       # the repair queue: queues/repl_$Q.txt
LANES=(EA EB EC ED EE EF EG EH EI)
declare -A GPUS=([EA]="0 1 2 3 4" [EB]="1 2 3 4 5" [EC]="0 1 3 4 5" [ED]="5 0 1 2 3" [EE]="0 1 2 4 5"
                 [EF]="2 3 4 5 0" [EG]="4 5 0 1 2" [EH]="3 4 5 0 1" [EI]="0 2 3 4 5")
pat() {                                   # a lane's queue script, by its GPU list and first item
  local first; first=$(grep -v '^#' "queues/repl_$1.txt" | head -1)
  echo "stage4_queue[.]sh ${GPUS[$1]} 1 repl[:]${first#repl:}"
}
clite_lane() { grep -oE 'lane E[A-I] has freed' clite_waiter.log 2>/dev/null | head -1 | awk '{print $2}'; }

if [[ "${1:-}" == "--wait" ]]; then
  echo "[$(date -u +%FT%TZ)] repair waiter: $Q starts on the second of EA-EI to free"
  lane=""
  while [[ -z "$lane" ]]; do
    c=$(clite_lane)
    if [[ -n "$c" ]]; then
      for L in "${LANES[@]}"; do
        [[ "$L" == "$c" ]] && continue
        if ! pgrep -f "$(pat "$L")" > /dev/null; then lane="$L"; break; fi
      done
    fi
    [[ -z "$lane" ]] && sleep 300
  done
  echo "[$(date -u +%FT%TZ)] C-lite took $c; lane $lane has freed; $Q on \"${GPUS[$lane]}\""
  exec ./stage4_queue.sh "${GPUS[$lane]}" 1 $(grep -v '^#' "queues/repl_$Q.txt")
fi

fail=0
n=$(pgrep -fc 'stage4_queue[.]sh 1 2 3 4 5 1 repl[:]std_r64_antmaze_large_play_nmr@')
[[ "$n" == 0 ]] || { echo "CHECK FAILED: EJ's queue script is still running -- run queues/repl_ej_stop.sh first"; fail=1; }
if ! pgrep -f 'clite_waiter[.]sh --wait' > /dev/null && [[ ! -e clite_waiter.log ]]; then
  echo "CHECK FAILED: no C-lite waiter and no clite_waiter.log -- this waiter keys on C-lite's lane"; fail=1
fi
if pgrep -f 'repl_repair_waiter[.]sh --wait' > /dev/null || [[ -e "stage4_queue_$Q.log" ]]; then
  echo "CHECK FAILED: a repair waiter runs already, or stage4_queue_$Q.log exists"; fail=1
fi
if ! DRY_RUN=1 ./stage4_queue.sh "1 2 3 4 5" 1 $(grep -v '^#' "queues/repl_$Q.txt") > /dev/null; then
  echo "CHECK FAILED: queues/repl_$Q.txt does not validate (git pull?)"; fail=1
fi
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed: EJ stopped; the C-lite waiter is in place; $Q ($(grep -vc '^#' "queues/repl_$Q.txt") cells) validates."
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would launch the repair waiter."; exit 0; fi

REPAIR_Q="$Q" nohup ./queues/repl_repair_waiter.sh --wait > "repair_waiter_$Q.log" 2>&1 &
sleep 2
echo "repair waiter for $Q launched (log repair_waiter_$Q.log); waiters: $(pgrep -fc 'repl_repair_waiter[.]sh --wait') (expect 1)"

#!/usr/bin/env bash
# repl_el_split.sh -- split the replication's repair lane EL (handoff §14.219, the author's choice).
#
# EL runs its 4 cells one after another (about 40 h left at §14.218) while six lanes sit idle.  This:
#   1. stops EL's QUEUE SCRIPT, so it starts nothing more.  Its running cell, cand_n03_antmaze_large_play_pt
#      (sweep uk2s497h), is NOT touched: its launch.sh and agents run on to the end, as EJ's did when its
#      queue script was stopped (§14.199);
#   2. launches EL's 3 unstarted cells as three lanes of one cell each, EN / EO / EP
#      (queues/repl_E{N,O,P}.txt), on three free lanes' GPU lists.
# The box then runs six lanes (EL's last cell, EM, C-lite, EN, EO, EP), under the replication's nine.
#
# A lane is busy when any running queue script OR any running sweep launch.sh uses its GPU list (EL's
# cell keeps its lane through its launch.sh), or when C-lite runs on it (calibration_clite.py --gpus =
# the first four of its lane's list).  Everything is read from the running processes.
# Checks first and changes NOTHING if any check fails:
#   - EL's queue script (its four cells in order) matches exactly one process, and its first cell's
#     launch.sh runs; none of the 3 cells is running or queued anywhere else;
#   - three lanes are free; no EN / EO / EP log exists; the three queues validate.
# Run from the iqlpref repo root on the box, in pt:
#   DRY_RUN=1 ./queues/repl_el_split.sh     # checks only; prints the lane table and the plan
#   ./queues/repl_el_split.sh
set -uo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
  echo "ERROR: needs bash >= 4 (associative arrays); found $BASH_VERSION" >&2; exit 1
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }

LANES=(EA EB EC ED EE EF EG EH EI)
declare -A GPUS=([EA]="0 1 2 3 4" [EB]="1 2 3 4 5" [EC]="0 1 3 4 5" [ED]="5 0 1 2 3" [EE]="0 1 2 4 5"
                 [EF]="2 3 4 5 0" [EG]="4 5 0 1 2" [EH]="3 4 5 0 1" [EI]="0 2 3 4 5")
EL_ITEMS="repl:cand_n03_antmaze_large_play_pt@repl repl:std_n03_antmaze_large_play_ens_mean@repl repl:cand_n03_antmaze_large_diverse_mr@repl repl:cand_n03_antmaze_large_play_ens_mean@repl"
EL_FIRST="cand_n03_antmaze_large_play_pt"
NEW=(EN EO EP)
declare -A CELL=([EN]="std_n03_antmaze_large_play_ens_mean" [EO]="cand_n03_antmaze_large_diverse_mr"
                 [EP]="cand_n03_antmaze_large_play_ens_mean")

procs="${PROCS_FOR_TEST:-$(ps -eo args=)}"   # the test hook replaces the process list, nothing else
el_q=$(grep -cE "stage4_queue[.]sh [0-9 ]+ 1 $EL_ITEMS\$" <<< "$procs")
busy_by() {                                  # what holds a lane's GPU list, or nothing
  local g="${GPUS[$1]}" q
  q=$(grep -E "stage4_queue[.]sh $g 1 repl:" <<< "$procs" | grep -oE 'repl:[^ @]+' | head -1)
  [[ -n "$q" ]] && { echo "queue at ${q#repl:}"; return; }
  q=$(grep -E "_sweeps/launch[.]sh [^ ]+ $g 1\$" <<< "$procs" | sed -E 's/.*launch[.]sh ([^ ]+) .*/\1/' | head -1)
  [[ -n "$q" ]] && { echo "sweep ${q##*/} (no queue)"; return; }
}
clite_args=$(grep -E 'calibration_clite[.]py run' <<< "$procs" | grep -v grep | head -1)
clite=""; cg=""
if [[ -n "$clite_args" ]]; then
  cg=$(sed -E 's/.*--gpus +([0-9 ]+).*/\1/' <<< "$clite_args" | xargs)
  for L in "${LANES[@]}"; do
    read -ra g <<< "${GPUS[$L]}"
    [[ "${g[*]:0:4}" == "$cg" ]] && clite="$L"
  done
fi

fail=0
[[ "$el_q" == 1 ]] || { echo "CHECK FAILED: $el_q EL queue scripts match (expected 1)"; fail=1; }
grep -qE "_sweeps/launch[.]sh $EL_FIRST [0-9 ]+ 1\$" <<< "$procs" \
  || { echo "CHECK FAILED: EL's first cell ($EL_FIRST) has no running launch.sh"; fail=1; }
for N in "${NEW[@]}"; do
  c="${CELL[$N]}"
  grep -qE "_sweeps/launch[.]sh $c " <<< "$procs" && { echo "CHECK FAILED: $c is already running"; fail=1; }
  grep -E "stage4_queue[.]sh " <<< "$procs" | grep -vF "$EL_ITEMS" | grep -qF "repl:$c@" \
    && { echo "CHECK FAILED: $c is queued by a queue other than EL"; fail=1; }
  [[ -e "stage4_queue_$N.log" ]] && { echo "CHECK FAILED: stage4_queue_$N.log exists (launched before?)"; fail=1; }
  [[ "$(grep -v '^#' "queues/repl_$N.txt" | xargs)" == "repl:$c@repl" ]] \
    || { echo "CHECK FAILED: queues/repl_$N.txt is not the one cell $c (git pull?)"; fail=1; }
  DRY_RUN=1 ./stage4_queue.sh "1 2 3 4 5" 1 "repl:$c@repl" > /dev/null \
    || { echo "CHECK FAILED: repl:$c@repl does not validate (git pull?)"; fail=1; }
done
if [[ -n "$clite_args" && -z "$clite" ]]; then
  echo "CHECK FAILED: C-lite runs (--gpus \"$cg\") but on no lane's GPU list"; fail=1
fi
echo "Lanes now:"
free=()
for L in "${LANES[@]}"; do
  b=$(busy_by "$L")
  if [[ -n "$b" ]]; then echo "  $L \"${GPUS[$L]}\": $b"
  elif [[ "$L" == "$clite" ]]; then echo "  $L \"${GPUS[$L]}\": C-lite"
  else echo "  $L \"${GPUS[$L]}\": free"; free+=("$L")
  fi
done
[[ -n "$clite" ]] || echo "  (no C-lite process running)"
(( ${#free[@]} >= 3 )) || { echo "CHECK FAILED: ${#free[@]} free lane(s), 3 needed"; fail=1; }
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed.  Plan: stop EL's queue script (its running cell $EL_FIRST runs on), then"
for i in 0 1 2; do echo "  ${NEW[$i]}: ${CELL[${NEW[$i]}]} on \"${GPUS[${free[$i]}]}\" (lane ${free[$i]}'s list)"; done
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: changed nothing."; exit 0; fi

QPAT="stage4_queue[.]sh [0-9 ]+ 1 ${EL_ITEMS}\$"
pkill -f "$QPAT"
sleep 3
if pgrep -f "$QPAT" > /dev/null; then echo "ERROR: EL's queue script is still alive; nothing launched" >&2; exit 1; fi
echo "EL's queue script stopped; $EL_FIRST launch.sh still running: $(pgrep -fc "_sweeps/launch[.]sh $EL_FIRST ") (expect 1)"
for i in 0 1 2; do
  N="${NEW[$i]}"; g="${GPUS[${free[$i]}]}"
  echo "[$(date -u +%FT%TZ)] EL split: $N (${CELL[$N]}) on \"$g\"" >> repl_el_split.log
  nohup ./stage4_queue.sh "$g" 1 "repl:${CELL[$N]}@repl" > "stage4_queue_$N.log" 2>&1 &
  echo "$N launched on \"$g\" (log stage4_queue_$N.log)"
  sleep 20                                   # stagger the sweeps' creation
done

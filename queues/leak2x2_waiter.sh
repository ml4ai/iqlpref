#!/usr/bin/env bash
# leak2x2_waiter.sh -- start the 2x2's remaining lanes XG, XH, XI one at a time as lanes free (handoff §14.236;
# the author's choice: the rest of the 2x2 takes the lanes step 1 frees, before the positive control).
#
# Every 5 minutes it counts the lanes in use exactly as leak2x2_launch.sh does (running queue scripts, plus
# one for C-lite while calibration_clite.py runs).  When fewer than nine are in use it starts the next
# pending lane through leak2x2_launch.sh (LANES=<that lane>), so every one of the launcher's checks runs
# again for it.  If the launcher refuses a lane while there was room, the waiter stops and says why: it
# never retries a failed check.  Output: leak2x2_waiter.log.
#
# Run from the iqlpref repo root on the box, in pt:
#   DRY_RUN=1 ./queues/leak2x2_waiter.sh       # checks only: counts lanes, dry-runs the next lane, exits
#   ./queues/leak2x2_waiter.sh                 # starts the waiter in the background
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }
MAX_LANES=9
PENDING=(XG XH XI)

in_use() {
  local q c
  q=$(pgrep -fc 'stage4_queue[.]sh ')
  c=$(pgrep -fc 'calibration_clite[.]py run')
  echo $(( q + (c > 0 ? 1 : 0) ))
}
started() {   # the lane has been launched before (it runs, or its log exists)
  [[ -e "stage4_queue_$1.log" ]]
}

if [[ "${1:-}" == "--wait" ]]; then
  echo "[$(date -u +%FT%TZ)] leak2x2 waiter: will start ${PENDING[*]} as lanes free (max $MAX_LANES)"
  for L in "${PENDING[@]}"; do
    if started "$L"; then echo "[$(date -u +%FT%TZ)] $L already launched -- skipped"; continue; fi
    while (( $(in_use) >= MAX_LANES )); do sleep 300; done
    echo "[$(date -u +%FT%TZ)] $(in_use) lane(s) in use: starting $L"
    if ! LANES="$L" ./queues/leak2x2_launch.sh; then
      echo "[$(date -u +%FT%TZ)] STOPPED: leak2x2_launch.sh refused $L (see above); start the rest by hand"
      exit 1
    fi
    sleep 60
  done
  echo "[$(date -u +%FT%TZ)] leak2x2 waiter: all of ${PENDING[*]} launched; done"
  exit 0
fi

fail=0
pgrep -f 'leak2x2_waiter[.]sh --wait' > /dev/null && { echo "CHECK FAILED: a leak2x2 waiter already runs"; fail=1; }
todo=()
for L in "${PENDING[@]}"; do started "$L" || todo+=("$L"); done
(( ${#todo[@]} > 0 )) || { echo "CHECK FAILED: ${PENDING[*]} are all launched already"; fail=1; }
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Lanes in use now: $(in_use) of $MAX_LANES.  Pending: ${todo[*]}."
echo "Dry-running the launcher's checks for them (capacity aside):"
for L in "${todo[@]}"; do
  out=$(DRY_RUN=1 LANES="$L" ./queues/leak2x2_launch.sh 2>&1)
  if grep -q "CHECK FAILED" <<< "$(grep -v 'would exceed' <<< "$out")"; then
    echo "$out" | grep "CHECK FAILED" | grep -v 'would exceed'; echo "Nothing changed."; exit 1
  fi
  echo "  $L: files, models and queue OK"
done
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would start the waiter."; exit 0; fi
nohup ./queues/leak2x2_waiter.sh --wait > leak2x2_waiter.log 2>&1 &
sleep 2
echo "waiter started (log leak2x2_waiter.log)"

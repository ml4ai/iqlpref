#!/usr/bin/env bash
# leak2x2_relaunch.sh -- relaunch the 2x2's lanes after the box's shutdown (university incident, 2026-12-29; handoff
# §14.288-§14.290).  ON THE AUTHOR'S WORD ONLY, after the box is back, the scan is re-run with --relaunch, and the
# damaged sweeps are superseded.
#
# Each lane runs queues/leak2x2_relaunch_<L>.txt (written by results/outage_scan.py --relaunch): its cells not yet
# COMPLETE, in its own queue's order -- the damaged cells re-run whole as fresh sweeps (§14.73, the author's choice
# §14.289), XT's cell first on XD (§14.290).  The lanes keep their GPU lists.  Checks first, changes NOTHING if any
# check fails:
#   - no 2x2 queue script runs, and the box stays within nine lanes;
#   - every "# replaces <sweep>" line names a sweep in results/superseded_sweeps.json (the damaged sweeps are
#     superseded before their cells re-run, so no cell can end with two live sweeps);
#   - every queued file exists with the LEAK2X2 lineage mark, and each queue validates (stage4_queue DRY_RUN);
#   - every reward model a queued cell reads exists (best_model.pt for seeds 101-110);
#   - no stage4_queue_<L>_relaunch.log exists yet.
# Run from the iqlpref repo root on the box, in pt:
#   DRY_RUN=1 ./queues/leak2x2_relaunch.sh
#   ./queues/leak2x2_relaunch.sh
#   LANES="XD" ./queues/leak2x2_relaunch.sh       # a subset
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }

gpus() {                                                   # the lanes' GPU lists (bash 3 and 4)
  case "$1" in XA) echo "0 1 2 3 4";; XB) echo "1 2 3 4 5";; XC) echo "0 1 3 4 5";; XD) echo "5 0 1 2 3";;
    XE) echo "0 1 2 4 5";; XF) echo "2 3 4 5 0";; XG) echo "4 5 0 1 2";; XH) echo "3 4 5 0 1";; XI) echo "0 2 3 4 5";; esac
}
present=()
for L in XD XA XB XC XE XF XG XH XI; do                      # XD first: XT's cell, the sparsity reading's last
  [[ -f "queues/leak2x2_relaunch_$L.txt" ]] && present+=("$L")
done
read -ra ASK <<< "${LANES:-${present[*]}}"
(( ${#ASK[@]} > 0 )) || { echo "ERROR: no queues/leak2x2_relaunch_*.txt (run results/outage_scan.py --relaunch on the Mac, git pull)"; exit 1; }
MAX_LANES=9

fail=0
running=$(pgrep -fc 'stage4_queue[.]sh ')
clite=$(pgrep -fc 'calibration_clite[.]py run')
(( clite > 0 )) && running=$(( running + 1 ))
n=$(pgrep -fc 'stage4_queue[.]sh .*leak2x2[:]'); [[ "$n" == 0 ]] || { echo "CHECK FAILED: $n 2x2 queue script(s) running already"; fail=1; }
if (( running + ${#ASK[@]} > MAX_LANES )); then
  echo "CHECK FAILED: $running lane(s) in use now; adding ${#ASK[@]} would exceed $MAX_LANES"; fail=1
fi
missing=0
for L in "${ASK[@]}"; do
  q="queues/leak2x2_relaunch_$L.txt"
  [[ -n "$(gpus "$L")" && -f "$q" ]] || { echo "CHECK FAILED: lane $L unknown or $q missing"; fail=1; continue; }
  [[ -e "stage4_queue_${L}_relaunch.log" ]] && { echo "CHECK FAILED: stage4_queue_${L}_relaunch.log exists (lane $L relaunched already?)"; fail=1; }
  for sw in $(sed -n 's/^# replaces \([a-z0-9]*\).*/\1/p' "$q"); do
    grep -q "\"$sw\"" results/superseded_sweeps.json || { echo "CHECK FAILED: $L: damaged sweep $sw is not in results/superseded_sweeps.json (supersede it first; git pull)"; fail=1; }
  done
  for item in $(grep -v '^#' "$q"); do
    f="leak2x2_sweeps/${item#leak2x2:}.yaml"
    if [[ ! -f "$f" ]] || ! grep -q "Lineage: LEAK2X2" "$f"; then echo "CHECK FAILED: $f missing or not LEAK2X2 (git pull?)"; fail=1; continue; fi
    root=$(sed -n '/reward_model_root:/{n;s/.*value: *//p;}' "$f")
    if [[ -n "$root" ]]; then
      root="${root/#\~/$HOME}"
      for s in $(seq 101 110); do
        [[ -f "${root}_${s}/best_model.pt" ]] || missing=$((missing + 1))
      done
    fi
  done
  if ! DRY_RUN=1 ./stage4_queue.sh "$(gpus "$L")" 1 $(grep -v '^#' "$q") > /dev/null; then
    echo "CHECK FAILED: $q does not validate"; fail=1
  fi
done
[[ "$missing" == 0 ]] || { echo "CHECK FAILED: $missing reward model(s) missing (best_model.pt)"; fail=1; }
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed: $running lane(s) in use + ${#ASK[@]} <= $MAX_LANES; every damaged sweep superseded; every file and model present."
for L in "${ASK[@]}"; do
  q="queues/leak2x2_relaunch_$L.txt"
  echo "  $L on \"$(gpus "$L")\": $(grep -vc '^#' "$q") cells, first $(grep -v '^#' "$q" | head -1)"
done
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would relaunch ${ASK[*]}."; exit 0; fi

for L in "${ASK[@]}"; do
  nohup ./stage4_queue.sh "$(gpus "$L")" 1 $(grep -v '^#' "queues/leak2x2_relaunch_$L.txt") > "stage4_queue_${L}_relaunch.log" 2>&1 &
  echo "lane $L relaunched (log stage4_queue_${L}_relaunch.log)"
  sleep 20                                   # stagger the sweeps' creation
done
echo "leak2x2 lanes now: $(pgrep -fc 'stage4_queue[.]sh .*leak2x2[:]')"

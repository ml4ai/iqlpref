#!/usr/bin/env bash
# leak2x2_launch.sh -- launch the terminals x normalization 2x2's index-7 and reference cells (handoff §14.228
# item 2, option (i); §14.230).  ON THE AUTHOR'S WORD ONLY.
#
# 352 sweeps (leak2x2.py), 3,520 runs, on up to nine lanes XA-XI (the replication lanes' GPU lists).
# LANES picks which lanes to start now (default all nine); the rest can be started later by running this
# again with the remaining lanes.  Checks first and changes NOTHING if any check fails:
#   - the box stays within nine lanes: running queue scripts (any family), plus one for C-lite if
#     calibration_clite.py runs, plus the lanes asked for <= 9;
#   - no replication lane runs; none of the asked-for lanes runs or has a log;
#   - every queued file exists with the LEAK2X2 lineage mark, and each queue validates (stage4_queue DRY_RUN);
#   - every reward model a queued cell reads exists (best_model.pt for seeds 101-110 under its root).
# Run from the iqlpref repo root on the box, in pt:
#   DRY_RUN=1 ./queues/leak2x2_launch.sh                      # checks only, all nine lanes
#   DRY_RUN=1 LANES="XA XB XC XD XE XF" ./queues/leak2x2_launch.sh
#   ./queues/leak2x2_launch.sh                                 # checks, then launches
set -uo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
  echo "ERROR: needs bash >= 4 (associative arrays); found $BASH_VERSION" >&2; exit 1
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }

declare -A GPUS=([XA]="0 1 2 3 4" [XB]="1 2 3 4 5" [XC]="0 1 3 4 5" [XD]="5 0 1 2 3" [XE]="0 1 2 4 5"
                 [XF]="2 3 4 5 0" [XG]="4 5 0 1 2" [XH]="3 4 5 0 1" [XI]="0 2 3 4 5")
read -ra ASK <<< "${LANES:-XA XB XC XD XE XF XG XH XI}"
MAX_LANES=9

fail=0
for L in "${ASK[@]}"; do
  [[ -n "${GPUS[$L]:-}" ]] || { echo "CHECK FAILED: unknown lane $L (XA-XI)"; fail=1; }
done
running=$(pgrep -fc 'stage4_queue[.]sh ')
clite=$(pgrep -fc 'calibration_clite[.]py run')          # C-lite holds a lane's place while it runs (§14.164, §14.232)
(( clite > 0 )) && running=$(( running + 1 ))
if (( running + ${#ASK[@]} > MAX_LANES )); then
  echo "CHECK FAILED: $running lane(s) in use now (queue scripts, plus C-lite if it runs); adding ${#ASK[@]} lane(s) would exceed $MAX_LANES." \
       "Start fewer: LANES=\"...\" with at most $(( MAX_LANES - running )) lane(s)"; fail=1
fi
n=$(pgrep -fc 'stage4_queue[.]sh .*repl[:]'); [[ "$n" == 0 ]] || { echo "CHECK FAILED: $n replication lane(s) still running"; fail=1; }
missing=0
for L in "${ASK[@]}"; do
  [[ -n "${GPUS[$L]:-}" ]] || continue
  if pgrep -f "stage4_queue[.]sh ${GPUS[$L]} 1 leak2x2[:]" > /dev/null || [[ -e "stage4_queue_$L.log" ]]; then
    echo "CHECK FAILED: lane $L runs already or stage4_queue_$L.log exists"; fail=1
  fi
  for item in $(grep -v '^#' "queues/leak2x2_$L.txt"); do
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
  if ! DRY_RUN=1 ./stage4_queue.sh "${GPUS[$L]}" 1 $(grep -v '^#' "queues/leak2x2_$L.txt") > /dev/null; then
    echo "CHECK FAILED: queues/leak2x2_$L.txt does not validate"; fail=1
  fi
done
[[ "$missing" == 0 ]] || { echo "CHECK FAILED: $missing reward model(s) missing (best_model.pt)"; fail=1; }
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed: $running lane(s) in use (C-lite: $(( clite > 0 ? 1 : 0 ))) + ${#ASK[@]} lane(s) <= $MAX_LANES; every file and model present."
for L in "${ASK[@]}"; do echo "  $L on \"${GPUS[$L]}\": $(grep -vc '^#' "queues/leak2x2_$L.txt") cells"; done
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would launch ${ASK[*]}."; exit 0; fi

for L in "${ASK[@]}"; do
  nohup ./stage4_queue.sh "${GPUS[$L]}" 1 $(grep -v '^#' "queues/leak2x2_$L.txt") > "stage4_queue_$L.log" 2>&1 &
  echo "lane $L launched (log stage4_queue_$L.log)"
  sleep 20                                   # stagger the sweeps' creation
done
echo "leak2x2 lanes now: $(pgrep -fc 'stage4_queue[.]sh .*leak2x2[:]')"

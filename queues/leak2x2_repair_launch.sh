#!/usr/bin/env bash
# The 2x2's one-agent repair lane (gp_reward-priors handoff §14.270; option (a) of §14.268, the author's choice).
# A cell that lost a seed is superseded (§14.73) and re-run whole as a fresh sweep of its unchanged file, by ONE
# wandb agent on ONE GPU, which takes the grid's 10 seeds one after another (about 2.6 days a cell).  One run more
# on the box, about a fifth of a lane.
#
# From the repo root (~/iqlpref), in pt:
#   DRY_RUN=1 ./queues/leak2x2_repair_launch.sh      # checks, and the queue's own dry run; launches nothing
#   ./queues/leak2x2_repair_launch.sh
# LANE (default XR) names the queue file queues/leak2x2_$LANE.txt and the log stage4_queue_$LANE.log.
# GPU (default 2) is the one GPU.  Nothing is launched if any check fails.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
LANE="${LANE:-XR}"; GPU="${GPU:-2}"
Q="queues/leak2x2_$LANE.txt"
[[ -f algorithms/offline/iql.py && -f "$Q" ]] || { echo "ERROR: run from the iqlpref repo root; $Q must exist (git pull)"; exit 1; }
ITEMS=()
while IFS= read -r line; do ITEMS+=("$line"); done < <(grep -v '^#' "$Q" | sed '/^[[:space:]]*$/d')   # bash 3 and 4
(( ${#ITEMS[@]} > 0 )) || { echo "ERROR: $Q lists no cell"; exit 1; }

fail=0
for it in "${ITEMS[@]}"; do
  f="${it#*:}"; f="${f%@*}"
  [[ -f "leak2x2_sweeps/$f.yaml" ]] || { echo "CHECK FAILED: leak2x2_sweeps/$f.yaml not found"; fail=1; }
  grep -q "\"file\": \"leak2x2_sweeps/$f\"" results/superseded_sweeps.json \
    || { echo "CHECK FAILED: $f has no superseded sweep in results/superseded_sweeps.json (git pull)"; fail=1; }
done
if pgrep -f "stage4_queue[.]sh $GPU 1 leak2x2[:]" > /dev/null || [[ -e "stage4_queue_$LANE.log" ]]; then
  echo "CHECK FAILED: lane $LANE runs already, or stage4_queue_$LANE.log exists"; fail=1
fi
nvidia-smi -i "$GPU" --query-gpu=index,name --format=csv,noheader > /dev/null 2>&1 \
  || { echo "CHECK FAILED: GPU $GPU not found by nvidia-smi"; fail=1; }
echo "lane $LANE: GPU $GPU, 1 agent, cells: ${ITEMS[*]}"
echo "queue scripts running now: $(pgrep -fc 'stage4_queue[.]sh ')  (the repair adds one agent, not a lane of five)"
(( fail == 0 )) || { echo "NOTHING LAUNCHED"; exit 1; }

DRY_RUN=1 ./stage4_queue.sh "$GPU" 1 "${ITEMS[@]}" || { echo "NOTHING LAUNCHED: the queue's dry run failed"; exit 1; }
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "DRY RUN OK: would run  nohup ./stage4_queue.sh \"$GPU\" 1 ${ITEMS[*]} > stage4_queue_$LANE.log 2>&1 &"
  exit 0
fi
nohup ./stage4_queue.sh "$GPU" 1 "${ITEMS[@]}" > "stage4_queue_$LANE.log" 2>&1 &
echo "LAUNCHED lane $LANE on GPU $GPU (pid $!); log stage4_queue_$LANE.log"

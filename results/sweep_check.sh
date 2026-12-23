#!/bin/bash
# sweep_check.sh -- the standing sweep check (gp_reward-priors HANDOFF §14.264).  Read-only: W&B and local files.
#
#   results/sweep_check.sh OUTDIR
#
# 1. One shared sweep listing (phase2_sweeps.py listing: two passes plus the backfill by id), which every tool
#    below reads through IQL_SWEEP_LISTING instead of listing twice itself.  Runs, states and scores stay live.
# 2. Every tool in parallel, the 2x2's ETA and extract included (they used to wait for the readouts).
#    Finished runs' curves come from results/.curve_cache (iql_score.run_curve); IQL_CURVE_CACHE=0 disables it.
# 3. The 2x2 readout's status, after its extract.
# Each tool writes OUTDIR/<name>.txt; OUTDIR/timing.txt records when each ended.
set -u
OUT=${1:?usage: results/sweep_check.sh OUTDIR}
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$OUT"
PY=/opt/anaconda3/envs/irl/bin/python
export IQL_SWEEP_LISTING="$OUT/listing.json"
stamp() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$OUT/timing.txt"; }

stamp start
$PY phase2_sweeps.py listing > "$OUT/listing.txt" 2>&1 || { stamp "listing FAILED"; echo "listing failed: $OUT/listing.txt"; exit 1; }
stamp listing

run() {  # run NAME cmd...
  local name=$1; shift
  ( "$@" > "$OUT/$name.txt" 2>&1; stamp "$name exit $?" ) &
}
run leak2x2    $PY results/lane_progress.py leak2x2
run addsel     $PY results/lane_progress.py addsel
run repl       $PY results/lane_progress.py repl
run replstatus $PY results/repl_readout.py status
run box        $PY results/box_status.py
run register   $PY phase2_sweeps.py register --write
run control    $PY results/control_readout.py
run leveling   $PY results/leveling_readout.py
run rq1        $PY results/rq1_readout.py
run rq1n       $PY results/rq1_readout.py --axis noise
run rescale    $PY results/rescale_readout.py
run rescalen   $PY results/rescale_readout.py --axis noise
run rescales   $PY results/rescale_readout.py --axis sensitivity
run ladder     $PY results/ladder_status.py
run laddern    $PY results/ladder_status.py --axis noise
run eta        $PY results/leak2x2_eta.py
( $PY results/leak2x2_readout.py extract > "$OUT/l2x2.txt" 2>&1 \
    && $PY results/leak2x2_readout.py status >> "$OUT/l2x2.txt" 2>&1; stamp "l2x2 exit $?" ) &
wait
stamp done
echo "CHECK DONE: $OUT"
cat "$OUT/timing.txt"

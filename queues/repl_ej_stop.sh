#!/usr/bin/env bash
# repl_ej_stop.sh -- stop the replication's repair lane EJ (handoff §14.198, the author's choice (a)).
#
# EJ was launched on §14.197's wrong damage count.  Only 2 seeds are lost, and the 10th lane cut the box's
# total throughput.  This:
#   1. stops EJ's QUEUE SCRIPT, so it starts nothing more (its items 2-3 are dropped);
#   2. CANCELS EJ's running sweep 709gb4nx (std_r64_antmaze_large_play_nmr, first wave about 15% done).
#      `wandb sweep --cancel` stops the sweep's agents and kills its runs.  It is superseded
#      (results/superseded_sweeps.json), so no readout reads it.
# The two damaged cells are re-run later by lane EK (queues/repl_repair_waiter.sh).
#
# Checks first and changes NOTHING if a check fails:
#   - EJ's queue script matches exactly one process;
#   - EJ's running sweep is 709gb4nx's file (its launch.sh on EJ's GPUs);
#   - wandb is on PATH.
# Run from the iqlpref repo root on the box, in pt:
#   DRY_RUN=1 ./queues/repl_ej_stop.sh     # checks only
#   ./queues/repl_ej_stop.sh               # checks, then stops EJ and cancels 709gb4nx
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f algorithms/offline/iql.py ]] || { echo "ERROR: not the iqlpref repo" >&2; exit 1; }

QPAT='stage4_queue[.]sh 1 2 3 4 5 1 repl[:]std_r64_antmaze_large_play_nmr@'          # EJ's queue script
LPAT='repl_sweeps/launch[.]sh std_r64_antmaze_large_play_nmr 1 2 3 4 5 1$'            # EJ's running sweep
SWEEP='champlin-university-of-arizona/IQL-pref/709gb4nx'

fail=0
n=$(pgrep -fc "$QPAT"); [[ "$n" == 1 ]] || { echo "CHECK FAILED: $n EJ queue scripts match (expected 1)"; fail=1; }
n=$(pgrep -fc "$LPAT"); [[ "$n" == 1 ]] || { echo "CHECK FAILED: $n EJ launch.sh processes for std_r64_antmaze_large_play_nmr (expected 1)"; fail=1; }
command -v wandb > /dev/null || { echo "CHECK FAILED: wandb not on PATH (activate pt)"; fail=1; }
if (( fail )); then echo "Nothing changed."; exit 1; fi
echo "Checks passed: EJ's queue script and its sweep (std_r64_antmaze_large_play_nmr, $SWEEP) are running."
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: would stop EJ's queue script and cancel $SWEEP."; exit 0; fi

pkill -f "$QPAT"
sleep 3
pgrep -f "$QPAT" > /dev/null && echo "WARNING: EJ's queue script is still alive"
wandb sweep --cancel "$SWEEP"
sleep 30
echo "EJ queue scripts: $(pgrep -fc "$QPAT") (expect 0); EJ launch.sh: $(pgrep -fc "$LPAT") (0 once the agents have exited)"

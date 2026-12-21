#!/usr/bin/env python
"""extract_grids.py -- Study 1's seed-0 normalization grids without terminals, frozen (gp_reward-priors HANDOFF
§14.242 item 8B; built §14.245).  Read-only on W&B; the figures pipeline's only W&B step for this float.

It runs control_readout.collect_grids UNCHANGED (the grids behind results/control_grid_winners.json): one
seed-0 sweep per reward x dataset over the eight normalization indices, without terminals, the movement
heuristic's included.  The BNN/CVaR hold applies through the collector.  Per run it keeps what
iql_score.score_run returns (the last-10 score, the evaluation count, the index), plus each grid's audit
notes and, for the heuristic, the with-terminals index it used (fixed in advance, §13.14).

Study 1 has NO with-terminals grid for the heuristic: its with-terminals index was fixed at 3 before any run.
Its with-terminals score at that index (seeds 1-10) is in snapshot_scoring.json (control cell "heuristic").

    python results/paper/extract_grids.py [--out results/paper/snapshot_grids.json]
"""

import argparse
import datetime
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.path.dirname(RESULTS)
sys.path.insert(0, RESULTS)
sys.path.insert(0, ROOT)

import hold                                                # noqa: E402

SNAPSHOT = os.path.join(HERE, "snapshot_grids.json")


def _git(path):
    sha = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    return {"commit": sha, "dirty": dirty}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=SNAPSHOT)
    hold.parse()
    a = ap.parse_args()
    import wandb
    import control_readout as C
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import phase2_sweeps as P
    sys.argv = _argv
    grids = C.collect_grids(wandb.Api(timeout=120), P)
    out = []
    for (v, kind), g in sorted(grids.items()):
        if not hold.INCLUDE and any(t in kind for t in ("BNN", "CVAR")):
            continue
        out.append({"dataset": v, "kind": kind, "sweep": g["sweep"], "anchor": g["anchor"], "grid": g["grid"],
                    "used_with_terminals": g.get("used"), "notes": g["notes"], "runs": g["runs"]})
    snap = {"meta": {"what": "Study 1's seed-0 normalization grids without terminals (control_readout.collect_grids)",
                     "extracted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                     "wandb": f"{P.ENTITY}/{P.IQL_PROJECT}", "iqlpref": _git(ROOT), "hold_include": hold.INCLUDE},
            "grids": out}
    tmp = a.out + ".tmp"
    json.dump(snap, open(tmp, "w"), indent=1)
    os.replace(tmp, a.out)
    print(f"wrote {os.path.relpath(a.out, ROOT)}: {len(out)} grids; "
          + ", ".join(sorted({g['kind'] for g in out})))
    return 0


if __name__ == "__main__":
    sys.exit(main())

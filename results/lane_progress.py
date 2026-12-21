#!/usr/bin/env python
"""lane_progress.py -- per-lane progress of a queued set of IQL sweep files (sweep-check helper).

Matches every W&B sweep in IQL-pref to a file of the set by its exact (program, parameters),
as wandb_backup's index does, then counts each queue file's items: complete (every run
finished), running (finished / launched), not launched.  States only -- no score is read.

    /opt/anaconda3/envs/irl/bin/python results/lane_progress.py repl      # the replication, EA-EI
    /opt/anaconda3/envs/irl/bin/python results/lane_progress.py normtest  # the normalization test
"""

import glob
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SETS = {"repl": ("repl_sweeps", "repl_E?.txt", 10),
        "normtest": ("norm_sweeps", "normtest_[B-D]?.txt", None),
        "addsel": ("addsel_sweeps", "addsel_F?.txt", 5),           # §14.185 step 1: seeds 201-205
        "leak2x2": ("leak2x2_sweeps", "leak2x2_X?.txt", 10)}       # §14.228 item 2, the 2x2: seeds 101-110


def main(which):
    import wandb
    import wandb_backup as B
    d, qglob, want = SETS[which]
    files = {}
    for f in sorted(glob.glob(os.path.join(ROOT, d, "*.yaml"))):
        y = yaml.safe_load(open(f))
        files[B._canon((y.get("program"), y["parameters"]))] = os.path.basename(f)[:-5]
    import json
    sup = os.path.join(ROOT, "results", "superseded_sweeps.json")
    seen = set(json.load(open(sup))) if os.path.exists(sup) else set()   # superseded: skipped, as iql_sweeps does
    st = {}
    api = wandb.Api(timeout=120)
    listing = (sw for _ in range(2)    # read twice: a sweep created mid-listing can push another past a
               for sw in api.project("IQL-pref", entity="champlin-university-of-arizona").sweeps())   # page (§14.233)
    for sw in listing:
        if sw.id in seen:              # W&B's listing sometimes returns a sweep twice (§14.73, §14.199)
            continue
        seen.add(sw.id)
        c = dict(sw.config)
        k = B._canon((c.get("program"), c.get("parameters")))
        if k in files:
            runs = list(sw.runs)
            st.setdefault(files[k], []).append((sw.id, sum(r.state == "finished" for r in runs), len(runs),
                                                sum(r.state in ("crashed", "failed") for r in runs)))

    def size(name):
        return want or (8 if name.startswith("grid") else 10)

    done = sum(1 for f in files.values() if f in st and st[f][0][1] == size(f))
    print(f"{which}: {len(st)} of {len(files)} files launched; complete {done}/{len(files)}; "
          f"dup files {[f for f, v in st.items() if len(v) > 1]}; failed runs {[(f, v) for f, v in st.items() if v[0][3]]}")
    for q in sorted(glob.glob(os.path.join(ROOT, "queues", qglob))):
        its = [l.strip().split(":", 1)[1].split("@")[0] for l in open(q) if l.strip() and not l.startswith("#")]
        c = sum(1 for i in its if i in st and st[i][0][1] == size(i))
        run = [(i, st[i][0][1], st[i][0][2]) for i in its if i in st and st[i][0][1] != size(i)]
        print(f"  {os.path.basename(q)[:-4].split('_')[-1]}: {c}/{len(its)} complete; running {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "repl"))

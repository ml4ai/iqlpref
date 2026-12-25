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
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    sys.path.insert(0, ROOT)
    import phase2_sweeps as P
    sys.argv = _argv
    st = {}
    api = wandb.Api(timeout=120)
    # iql_sweeps: each sweep once, superseded skipped, the backfill by id, and in a check the shared listing
    # (§14.264, §14.272: this tool's own double listing missed an addsel sweep on 12-25)
    for sw in P.iql_sweeps(api):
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
    queues = {os.path.basename(q)[:-4].split("_")[-1]: q for q in sorted(glob.glob(os.path.join(ROOT, "queues", qglob)))}
    moved = repair_moves(queues)
    for L, q in queues.items():
        its = queue_items(q)
        gone = [i for i in its if moved.get(i, L) != L]
        its = [i for i in its if i not in gone]
        c = sum(1 for i in its if i in st and st[i][0][1] == size(i))
        run = [(i, st[i][0][1], st[i][0][2]) for i in its if i in st and st[i][0][1] != size(i)]
        note = "; moved to repair: " + ", ".join(f"{i} -> {moved[i]}" for i in gone) if gone else ""
        print(f"  {L}: {c}/{len(its)} complete; running {run}{note}")
    return 0


def queue_items(q):
    return [l.strip().split(":", 1)[1].split("@")[0] for l in open(q) if l.strip() and not l.startswith("#")]


def is_repair(q):
    """A repair queue says so in its header comment (queues/leak2x2_XR.txt, handoff §14.270)."""
    return any(l.startswith("#") and "repair lane" in l for l in open(q))


def repair_moves(queues):
    """{item: repair lane} for every item of a repair queue: shown there, not on its original lane."""
    return {i: L for L, q in queues.items() if is_repair(q) for i in queue_items(q)}


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        a, r = os.path.join(d, "leak2x2_XA.txt"), os.path.join(d, "leak2x2_XR.txt")
        open(a, "w").write("# lane XA\nleak2x2:c1\nleak2x2:c2@x\n\n")
        open(r, "w").write("# The 2x2's one-agent repair lane\nleak2x2:c2\n")
        assert queue_items(a) == ["c1", "c2"] and not is_repair(a) and is_repair(r)
        assert repair_moves({"XA": a, "XR": r}) == {"c2": "XR"}
    print("selftest OK")
    return 0


if __name__ == "__main__" and "--selftest" in sys.argv:
    sys.exit(selftest())
if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "repl"))

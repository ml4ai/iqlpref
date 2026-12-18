#!/usr/bin/env python
"""extract_scoring.py -- the scoring-statistic ablation's data, frozen (gp_reward-priors HANDOFF §14.221;
built §14.222).  DESCRIPTIVE.  The only step of this analysis that touches W&B (read-only).

It runs Study 1's collectors UNCHANGED, the same ones the readouts run, so the cells, their
audits and the BNN/CVaR hold are exactly the readouts':
    anchor            eval_readout.collect                       full data, with terminals
    timeonly          eval_readout.collect_timeonly              the pre-fix PT cells (a control)
    ctrl              control_readout.collect_controls           every control cell, the shift arms
                                                                 (lev*_, R included), ties, leak-free
    std_/cand_sparsity, std_/cand_noise   exp_readout.collect_exp    both ladders, both protocols
    std_/cand_sens    exp_readout.collect_exp(levels n01o..)     the noise ladder's sensitivity arm
    rescale_<axis>    rescale_readout.companion_cells            the rescaling companions
    normtest          normtest_readout.collect                   the normalization test's cells and floor
    repl              repl_readout.collect                       the replication (seeds 101-110)
While they run, iql_score.run_curve is wrapped: every curve a collector fetches is kept once, by
run id, with the run's sweep, seed, state and the config fields the labels need.  The wrapper
returns exactly what run_curve returns, so no collector's behaviour changes.

Per run the snapshot keeps the evaluation count, evaluations 191-200 (in training order), the
maximum over all evaluations and where it fell.  That is all §14.221 needs: L10 = mean of 191-200,
LAST = evaluation 200, MAX.  A run without all 200 evaluations is kept with its count, and the
renderer lists and skips it.  Selection grids (seeds 0 and 100) are not collected: one run per
index, so no between-seed spread.

The accuracy each registered reading needs (§14.221 item 4e reruns them) is frozen beside:
Study 1's (exp/rq1_accuracy.json, with its logged-accuracy cross-check) and the replication's
(exp/rq1_accuracy_repl.json), each as {value} or {reason}.

    python results/paper/extract_scoring.py [--out results/paper/snapshot_scoring.json]
    python results/paper/extract_scoring.py --selftest
Run it after the replication's last cells (EM) finish.  It takes about as long as a sweep check;
run it in the background, not beside a sweep check.
"""

import argparse
import datetime
import hashlib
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
import iql_score                                           # noqa: E402

SNAPSHOT = os.path.join(HERE, "snapshot_scoring.json")
TAIL = 10                                                  # evaluations 191-200
HELD = ("BNN", "ENS_CVAR", "bnn", "ens_cvar", "CVAR")


def _git(path):
    sha = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    return {"commit": sha, "dirty": dirty}


def _sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


def run_record(run_id, sweep, cfg, state, scores):
    """What the snapshot keeps of one run's curve (scores in training order)."""
    xs = [float(x) for x in scores]
    imax = max(range(len(xs)), key=lambda i: xs[i]) if xs else None
    return {"run": run_id, "sweep": sweep, "seed": cfg.get("seed"), "state": state,
            "drop_terminals": bool(cfg.get("drop_terminals", False)),
            "index": cfg.get("normalize_reward"), "config_path": cfg.get("config_path"),
            "reward_model_root": cfg.get("reward_model_root"),
            "n_points": len(xs), "tail": xs[-TAIL:], "max": xs[imax] if xs else None,
            "argmax": imax + 1 if xs else None}


class Recorder:
    """Wraps iql_score.run_curve: same return value, and every curve kept once by run id."""

    def __init__(self):
        self.runs = {}
        self._orig = None

    def __enter__(self):
        self._orig = iql_score.run_curve
        orig = self._orig

        def wrapped(run, *args, **kwargs):
            if run.id in self.runs and "_curve" in self.runs[run.id]:
                c = self.runs[run.id]["_curve"]
                return list(c[0]), list(c[1])
            steps, scores = orig(run, *args, **kwargs)
            rec = run_record(run.id, getattr(run, "sweep_name", None), run.config or {}, run.state, scores)
            rec["_curve"] = (list(steps), list(scores))
            self.runs[run.id] = rec
            return steps, scores

        iql_score.run_curve = wrapped
        return self

    def __exit__(self, *exc):
        iql_score.run_curve = self._orig
        return False

    def records(self):
        return {k: {f: x for f, x in v.items() if f != "_curve"} for k, v in self.runs.items()}


def held(key):
    return not hold.INCLUDE and any(t in str(x) for x in (key if isinstance(key, (list, tuple)) else [key]) for t in HELD)


def cell_record(group, key, cell):
    return {"group": group, "key": [str(x) for x in (key if isinstance(key, (list, tuple)) else [key])],
            "sweep": cell.get("sweep"), "index": cell.get("index"), "name": cell.get("name"),
            "audit": list(cell.get("audit", [])), "incomplete": list(cell.get("incomplete", []))}


def accuracy_records(acc):
    return [{"key": list(k), "value": v if isinstance(v, float) else None,
             "reason": None if isinstance(v, float) else str(v)} for k, v in sorted(acc.items(), key=str)]


def collect_all(api, P, winners, gwin):
    """{group: {key: cell}}, notes -- every collector, unchanged."""
    import control_readout as C
    import eval_readout as R
    import exp_readout as X
    import normtest as NT
    import normtest_readout as NR
    import replication as Y
    import repl_readout as RP
    import rescale_readout as RS
    groups, notes = {}, []

    def take(name, got):
        cells, n = got[0], got[-1]
        groups[name] = cells
        notes.extend(n)
        print(f"  {name}: {len(cells)} cells", flush=True)

    take("anchor", R.collect(api, P, winners))
    take("timeonly", R.collect_timeonly(api, P))
    take("ctrl", C.collect_controls(api, P, winners, gwin))
    for axis in ("sparsity", "noise"):
        take(f"std_{axis}", X.collect_exp(api, P, winners, axis, "standard"))
        take(f"cand_{axis}", X.collect_exp(api, P, gwin, axis, "candidate"))
    take("std_sens", X.collect_exp(api, P, winners, "noise", "standard", levels=RS.ORACLE_LEVELS))
    take("cand_sens", X.collect_exp(api, P, gwin, "noise", "candidate", levels=RS.ORACLE_LEVELS))
    sp = P.spec()
    for axis in ("sparsity", "noise", "sensitivity"):
        take(f"rescale_{axis}", RS.companion_cells(api, P, sp, gwin, axis))
    cells, zeros, n = NR.collect(api, P, NT)
    groups["normtest"] = cells
    groups["normtest_zero"] = zeros
    notes.extend(n)
    print(f"  normtest: {len(cells)} cells, {len(zeros)} floor cells", flush=True)
    take("repl", RP.collect(api, P, Y))
    return groups, notes


def build(groups, runs, notes, meta, extra):
    """The snapshot (pure): held cells dropped, every run kept once."""
    cells = []
    for g, cs in groups.items():
        for key, cell in sorted(cs.items(), key=lambda kv: str(kv[0])):
            if cell is None or held(key) or held(cell.get("name") or ""):
                continue
            cells.append(cell_record(g, key, cell))
    sweeps = {c["sweep"] for c in cells}
    keep = {k: r for k, r in runs.items() if r["sweep"] in sweeps}
    snap = {"meta": dict(meta, notes=[x for x in notes if not held(x)],
                         n_cells=len(cells), n_runs=len(keep)),
            "cells": cells, "runs": [keep[k] for k in sorted(keep)]}
    snap.update(extra)
    return snap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=SNAPSHOT)
    ap.add_argument("--selftest", action="store_true")
    hold.parse()
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import wandb
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import phase2_sweeps as P
    sys.argv = _argv
    import repl_readout as RP
    import rq1_readout as Q
    winners_path = os.path.join(ROOT, "phase2_winners.json")
    gwin_path = os.path.join(ROOT, P.GRID_WINNERS)
    winners, gwin = json.load(open(winners_path)), json.load(open(gwin_path))
    api = wandb.Api(timeout=120)
    with Recorder() as rec:
        groups, notes = collect_all(api, P, winners, gwin)
    logged = Q.logged_accuracies()
    acc1, n1 = Q.load_accuracy(Q.ACC_PATH, logged)
    acc_r, n2 = Q.load_accuracy(RP.ACC_PATH, logged if os.path.exists(RP.ACC_PATH) else None)
    meta = {"what": "§14.221 scoring-statistic ablation: every Study 1 evaluation run's last ten evaluations "
                    "and maximum, the collectors' cells, and the accuracies the registered readings need",
            "extracted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "wandb": f"{P.ENTITY}/{P.IQL_PROJECT}", "tail": TAIL, "eval_points": iql_score.EVAL_POINTS,
            "iqlpref": _git(ROOT), "gp_reward_priors": _git(os.path.join(ROOT, "gp_reward-priors")),
            "inputs": {os.path.relpath(p, ROOT): _sha256(p) for p in (winners_path, gwin_path, Q.ACC_PATH, RP.ACC_PATH)},
            "hold_include": hold.INCLUDE}
    snap = build(groups, rec.records(), notes + n1 + n2, meta,
                 {"winners": winners, "grid_winners": gwin,
                  "accuracy": accuracy_records(acc1), "accuracy_repl": accuracy_records(acc_r)})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(snap, f, indent=0, sort_keys=False)
        f.write("\n")
    os.replace(tmp, a.out)
    short = sum(r["n_points"] != iql_score.EVAL_POINTS for r in snap["runs"])
    print(f"wrote {os.path.relpath(a.out, ROOT)}: {snap['meta']['n_cells']} cells, {snap['meta']['n_runs']} runs "
          f"({short} without {iql_score.EVAL_POINTS} evaluations)")
    return 0


def selftest():
    # the wrapper returns run_curve's value unchanged and keeps each run once
    class FakeRun:
        def __init__(self, i, seed):
            self.id, self.sweep_name, self.state = f"r{i}", "sw1", "finished"
            self.config = {"seed": seed, "drop_terminals": True, "normalize_reward": 0}
    calls = []
    real = iql_score.run_curve
    iql_score.run_curve = lambda run, *a, **k: (calls.append(run.id), (list(range(200)), [i / 1000 for i in range(200)]))[1]
    try:
        with Recorder() as rec:
            s1 = iql_score.run_curve(FakeRun(1, 3))
            s2 = iql_score.run_curve(FakeRun(1, 3))
            iql_score.run_curve(FakeRun(2, 4))
        assert s1 == s2 == (list(range(200)), [i / 1000 for i in range(200)])
        assert calls == ["r1", "r2"], calls                       # fetched once per run
        assert iql_score.run_curve is not rec                      # restored below
    finally:
        iql_score.run_curve = real
    r = rec.records()["r1"]
    assert r["tail"] == [i / 1000 for i in range(190, 200)] and r["max"] == 0.199 and r["argmax"] == 200
    assert r["n_points"] == 200 and r["seed"] == 3 and r["drop_terminals"] is True and "_curve" not in r
    # build: held cells dropped, runs kept only for kept cells' sweeps
    hold.INCLUDE = False
    groups = {"ctrl": {("medium-play", "noterm_BNN_CVAR"): {"sweep": "swB", "audit": [], "incomplete": []},
                       ("medium-play", "atwin_PT"): {"sweep": "sw1", "audit": [], "incomplete": [], "index": 4}}}
    runs = {"r1": dict(r, sweep="sw1"), "rB": dict(r, run="rB", sweep="swB")}
    snap = build(groups, runs, ["BNN note", "kept note"], {"x": 1}, {})
    assert [c["key"] for c in snap["cells"]] == [["medium-play", "atwin_PT"]]
    assert [x["run"] for x in snap["runs"]] == ["r1"] and snap["meta"]["notes"] == ["kept note"]
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

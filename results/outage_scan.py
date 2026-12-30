#!/usr/bin/env python
"""outage_scan.py -- what survived the 2026-12-29/30 shutdown of the GPU box (university cybersecurity incident),
and what must be re-run (gp_reward-priors HANDOFF §14.288).  READ-ONLY on W&B; writes only its report.

Every 2x2 file (leak2x2_sweeps, 352) and every repair-lane cell, matched to its W&B sweep(s) by exact (program,
parameters) through phase2_sweeps.iql_sweeps (superseded sweeps skipped, the backfill by id), is classed:
    COMPLETE        a sweep whose every seed has a FINISHED run
    DAMAGED         a sweep with a seed whose run is crashed / failed / killed, or still "running" with no
                    heartbeat for STALE_H hours (the box is off: W&B has not marked it yet) -- the seeds
                    finished are listed
    PENDING         a sweep with runs that are neither finished nor damaged (none should exist while the box is
                    off; on a later scan, runs restarted after the box came back)
    NOT LAUNCHED    no sweep
Per lane (its queue file, in queue order), the cells in each class, and the box's last heartbeat (when it stopped).
No score is read: states and times only.

    python results/outage_scan.py [--stale-hours 2] [--out FILE]
    python results/outage_scan.py --selftest
"""

import argparse
import collections
import datetime as dt
import glob
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
STALE_H = 2.0


def t(x):
    return dt.datetime.fromisoformat(str(x).replace("Z", "+00:00")) if x else None


def classify(runs, want, now, stale_h=STALE_H):
    """runs: [(seed, state, heartbeat)].  -> (class, finished seeds, damaged seeds, other seeds)."""
    by = {}
    for seed, state, hb in runs:
        by.setdefault(seed, []).append((state, hb))
    fin, dmg, oth = [], [], []
    for s in want:
        rs = by.get(s, [])
        if any(st == "finished" for st, _ in rs):
            fin.append(s)
        elif any(st in ("crashed", "failed", "killed") for st, _ in rs) or \
                any(st == "running" and hb and (now - hb).total_seconds() > stale_h * 3600 for st, hb in rs):
            dmg.append(s)
        else:
            oth.append(s)
    if len(fin) == len(want):
        return "COMPLETE", fin, dmg, oth
    if dmg:
        return "DAMAGED", fin, dmg, oth
    return "PENDING", fin, dmg, oth


def queues():
    """{lane: [file names]} from queues/leak2x2_X?.txt (the nine lanes and the repair lanes)."""
    out = {}
    for q in sorted(glob.glob(os.path.join(ROOT, "queues", "leak2x2_X?.txt"))):
        L = os.path.basename(q)[:-4].split("_")[-1]
        out[L] = [x.strip().split(":", 1)[1].split("@")[0] for x in open(q) if x.strip() and not x.startswith("#")]
    return out


def scan(stale_h):
    import wandb
    import wandb_backup as B
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import phase2_sweeps as P
    sys.argv = _argv
    files = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "leak2x2_sweeps", "*.yaml"))):
        y = yaml.safe_load(open(f))
        files[B._canon((y.get("program"), y["parameters"]))] = (os.path.basename(f)[:-5], y["parameters"])
    api = wandb.Api(timeout=120)
    now = dt.datetime.now(dt.timezone.utc)
    by_file, last_hb = collections.defaultdict(list), None
    for sw in P.iql_sweeps(api):
        k = B._canon((sw.config.get("program"), sw.config.get("parameters")))
        if k not in files:
            continue
        name, params = files[k]
        seeds = P.flat(params).get("seed")
        want = seeds if isinstance(seeds, list) else [seeds]
        runs = []
        for r in sw.runs:
            hb = t(r._attrs.get("heartbeatAt"))
            runs.append((r.config.get("seed"), r.state, hb))
            if hb and (last_hb is None or hb > last_hb):
                last_hb = hb
        by_file[name].append({"sweep": sw.id, "state": sw.state, "class": classify(runs, want, now, stale_h),
                              "states": dict(collections.Counter(st for _, st, _ in runs))})
    return files, by_file, last_hb, now


def report(files, by_file, last_hb, now, out=print):
    names = sorted(n for n, _ in files.values())
    out(f"OUTAGE SCAN (read-only), {now:%Y-%m-%d %H:%M UTC}. Last heartbeat of any 2x2 run: "
        f"{last_hb:%Y-%m-%d %H:%M UTC}" if last_hb else "no heartbeat")
    cls = {}
    for n in names:
        sws = by_file.get(n, [])
        if not sws:
            cls[n] = ("NOT LAUNCHED", None)
        else:
            best = sorted(sws, key=lambda s: ["COMPLETE", "PENDING", "DAMAGED"].index(s["class"][0]))[0]
            cls[n] = (best["class"][0], best)
    tot = collections.Counter(c for c, _ in cls.values())
    out(f"352 files: " + ", ".join(f"{k} {tot[k]}" for k in ("COMPLETE", "DAMAGED", "PENDING", "NOT LAUNCHED")))
    for L, items in queues().items():
        c = collections.Counter(cls[i][0] for i in items if i in cls)
        out(f"\n{L}: {len(items)} cells -- " + ", ".join(f"{k} {c[k]}" for k in ("COMPLETE", "DAMAGED", "PENDING", "NOT LAUNCHED") if c[k]))
        for i in items:
            k, s = cls.get(i, ("?", None))
            if k in ("DAMAGED", "PENDING"):
                _, fin, dmg, oth = s["class"]
                out(f"    {k:8s} {i:55s} sweep {s['sweep']} ({s['state']}): finished seeds {fin}; damaged {dmg}; other {oth}")
        nl = [i for i in items if cls.get(i, ("",))[0] == "NOT LAUNCHED"]
        if nl:
            out(f"    NOT LAUNCHED: {len(nl)}, first {nl[0]}")
    return cls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stale-hours", type=float, default=STALE_H)
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    files, by_file, last_hb, now = scan(a.stale_hours)
    lines = []
    report(files, by_file, last_hb, now, out=lambda s: (print(s), lines.append(s)))
    if a.out:
        open(a.out, "w").write("\n".join(lines) + "\n")
    return 0


def selftest():
    now = dt.datetime(2026, 12, 30, 12, tzinfo=dt.timezone.utc)
    h = lambda x: now - dt.timedelta(hours=x)
    want = list(range(101, 111))
    full = [(s, "finished", h(10)) for s in want]
    assert classify(full, want, now)[0] == "COMPLETE"
    part = [(s, "finished", h(10)) for s in want[:5]] + [(s, "running", h(5)) for s in want[5:]]
    k, fin, dmg, oth = classify(part, want, now)
    assert k == "DAMAGED" and fin == want[:5] and dmg == want[5:] and oth == []
    live = [(s, "finished", h(10)) for s in want[:5]] + [(s, "running", h(0.1)) for s in want[5:]]
    assert classify(live, want, now)[0] == "PENDING"
    crash = [(s, "finished", h(10)) for s in want[:9]] + [(110, "crashed", h(30))]
    assert classify(crash, want, now)[:3] == ("DAMAGED", want[:9], [110])
    rerun = crash + [(110, "finished", h(1))]                 # a seed crashed then finished: counts as finished
    assert classify(rerun, want, now)[0] == "COMPLETE"
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

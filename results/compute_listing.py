#!/usr/bin/env python
"""compute_listing.py -- compute for the ICML appendix D (gp_reward-priors HANDOFF §14.255 item 3; author's word §14.258).
DESCRIPTIVE.  Read-only.

extract  W&B, read-only.  Every run of IQL-pref and of the reward-model projects (MR-, PT-, NMR-, BNN-training),
         LIGHTWEIGHT listing only (id, sweep, state, createdAt, heartbeatAt): no config and no summary is fetched,
         so no result of any run -- held arms included (§14.1) -- is read.  Plus every sweep's config (program and
         parameters), for filing and for the IQL-settings check.  Each listing is read twice (§14.233).
         Writes results/paper/snapshot_compute.json (untracked).
report   offline, from the snapshot.  Files each IQL sweep by an EXACT (program, parameters) match to a sweep file in
         this repo, then by folder; unmatched sweeps by their seeds.  Per category: runs (finished / all), run-hours
         (heartbeatAt - createdAt, wall clock), and GPU-hours ESTIMATED as each run's share of min(N(t), 6), N(t) the
         number of runs in the listing alive at t on the 6-GPU box.  The 2x2 is projected to its 3,520 runs at its
         finished runs' mean.  Also checks every IQL sweep's parameters for an override of the IQL settings.

    python results/compute_listing.py extract
    python results/compute_listing.py report
    python results/compute_listing.py --selftest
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
SNAP = os.path.join(HERE, "paper", "snapshot_compute.json")
ENTITY = "champlin-university-of-arizona"
IQL = "IQL-pref"
RM = ("MR-training", "PT-training", "NMR-training", "BNN-training")
GPUS = 6
IQL_KEYS = ("iql_tau", "beta", "discount", "batch_size", "actor_lr", "qf_lr", "vf_lr", "tau", "max_timesteps",
            "eval_freq", "n_episodes", "normalize", "iql_deterministic")
FOLDER = {"mr_sweeps": "original", "pt_sweeps": "original", "nmr_sweeps": "original", "tr_sweeps": "original",
          "ensemble_sweeps": "original", "bnn_sweeps": "held", "ctrl_sweeps": "original_controls",
          "repl_sweeps": "replication", "norm_sweeps": "normtest", "leak2x2_sweeps": "2x2",
          "goalprog_sweeps": "positive_control", "addsel_sweeps": "addsel"}
LABEL = {"original": "Original study: ladders and anchors", "original_controls": "Original study: controls, ablations",
         "held": "Held arms (BNN; ensemble CVaR)", "replication": "Replication", "normtest": "Normalization test",
         "2x2": "The 2x2 (projected)", "positive_control": "Positive control", "addsel": "Added-dataset selection",
         "selection_seed0": "Selection grids (seed 0, unmatched)", "unmatched": "Unmatched sweeps", "no_sweep": "Runs outside sweeps"}
N_2X2 = 3520


def _norm(x):
    """Numbers as floats (W&B stores 0 where a sweep file has 0.0), recursively."""
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    return x


def canon(x):
    return json.dumps(_norm(x), sort_keys=True, default=str)


def local_files():
    """{canon((program, parameters)): (path, category)} for every IQL-pref sweep file in the repo."""
    out = {}
    for f in glob.glob(os.path.join(ROOT, "**", "*.yaml"), recursive=True):
        rel = os.path.relpath(f, ROOT)
        if rel.startswith("wandb/") or "/out/" in rel:
            continue
        try:
            y = yaml.safe_load(open(f))
        except Exception:
            continue
        if not isinstance(y, dict) or y.get("project") != IQL or "parameters" not in y:
            continue
        top = rel.split("/")[0]
        cat = FOLDER.get(top, "unmatched")
        if top == "ensemble_sweeps" and "cvar" in os.path.basename(rel):
            cat = "held"
        out[canon((y.get("program"), y["parameters"]))] = (rel, cat)
    return out


def seeds_of(params):
    s = params.get("seed", {})
    v = s.get("values", [s.get("value")] if "value" in s else [])
    return sorted(x for x in v if x is not None)


def file_sweep(cfg, files):
    key = canon((cfg.get("program"), cfg.get("parameters", {})))
    if key in files:
        return files[key][1], files[key][0]
    s = seeds_of(cfg.get("parameters", {}))
    if s == [0]:
        return "selection_seed0", None
    return "unmatched", None


def ts(x):
    return dt.datetime.fromisoformat(x.replace("Z", "+00:00")).replace(tzinfo=dt.timezone.utc).timestamp()


def gpu_shares(intervals, gpus=GPUS):
    """intervals: [(start, end)].  Each one's share of min(N(t), gpus) dt, N(t) the number alive at t (sweep line)."""
    ev = sorted([(s, 1, i) for i, (s, e) in enumerate(intervals)] + [(e, -1, i) for i, (s, e) in enumerate(intervals)],
                key=lambda t: (t[0], -t[1]))
    share = [0.0] * len(intervals)
    alive, last = set(), None
    acc = 0.0                       # cumulative per-run share since the start
    mark = {}
    for t, kind, i in ev:
        if last is not None and alive:
            acc += (t - last) * min(len(alive), gpus) / len(alive)
        last = t
        if kind == 1:
            alive.add(i)
            mark[i] = acc
        else:
            alive.discard(i)
            share[i] = acc - mark[i]
    return share


def extract():
    import wandb
    api = wandb.Api(timeout=120)
    snap = {"meta": {"extracted_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                     "note": "lightweight run listing (no config, no summary) + sweep configs"},
            "runs": {}, "sweeps": {}}
    for proj in (IQL,) + RM:
        for _ in range(2):
            for sw in api.project(proj, entity=ENTITY).sweeps():
                if sw.id not in snap["sweeps"]:
                    snap["sweeps"][sw.id] = {"project": proj, "name": sw.name,
                                             "config": {"program": sw.config.get("program"),
                                                        "parameters": sw.config.get("parameters", {}),
                                                        "method": sw.config.get("method")}}
            for r in api.runs(f"{ENTITY}/{proj}", per_page=1000, lazy=True):
                a = r._attrs
                snap["runs"][f"{proj}/{r.id}"] = {"project": proj, "sweep": a.get("sweepName"), "state": a.get("state"),
                                                  "created": a.get("createdAt"), "heartbeat": a.get("heartbeatAt")}
        print(f"{proj}: {sum(1 for v in snap['runs'].values() if v['project'] == proj)} runs, "
              f"{sum(1 for v in snap['sweeps'].values() if v['project'] == proj)} sweeps", file=sys.stderr)
    json.dump(snap, open(SNAP, "w"), indent=0)
    print(f"wrote {SNAP}")
    return 0


def aggregate(snap):
    """({(project or "IQL", category): {"all", "finished", "h", "gpu_h", "h_fin"}}, sweep_cat, intervals) -- pure."""
    files = local_files()
    sweep_cat = {}
    for sid, s in snap["sweeps"].items():
        if s["project"] == IQL:
            sweep_cat[sid] = file_sweep(s["config"], files)
    runs = [dict(v, key=k) for k, v in snap["runs"].items() if v["created"] and v["heartbeat"]]
    iv = [(ts(r["created"]), max(ts(r["heartbeat"]), ts(r["created"]))) for r in runs]
    share = gpu_shares(iv)
    agg = collections.defaultdict(lambda: {"all": 0, "finished": 0, "h": 0.0, "gpu_h": 0.0, "h_fin": 0.0})
    for r, (s, e), g in zip(runs, iv, share):
        if r["project"] == IQL:
            cat = sweep_cat.get(r["sweep"], ("no_sweep", None))[0] if r["sweep"] else "no_sweep"
            key = ("IQL", cat)
        else:
            key = (r["project"], "selection sweeps" if r["sweep"] else "trained outside sweeps")
        a = agg[key]
        a["all"] += 1
        a["h"] += (e - s) / 3600
        a["gpu_h"] += g / 3600
        if r["state"] == "finished":
            a["finished"] += 1
            a["h_fin"] += (e - s) / 3600
    return agg, sweep_cat, iv


def project_2x2(agg):
    """(run-h, GPU-h est) of the 2x2 at all N_2X2 runs: its finished runs' mean run-h, its listed runs' mean GPU-h."""
    x = agg[("IQL", "2x2")]
    return N_2X2 * x["h_fin"] / x["finished"], N_2X2 * x["gpu_h"] / x["all"]


def report():
    snap = json.load(open(SNAP))
    agg, sweep_cat, iv = aggregate(snap)
    print(f"snapshot {snap['meta']['extracted_utc']}: {len(snap['runs'])} runs, {len(snap['sweeps'])} sweeps")
    print(f"{'':48s} {'finished':>8s} {'all':>7s} {'run-h':>9s} {'GPU-h est':>10s}")
    tot = collections.Counter()
    for key in sorted(agg, key=str):
        a = agg[key]
        lab = LABEL.get(key[1], key[1]) if key[0] == "IQL" else f"{key[0]}: {key[1]}"
        print(f"{('IQL: ' if key[0] == 'IQL' else '') + lab:48s} {a['finished']:8d} {a['all']:7d} {a['h']:9.0f} {a['gpu_h']:10.0f}")
        for k in ("finished", "all", "h", "gpu_h"):
            tot[k] += a[k]
    print(f"{'TOTAL (as listed)':48s} {tot['finished']:8d} {tot['all']:7d} {tot['h']:9.0f} {tot['gpu_h']:10.0f}")
    x = agg[("IQL", "2x2")]
    if x["finished"]:
        per = x["h_fin"] / x["finished"]
        g_per = x["gpu_h"] / max(x["all"], 1)
        print(f"2x2 projected to {N_2X2} runs: {N_2X2 * per:.0f} run-h, {N_2X2 * g_per:.0f} GPU-h est "
              f"(finished mean {per:.2f} run-h; {x['finished']} of {N_2X2} finished)")
    span = (min(s for s, _ in iv), max(e for _, e in iv))
    busy = sum(gpu_shares(iv))
    print(f"listing spans {dt.datetime.utcfromtimestamp(span[0]):%Y-%m-%d} to {dt.datetime.utcfromtimestamp(span[1]):%Y-%m-%d}; "
          f"GPU-h estimate total {busy / 3600:.0f} (bound: {GPUS} GPUs x span = {GPUS * (span[1] - span[0]) / 3600:.0f})")
    unmatched = [(sid, sweep_cat[sid][0]) for sid in sweep_cat if sweep_cat[sid][0] in ("unmatched", "selection_seed0")]
    print(f"IQL sweeps filed by exact file match: {sum(1 for v in sweep_cat.values() if v[1])} of {len(sweep_cat)}; "
          f"seed-0 unmatched {sum(1 for _, c in unmatched if c == 'selection_seed0')}; other unmatched "
          f"{sum(1 for _, c in unmatched if c == 'unmatched')}")
    over = collections.Counter()
    for sid, s in snap["sweeps"].items():
        if s["project"] != IQL:
            continue
        p = s["config"]["parameters"]
        for k in IQL_KEYS:
            if k in p:
                over[(k, canon(p[k]))] += 1
        cp = canon(p.get("config_path", {}))
        if "antmaze" not in cp:
            over[("config_path", cp)] += 1
    print("IQL sweeps overriding an IQL setting, or not on an AntMaze config:", dict(over) or "none")
    return 0


def selftest():
    sh = gpu_shares([(0, 10), (0, 10)], gpus=1)
    assert abs(sh[0] - 5) < 1e-9 and abs(sh[1] - 5) < 1e-9, sh
    sh = gpu_shares([(0, 10), (5, 15)], gpus=6)
    assert sh == [10.0, 10.0], sh
    sh = gpu_shares([(0, 4)] * 8, gpus=6)
    assert abs(sum(sh) - 24) < 1e-9 and abs(sh[0] - 3) < 1e-9, sh
    assert seeds_of({"seed": {"values": [3, 1]}}) == [1, 3] and seeds_of({"seed": {"value": 0}}) == [0]
    files = {canon(("p", {"a": {"value": 1}})): ("ctrl_sweeps/x.yaml", "original_controls")}
    assert file_sweep({"program": "p", "parameters": {"a": {"value": 1}}}, files) == ("original_controls", "ctrl_sweeps/x.yaml")
    assert file_sweep({"program": "p", "parameters": {"seed": {"value": 0}}}, files)[0] == "selection_seed0"
    assert canon({"a": 0}) == canon({"a": 0.0}) and canon({"a": True}) != canon({"a": 1.0})
    assert abs(ts("2026-01-01T00:00:10Z") - ts("2026-01-01T00:00:00Z") - 10) < 1e-9
    print("selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("extract", "report"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or not a.cmd:
        return selftest()
    return extract() if a.cmd == "extract" else report()


if __name__ == "__main__":
    sys.exit(main())

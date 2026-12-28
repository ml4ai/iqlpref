#!/usr/bin/env python
"""leak2x2_eta.py -- ETAs for the 2x2's lanes, C-lite and the positive control (gp_reward-priors HANDOFF §14.237;
built §14.238).  Read-only on W&B.  Run it at every sweep check (after the check's readouts, not beside them).

Every duration is MEASURED, none assumed:
  - a finished IQL cell's duration = its last run's heartbeat - its first run's creation (labelling, both
    waves and any idle between them included); the median per cell type (maze size x learned / ensemble /
    no model) prices every queued cell;
  - a running cell's remainder comes from its own runs' step progress (the wave it is in, the share of 1M
    steps done, at the rate those runs have shown);
  - step 1's sweeps (one wave of 5 seeds) the same way, by environment;
  - C-lite from its own W&B runs (project BNN-clite): steps logged against the steps its config needs;
  - the positive control's 270 reward models from the replication's own training runtimes (MR-, PT- and
    NMR-training, seeds 101-110), packed as train_rewards.sh packs them (MR 3 per GPU, PT and NMR 2) on one
    lane's 5 GPUs.
Then it replays the box's order: XA-XF run their queues; the waiter starts XG, XH, XI at the first three
lane-freeing events (FB, FC, C-lite); the positive control trains on the next lane to free after that and
runs its nine 8-cell queues (GA-GI) on lanes as they free after training.

Per 2x2 lane it prints (a) when its last usable-dataset cell should finish and (b) when the lane ends; the
early (three-dataset) reading's date = the latest (a); and whether the positive control ends before
2027-01-22 AOE.

    python results/leak2x2_eta.py [--now ISO]
    python results/leak2x2_eta.py --selftest
"""

import argparse
import datetime as dt
import glob
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

ENTITY = "champlin-university-of-arizona"
STEPS = 1_000_000
AGENTS = 5                                                  # one agent per GPU, 5 GPUs per lane
DEADLINE = dt.datetime(2027, 1, 23, 12, 0, tzinfo=dt.timezone.utc)   # 2027-01-22 AOE = 2027-01-23 12:00 UTC
USABLE = ("medium_play", "medium_diverse", "large_play")


def t(s):
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")) if s else None


def fmt(x):
    return "n/a" if x is None else x.strftime("%Y-%m-%d %H:%M UTC")


# --------------------------------------------------------------------------
# cell kinds and durations (pure)
# --------------------------------------------------------------------------
def kind_of_file(name):
    """(maze, reward kind) for an IQL cell file name (repl_sweeps or leak2x2_sweeps)."""
    maze = "large" if "_large_" in name else "medium"
    if name.endswith("_ens_mean"):
        return maze, "ens"
    if name.endswith(("_mr", "_pt", "_nmr")):
        return maze, "learned"
    return maze, "none"


def kind_of_cfg(cfg):
    maze = "large" if "large" in str(cfg.get("config_path", "")) else "medium"
    if cfg.get("mr_ensemble"):
        return maze, "ens"
    if cfg.get("reward_model_root"):
        return maze, "learned"
    return maze, "none"


def wave_remaining(runs, waves, now, agents=AGENTS):
    """Hours left in a running sweep from its runs' progress: runs = [(state, created, step)]."""
    fin = sum(1 for s, _, _ in runs if s == "finished")
    act = [(c, st) for s, c, st in runs if s == "running" and st]
    if not act:
        return None
    fr = [st / STEPS for _, st in act]
    el = [(now - c).total_seconds() / 3600 for c, _ in act]
    run_h = statistics.median([e / f for e, f in zip(el, fr) if f > 0.02]) if any(f > 0.02 for f in fr) else None
    if run_h is None:
        return None
    left_now = run_h * (1 - statistics.median(fr))
    done_waves = fin // agents
    later = max(0, waves - done_waves - 1)
    return left_now + later * run_h, run_h


def repair_lanes(root=ROOT):
    """{lane: [items]} for the 2x2's one-agent repair queues: any queues/leak2x2_X?.txt whose header says "repair lane"
    (XR, XS, ...; handoff §14.270, §14.272).  Their cells were lost on their original lanes (superseded, §14.73) and
    are re-run whole by ONE agent, seed after seed."""
    out = {}
    for q in sorted(glob.glob(os.path.join(root, "queues", "leak2x2_X?.txt"))):
        if not any(l.startswith("#") and "repair lane" in l for l in open(q)):
            continue
        L = os.path.basename(q)[:-4].split("_")[-1]
        out[L] = [x.strip().split(":", 1)[1].split("@")[0] for x in open(q) if x.strip() and not x.startswith("#")]
    return out


def unmeasured_hours(cell_h, fin, waves, agents=AGENTS):
    """Hours left in a running sweep with no step to measure yet (its runs still labelling).  cell_h is a cell's
    time on a five-agent lane.  A one-agent repair sweep runs its `waves` seeds in sequence, five times as long,
    less the seeds already finished (§14.274: XS's first seed, labelling, was given one five-agent cell's time)."""
    if agents == 1:
        return cell_h * 5 * (waves - fin) / waves
    return cell_h


def usable_item(it):
    return not it.split("antmaze_")[-1].startswith("large_diverse")


def sparsity_item(it):
    """A cell the sparsity-only reading needs (handoff §14.283): on a usable dataset and not on the noise ladder --
    the sparsity levels, the full-data cells and the references (task, zero, motion), which both ladders share."""
    import re
    return usable_item(it) and not re.search(r"_n0[0-9]+_", it)


def lane_plan(items, status, dur_of, now):
    """[(item, start, end)] for one lane's queue: status[item] = ("done", end) | ("running", hours_left) | None."""
    out, clock = [], now
    for it in items:
        st = status.get(it)
        if st and st[0] == "done":
            out.append((it, None, st[1]))
            continue
        start = clock
        hours = st[1] if st and st[0] == "running" else dur_of(it)
        clock = start + dt.timedelta(hours=hours)
        out.append((it, start, clock))
    return out


def simulate(x_lanes, f_lanes, clite_end, pc, now):
    """The box's order.  x_lanes: {lane: (items, status, started?)}; f_lanes: {lane: end}; pc: dict with
    train_hours and cell_hours (per GA-GI queue of 8).  Returns per-lane (usable_end, end, sparsity_end) and pc times."""
    ends, plans = {}, {}
    for L, (items, status, started, dur_of) in x_lanes.items():
        if started:
            plans[L] = lane_plan(items, status, dur_of, now)
    frees = sorted([e for e in f_lanes.values() if e] + ([clite_end] if clite_end else []))
    pending = [L for L, v in x_lanes.items() if not v[2]]
    for L, when in zip(pending, frees):
        items, status, _, dur_of = x_lanes[L]
        plans[L] = lane_plan(items, status, dur_of, when + dt.timedelta(minutes=1))
    res = {}
    for L, p in plans.items():
        usable = [e for it, _, e in p if usable_item(it)]
        sp = [e for it, _, e in p if sparsity_item(it)]
        res[L] = (max(usable) if usable else None, p[-1][2] if p else None, max(sp) if sp else None)
    pc_out = None
    if pc and len(plans) == len(x_lanes):
        last_x_start = max((p[0][1] or now) for p in plans.values() if p)
        lane_ends = sorted(e for _, e, _ in res.values())
        free_after = [e for e in lane_ends if e >= last_x_start] or lane_ends
        train_start = free_after[0]
        train_end = train_start + dt.timedelta(hours=pc["train_hours"])
        slots = sorted(max(e, train_end) for e in lane_ends)
        q_ends = [slots[i % len(slots)] + dt.timedelta(hours=pc["cell_hours"] * 8 * (1 + i // len(slots)))
                  for i in range(9)]
        pc_out = {"train_start": train_start, "train_end": train_end, "end": max(q_ends)}
    return res, pc_out


# --------------------------------------------------------------------------
# W&B
# --------------------------------------------------------------------------
def canon_files(d):
    import yaml
    import wandb_backup as B
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, d, "*.yaml"))):
        y = yaml.safe_load(open(f))
        out[B._canon((y.get("program"), y["parameters"]))] = os.path.basename(f)[:-5]
    return out


def sweep_states(api, dirs):
    """{dir: {file: (state, info)}} -- done with its end, or running with its runs' progress.  Runs are
    fetched only for sweeps of these dirs (a few dozen)."""
    import wandb_backup as B
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import phase2_sweeps as P
    sys.argv = _argv
    files = {d: canon_files(d) for d in dirs}
    out = {d: {} for d in dirs}
    for sw in P.iql_sweeps(api):
        c = dict(sw.config)
        k = B._canon((c.get("program"), c.get("parameters")))
        hit = next(((d, f[k]) for d, f in files.items() if k in f), None)
        if not hit:
            continue
        seeds = P.flat(c.get("parameters") or {}).get("seed")
        n_want = len(seeds) if isinstance(seeds, list) else 1
        recs = [(r.state, t(r.created_at), (r.summary or {}).get("_step") or 0, t(getattr(r, "heartbeat_at", None)))
                for r in sw.runs]
        fin = [x for x in recs if x[0] == "finished"]
        if len(fin) >= n_want:
            out[hit[0]][hit[1]] = ("done", max(x[3] for x in fin if x[3]))
        else:
            out[hit[0]][hit[1]] = ("running", [(s, cr, st) for s, cr, st, _ in recs])
    return out


def sweep_seed_cfgs(api):
    """{sweep id: flat parameters} for the sweeps whose seeds are all 101-110 (the replication and the 2x2), from
    iql_sweeps -- in a check, the shared listing (§14.264), so no extra W&B read."""
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import phase2_sweeps as P
    sys.argv = _argv
    out = {}
    for sw in P.iql_sweeps(api):
        flat = P.flat(sw.config.get("parameters") or {})
        seeds = flat.get("seed")
        seeds = seeds if isinstance(seeds, list) else [seeds]
        if seeds and all(isinstance(x, int) and 101 <= x <= 110 for x in seeds):
            out[sw.id] = flat
    return out


def group_durations(recs, cfgs):
    """{(maze, kind): [hours]} from [(sweep, state, created, heartbeat)]: every sweep of `cfgs` with exactly 10 runs,
    all finished, from its first run's start to its last run's end.  Pure."""
    by = {}
    for sw, state, cr, hb in recs:
        if sw in cfgs:
            by.setdefault(sw, []).append((state, cr, hb))
    out = {}
    for sw, rs in by.items():
        if len(rs) == 10 and all(x[0] == "finished" for x in rs):
            hours = (max(x[2] for x in rs) - min(x[1] for x in rs)).total_seconds() / 3600
            out.setdefault(kind_of_cfg(cfgs[sw]), []).append(hours)
    return out


def cell_durations(api, since="2026-12-01T00:00:00"):
    """{(maze, kind): [hours]} for every finished 10-seed IQL cell with seeds 101-110 since `since`
    (the replication and the 2x2).  A LIGHT run listing (id, sweep, state, times; no config or summary): the seeds
    and the kind come from each sweep's own parameters (§14.266)."""
    cfgs = sweep_seed_cfgs(api)
    recs = []
    for r in api.runs(f"{ENTITY}/IQL-pref", filters={"createdAt": {"$gt": since}}, per_page=1000, lazy=True):
        a = r._attrs
        recs.append((a.get("sweepName"), a.get("state"), t(a.get("createdAt")), t(a.get("heartbeatAt"))))
    return group_durations(recs, cfgs)


def clite_eta(api, now):
    """(end, note) for C-lite from its W&B runs (project BNN-clite)."""
    try:
        runs = list(api.runs(f"{ENTITY}/BNN-clite"))
    except Exception as e:                                   # noqa: BLE001
        return None, f"BNN-clite not readable ({type(e).__name__})"
    live = [r for r in runs if r.state == "running"]
    if not live:
        return None, f"no C-lite run running ({len(runs)} run(s) in BNN-clite: {sorted({r.state for r in runs})})"
    ends, notes = [], []
    for r in live:
        cfg = r.config or {}
        total = int(cfg.get("num_burn_in_steps", 0)) + int(cfg.get("num_samples", 0)) * int(cfg.get("keep_every", 0))
        step = (r.summary or {}).get("_step") or (r.summary or {}).get("step") or 0
        el = (now - t(r.created_at)).total_seconds() / 3600
        if total and step:
            hours = el * (total - step) / step
            ends.append(now + dt.timedelta(hours=hours))
            notes.append(f"{r.name}: step {step} of {total} after {el:.1f} h")
        else:
            notes.append(f"{r.name}: no step logged yet ({el:.1f} h in)")
    return (max(ends) if ends else None), "; ".join(notes)


def training_hours(api):
    """{family: median hours per model} from the replication's training runs (seeds 101-110)."""
    out = {}
    for fam, proj in (("mr", "MR-training"), ("pt", "PT-training"), ("nmr", "NMR-training")):
        hrs = []
        for r in api.runs(f"{ENTITY}/{proj}", per_page=500,          # the seeds filtered on the server (§14.266)
                          filters={"state": "finished", "config.seed": {"$gte": 101, "$lte": 110}}):
            s = (r.config or {}).get("seed")
            rt = (r.summary or {}).get("_runtime")
            if isinstance(s, int) and 101 <= s <= 110 and rt:
                hrs.append(rt / 3600)
        out[fam] = statistics.median(hrs) if hrs else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--now", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import wandb
    import leak2x2 as LK
    now = t(a.now) if a.now else dt.datetime.now(dt.timezone.utc)
    api = wandb.Api(timeout=120)
    st = sweep_states(api, ("leak2x2_sweeps", "addsel_sweeps"))
    durs = cell_durations(api)
    med = {k: statistics.median(v) for k, v in durs.items()}
    print(f"now {fmt(now)}\nMEASURED cell durations (finished 10-seed cells; hours, median, n):")
    for k in sorted(med):
        print(f"  {k[0]:6s} {k[1]:7s} {med[k]:6.1f} h  (n {len(durs[k])})")

    def dur_of(name):
        k = kind_of_file(name)
        return med.get(k) or med.get((k[0], "learned")) or statistics.median(list(med.values()))

    def status_of(d, waves, agents=AGENTS):
        out = {}
        for f, (s, info) in st[d].items():
            if s == "done":
                out[f] = ("done", info)
            else:
                w = wave_remaining(info, waves, now, agents)
                out[f] = ("running", w[0] if w else None)
        for f, v in list(out.items()):
            if v[0] == "running" and v[1] is None:
                fin = sum(1 for r in st[d][f][1] if r[0] == "finished")
                out[f] = ("running", unmeasured_hours(dur_of(f), fin, waves, agents))
        return out
    xs = status_of("leak2x2_sweeps", 2)
    fs = status_of("addsel_sweeps", 1)
    rl = repair_lanes()
    moved = {i for its in rl.values() for i in its}            # re-run on a repair lane, not on their own lane
    rs = status_of("leak2x2_sweeps", 10, agents=1)
    x_lanes = {}
    for L in LK.LANES:
        items = [x.strip().split(":", 1)[1] for x in open(os.path.join(ROOT, "queues", f"leak2x2_{L}.txt")) if x.strip() and not x.startswith("#")]
        items = [i for i in items if i not in moved]
        started = any(i in xs for i in items) or os.path.exists(os.path.join(ROOT, f"stage4_queue_{L}.log"))
        x_lanes[L] = (items, xs, started, dur_of)
    f_ends = {}
    for q in sorted(glob.glob(os.path.join(ROOT, "queues", "addsel_F?.txt"))):
        L = os.path.basename(q)[:-4].split("_")[-1]
        items = [x.strip().split(":", 1)[1].split("@")[0] for x in open(q) if x.strip() and not x.startswith("#")]
        if all(fs.get(i, (None,))[0] == "done" for i in items):
            continue                                         # finished: its place is already taken
        ests = [v[1] for v in fs.values() if v[0] == "running" and v[1]]
        sweep_h = (statistics.median(ests) if ests else 6.0)
        f_ends[L] = lane_plan(items, fs, lambda _: sweep_h, now)[-1][2]
    c_end, c_note = clite_eta(api, now)
    print(f"\nSTEP 1 lanes still running: " + (", ".join(f"{L} ends {fmt(e)}" for L, e in f_ends.items()) or "none"))
    print(f"C-LITE: expected end {fmt(c_end)}  ({c_note})")
    th = training_hours(api)
    print(f"REWARD-MODEL TRAINING (replication, median h per model): {th}")
    train = None
    if all(th.values()):
        import math
        train = (math.ceil(90 / 15) * th["mr"] + math.ceil(90 / 10) * th["pt"] + math.ceil(90 / 10) * th["nmr"])
    cell_h = dur_of("idx7_cand_full_antmaze_medium_play_mr")
    pc = {"train_hours": train, "cell_hours": cell_h} if train else None
    res, pc_out = simulate(x_lanes, f_ends, c_end, pc, now)
    print("\nTHE 2x2, per lane: (a) last usable-dataset cell ends, (b) lane ends")
    for L in LK.LANES:
        u, e, _ = res.get(L, (None, None, None))
        print(f"  {L}: (a) {fmt(u)}   (b) {fmt(e)}" + ("" if x_lanes[L][2] else "   [not started: waits for a freed lane]"))
    r_ends = {}
    for L, items in rl.items():
        p = lane_plan(items, {i: rs[i] for i in items if i in rs}, lambda it: dur_of(it) * 5, now)
        r_ends[L] = p[-1][2] if p else None
        u = [e for it, _, e in p if usable_item(it)]
        sp = [e for it, _, e in p if sparsity_item(it)]
        res_r = (max(u) if u else None, r_ends[L], max(sp) if sp else None)
        print(f"  {L} (repair, one agent): {', '.join(items)}   ends {fmt(res_r[1])}")
        res[L] = res_r
    early = max(u for u, _, _ in res.values() if u) if res else None
    sp_end = max(x for _, _, x in res.values() if x) if res else None
    print(f"\nTHE SPARSITY-ONLY READING (§14.283; every usable-dataset sparsity and reference cell, the repairs "
          f"included): " + ("possible NOW (all done)" if sp_end and sp_end <= now else f"possible from {fmt(sp_end)}"))
    print(f"THE EARLY (THREE-DATASET) READING, NOISE: possible from {fmt(early)}")
    if pc_out:
        ok = pc_out["end"] <= DEADLINE
        print(f"POSITIVE CONTROL (current order): training {fmt(pc_out['train_start'])} -> {fmt(pc_out['train_end'])} "
              f"({train:.0f} h on one lane), IQL ends {fmt(pc_out['end'])}: "
              f"{'BEFORE' if ok else 'NOT before'} the paper deadline (2027-01-22 AOE)")
    else:
        print("POSITIVE CONTROL: not projected (a training time or a lane is unknown)")
    return 0


def selftest():
    now = dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc)
    # ---- repair lanes (§14.270): read from queues/leak2x2_XR*.txt; one agent means ten waves ----
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "queues"))
        open(os.path.join(d, "queues", "leak2x2_XR.txt"), "w").write("# a repair lane\nleak2x2:cell_a\n\nleak2x2:cell_b@x\n")
        open(os.path.join(d, "queues", "leak2x2_XS.txt"), "w").write("# the second repair lane\nleak2x2:cell_d\n")
        open(os.path.join(d, "queues", "leak2x2_XA.txt"), "w").write("# lane XA\nleak2x2:cell_c\n")
        assert repair_lanes(d) == {"XR": ["cell_a", "cell_b"], "XS": ["cell_d"]}, repair_lanes(d)
    one = [("finished", now - dt.timedelta(hours=20), STEPS)] * 3 + [("running", now - dt.timedelta(hours=3), STEPS // 2)]
    left1, run1 = wave_remaining(one, 10, now, agents=1)
    assert abs(run1 - 6.0) < 1e-9 and abs(left1 - (3 + 6 * 6)) < 1e-9, (left1, run1)   # 3 done, 1 half-way, 6 waves after
    assert unmeasured_hours(12.6, 0, 10, agents=1) == 63.0 and abs(unmeasured_hours(12.6, 2, 10, agents=1) - 50.4) < 1e-9
    assert unmeasured_hours(12.6, 0, 2) == 12.6
    # ---- the sparsity-only reading's cells (§14.283) ----
    assert sparsity_item("idx7_std_r16_antmaze_medium_play_pt") and sparsity_item("idx0_std_zero_antmaze_medium_diverse")
    assert sparsity_item("idx7_std_full_antmaze_large_play_task") and sparsity_item("idx7_cand_r128_antmaze_large_play_mr")
    assert not sparsity_item("idx7_cand_n01_antmaze_medium_play_mr") and not sparsity_item("idx7_std_n045_antmaze_large_play_pt")
    assert not sparsity_item("idx7_std_r16_antmaze_large_diverse_pt")
    # ---- the light cell durations (§14.266) ----
    h = lambda x: now + dt.timedelta(hours=x)
    cfgs = {"A": {"config_path": "c/large_play_v2.yaml", "reward_model_root": "m"}, "B": {"config_path": "c/medium.yaml"}}
    recs = [("A", "finished", h(0), h(12 + i * 0.1)) for i in range(10)] + \
           [("B", "finished", h(1), h(2))] * 9 + [("B", "running", h(1), h(2))] + [("Z", "finished", h(0), h(1))] * 10
    assert group_durations(recs, cfgs) == {("large", "learned"): [12.9]}, group_durations(recs, cfgs)
    assert kind_of_file("idx7_std_r16_antmaze_large_play_ens_mean") == ("large", "ens")
    assert kind_of_file("idx0_cand_motion_antmaze_medium_play") == ("medium", "none")
    assert kind_of_file("idx7_cand_n03_antmaze_medium_diverse_pt") == ("medium", "learned")
    # a running cell in wave 1, halfway: 1 h elapsed for 0.5 of a run -> run 2 h; 1 h left + 1 wave of 2 h
    runs = [("running", now - dt.timedelta(hours=1), 500_000)] * 5 + [("pending", None, 0)] * 5
    left, run_h = wave_remaining(runs, 2, now)
    assert abs(run_h - 2.0) < 1e-9 and abs(left - 3.0) < 1e-9
    runs = [("finished", now - dt.timedelta(hours=3), STEPS)] * 5 + [("running", now - dt.timedelta(hours=1), 500_000)] * 5
    assert abs(wave_remaining(runs, 2, now)[0] - 1.0) < 1e-9
    # a lane: one done, one running (2 h left), two queued at 10 h
    items = ["a_antmaze_medium_play_mr", "b_antmaze_large_play_pt", "c_antmaze_medium_diverse_nmr",
             "d_antmaze_large_diverse_mr"]
    status = {"a_antmaze_medium_play_mr": ("done", now), "b_antmaze_large_play_pt": ("running", 2.0)}
    p = lane_plan(items, status, lambda _: 10.0, now)
    assert p[-1][2] == now + dt.timedelta(hours=22) and p[2][2] == now + dt.timedelta(hours=12)
    # simulate: two started lanes, one pending that starts when the first step-1 lane frees
    x = {"XA": (items, status, True, lambda _: 10.0), "XB": (items, {}, True, lambda _: 10.0),
         "XG": (items, {}, False, lambda _: 10.0)}
    res, pc = simulate(x, {"FB": now + dt.timedelta(hours=5)}, None, {"train_hours": 4.0, "cell_hours": 1.0}, now)
    assert res["XA"] == (now + dt.timedelta(hours=12), now + dt.timedelta(hours=22), now + dt.timedelta(hours=12))
    assert res["XG"][1] == now + dt.timedelta(hours=5, minutes=1) + dt.timedelta(hours=40)
    assert res["XG"][0] == now + dt.timedelta(hours=5, minutes=1) + dt.timedelta(hours=30)
    assert pc["train_start"] == now + dt.timedelta(hours=22) and pc["train_end"] == now + dt.timedelta(hours=26)
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

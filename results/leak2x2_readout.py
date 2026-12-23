#!/usr/bin/env python
"""leak2x2_readout.py -- the terminals x normalization 2x2's reading (gp_reward-priors HANDOFF §14.228 item 2,
§14.230; built §14.238 for §14.237).  DESCRIPTIVE: nothing here is a test, and no registered reading changes.

The 2x2, on the replication's seeds (101-110, units 1-10) and reward models, for each family and ladder:
                      rule N (index 0, leak-free)        PT's index 7 (the leak)
    with terminals    with0   the replication's std      with7   leak2x2_sweeps/idx7_std_*
    without           without0 the replication's cand    without7 leak2x2_sweeps/idx7_cand_*
Each arm's degradation slope per unit is §14.5's (rq1_readout.dslope over the ladder, the full-data point
included; positive = falls as the data degrades).  Reported per family and ladder, pooled over the
replication's USABLE datasets (exact stratified 95% intervals, as §14.5's) and per dataset (exact 10-seed
intervals); large_diverse, excluded by the replication's usability check, is shown and marked excluded.

THE GO / NO-GO FACT (§14.228): does index 7 WITH terminals flatten PT's and NMR's slopes?  Read from
    with7        the index-7, with-terminals slope (does its interval reach 0?)
    with7-with0  index 7 minus rule N, with terminals, per unit (is it below 0?)
for every family, PT and NMR first.  THE EARLY READING (§14.237): it is made as soon as every cell of the
usable datasets is complete -- before large_diverse's tails -- and labelled "three-dataset reading";
large_diverse's rows are added, descriptively, once its cells finish.

THE REFERENCES (full data, each 2x2 cell): the task reward, zero (index-free: a constant has no return range,
so the same cells serve both index columns) and the motion heuristic, means over seeds.

    extract   (W&B, read-only): the replication's cells and the 2x2's, frozen to results/paper/snapshot_2x2.json
    status    (snapshot): which usable-dataset cells are still outstanding
    render    (snapshot): the reading, tab_2x2_sparsity.tex / tab_2x2_noise.tex / tab_2x2_refs.tex to the ICML
              figures/generated/ (uncommitted) and results/paper/out/icml/
    python results/leak2x2_readout.py {extract,status,render}
    python results/leak2x2_readout.py --selftest
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import eval_readout as R                                   # noqa: E402
import hold                                                # noqa: E402
import rq1_readout as Q                                    # noqa: E402

SNAPSHOT = os.path.join(HERE, "paper", "snapshot_2x2.json")
OUT = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY = os.path.join(HERE, "paper", "out", "icml")
FAMS = ("PT", "NMR", "MR", "ENS_MEAN")                     # PT and NMR first: the go / no-go fact is theirs
FAM_KEY = {"MR": "mr", "PT": "pt", "NMR": "nmr", "ENS_MEAN": "ens_mean"}
FAM_TEX = {"MR": "MR", "PT": "PT", "NMR": "NMR", "ENS_MEAN": "Ensemble mean"}
LADDERS = ("sparsity", "noise")
ARMS = ("with0", "with7", "without0", "without7")
DIFFS = (("d_with", "with7", "with0"), ("d_without", "without7", "without0"))


def _vd(v):
    return v.replace("_", "-")


def _vu(v):
    return v.replace("-", "_")


# --------------------------------------------------------------------------
# extract (W&B)
# --------------------------------------------------------------------------
def spec():
    """{leak2x2 file name: entry} -- entry as repl_readout.build_cell wants it: fixed, fam, index."""
    import yaml
    import leak2x2 as L
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import phase2_sweeps as P
    sys.argv = _argv
    out = {}
    for name, kind, p in L.plan():
        doc = yaml.safe_load(open(os.path.join(ROOT, L.DIR, name + ".yaml")))
        fixed = {k: x for k, x in P.flat(doc["parameters"]).items() if k not in P.LINEAGE_KEYS}
        fam = p.get("fam") or {"task7": "task", "task1": "task", "zero": "zero", "motion": "motion"}[kind]
        out[f"{L.DIR}/{name}"] = {"fixed": fixed, "fam": fam, "index": p["idx"], "kind": kind, **p}
    return out


def collect_2x2(api, P):
    import iql_score
    import repl_readout as RP
    sp = spec()
    fixed_of = {n: e["fixed"] for n, e in sp.items()}
    cells, notes = {}, []
    for sw in P.iql_sweeps(api):
        params = sw.config.get("parameters")
        hits = P.match_entry(params, fixed_of)
        if len(hits) != 1:
            continue
        name, flat = hits[0], P.flat(params)
        e = sp[name]
        if flat.get("seed") != list(range(101, 111)) or flat.get("normalize_reward") != e["index"]:
            notes.append(f"{sw.id}: {name} seeds / index {flat.get('normalize_reward')} not the file's -- ignored")
            continue
        runs = []
        for r in sw.runs:
            cfg = r.config or {}
            curve = None
            if r.state == "finished":
                try:
                    _, cv = iql_score.run_curve(r)
                    curve = (iql_score.score_curve(cv, n=iql_score.LAST_N),
                             iql_score.score_curve(cv, n=iql_score.ROBUST_N),
                             iql_score.score_curve(cv, statistic="max"))
                except (iql_score.IncompleteRun, ValueError) as ex:
                    curve = ex
            runs.append((cfg.get("seed"), r.state, cfg, curve))
        cell = RP.build_cell(sw.id, name, e, e["index"], runs)
        if name in cells:
            notes.append(f"{name}: two sweeps ({cells[name]['sweep']}, {sw.id}) -- cell NOT read")
            cells[name]["audit"].append(f"second sweep {sw.id}")
            continue
        cells[name] = cell
    return cells, notes


def _git(path):
    sha = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    return {"commit": sha, "dirty": dirty}


def _freeze(cells):
    return {n: {"sweep": c["sweep"], "index": c["index"], "scores": {str(k): v for k, v in c["scores"].items()},
                "audit": list(c["audit"]), "incomplete": list(c["incomplete"])} for n, c in cells.items()}


def cmd_extract(a):
    import wandb
    import repl_readout as RP
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import phase2_sweeps as P
    import replication as Y
    sys.argv = _argv
    api = wandb.Api(timeout=120)
    repl, n1 = RP.collect(api, P, Y)
    exp = RP.expected_cells(P, Y)
    found, miss = RP.missing_cells(repl, exp)
    if miss:                                  # §14.264: never write a snapshot short of a replication cell
        print(f"REFUSED: {found} of {len(exp)} replication cells found; missing: {', '.join(miss)}. "
              f"The snapshot is NOT written; rerun extract.", file=sys.stderr)
        return 1
    two, n2 = collect_2x2(api, P)
    snap = {"meta": {"what": "§14.228 item 2's 2x2: the replication's cells and leak2x2_sweeps' (L10 per unit)",
                     "extracted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                     "wandb": f"{P.ENTITY}/{P.IQL_PROJECT}", "iqlpref": _git(ROOT),
                     "notes": [x for x in n1 + n2 if hold.INCLUDE or not any(t in x for t in ("BNN", "ENS_CVAR"))]},
            "repl": _freeze(repl), "leak2x2": _freeze(two)}
    os.makedirs(os.path.dirname(a.snapshot), exist_ok=True)
    tmp = a.snapshot + ".tmp"
    json.dump(snap, open(tmp, "w"), indent=0)
    os.replace(tmp, a.snapshot)
    print(f"wrote {os.path.relpath(a.snapshot, ROOT)}: {len(repl)} replication cells, {len(two)} 2x2 cells")
    return 0


# --------------------------------------------------------------------------
# the reading (pure)
# --------------------------------------------------------------------------
def thaw(d):
    return {n: dict(c, scores={int(k): v for k, v in c["scores"].items()}) for n, c in d.items()}


def arrange_2x2(two, prefix="leak2x2_sweeps"):
    """std7 / cand7 {(variant, METHOD, level)}; refs {(variant, prot, idx, reward)}."""
    std7, cand7, refs = {}, {}, {}
    for v in ("medium_play", "medium_diverse", "large_play", "large_diverse"):
        vd = _vd(v)
        for m, f in FAM_KEY.items():
            for lv in ("full",) + tuple(Q.X.LEVELS) + tuple(Q.X.NOISE_LEVELS):
                key = (vd, m, Q.FULL if lv == "full" else lv)
                std7[key] = two.get(f"{prefix}/idx7_std_{lv}_antmaze_{v}_{f}")
                cand7[key] = two.get(f"{prefix}/idx7_cand_{lv}_antmaze_{v}_{f}")
        for prot in ("std", "cand"):
            refs[(vd, prot, 7, "task")] = two.get(f"{prefix}/idx7_{prot}_full_antmaze_{v}_task")
            for idx in (0, 7):
                refs[(vd, prot, idx, "motion")] = two.get(f"{prefix}/idx{idx}_{prot}_motion_antmaze_{v}")
        refs[(vd, "std", 0, "task")] = two.get(f"{prefix}/idx1_std_full_antmaze_{v}_task")
        refs[(vd, "std", 0, "zero")] = two.get(f"{prefix}/idx0_std_zero_antmaze_{v}")
    return std7, cand7, refs


def usable_datasets(full, ctrl):
    """The replication's own usability check (task reward at its index - zero, candidate, full data)."""
    task = {v: full.get((v, "task_reward")) for v in Q.VARIANTS}
    zero = {v: ctrl.get((v, "trivial_zero_noterm")) for v in Q.VARIANTS}
    use, why = Q.usability(task, zero)
    if use is None:
        raise SystemExit("usability check not read: " + "; ".join(why))
    return [v for v in Q.VARIANTS if use[v]["usable"]]


def outstanding(arms, usable, ladder):
    """[(arm, variant, family, level, reason)] for every usable-dataset cell that is not ready."""
    lvls = tuple(Q.AXES[ladder]["levels"]) + (Q.FULL,)
    out = []
    for arm, cells in arms.items():
        for v in usable:
            for fam in FAMS:
                for lv in lvls:
                    r = R.cell_ready(cells.get((v, fam, lv)))
                    if r:
                        out.append((arm, v, fam, lv, r))
    return out


def units(arms, fam, v, ladder):
    """{arm or diff: [10 slopes]} for one family and dataset, or None if any cell is not ready."""
    ax = Q.AXES[ladder]
    lvls = tuple(ax["levels"]) + (Q.FULL,)
    for cells in arms.values():
        if any(R.cell_ready(cells.get((v, fam, lv))) for lv in lvls):
            return None
    xs = [ax["x"](v, lv) for lv in lvls]
    u = {a: [Q.dslope(xs, [arms[a][(v, fam, lv)]["scores"][s] for lv in lvls], ax["sign"]) for s in Q.SEEDS]
         for a in ARMS}
    for d, hi, lo in DIFFS:
        u[d] = [x - y for x, y in zip(u[hi], u[lo])]
    return u


def reading(arms, usable, ladder):
    """{fam: {"pooled": {k: e} or None, v: {k: e} or None}} with e = dict(mean, lower, upper)."""
    out = {}
    for fam in FAMS:
        per = {v: units(arms, fam, v, ladder) for v in Q.VARIANTS}
        res = {}
        for v, u in per.items():
            res[v] = None if u is None else {
                k: {"mean": float(np.mean(x)), **{kk: R.exact_bootstrap(x)[kk] for kk in ("lower", "upper")}}
                for k, x in u.items()}
        if all(per[v] is not None for v in usable):
            res["pooled"] = {}
            for k in ARMS + tuple(d for d, _, _ in DIFFS):
                e = Q.pooled_test({v: per[v][k] for v in usable})["e"]
                res["pooled"][k] = {"mean": e["mean"], "lower": e["lower"], "upper": e["upper"]}
        else:
            res["pooled"] = None
        out[fam] = res
    return out


def ref_means(refs, repl_full, repl_ctrl):
    """{(variant, prot, idx, reward): (mean, sd) x100 or None} -- the references of every 2x2 cell.
    Rule N without terminals reuses the replication's own task and zero cells; zero is index-free."""
    def ms(c):
        if R.cell_ready(c):
            return None
        x = 100 * np.array([c["scores"][s] for s in Q.SEEDS])
        return float(x.mean()), float(x.std(ddof=1))
    out = {}
    for v in Q.VARIANTS:
        for prot in ("std", "cand"):
            for idx in (0, 7):
                if prot == "cand" and idx == 0:
                    task, zero = repl_full.get((v, "task_reward")), repl_ctrl.get((v, "trivial_zero_noterm"))
                else:
                    task = refs.get((v, prot, idx, "task"))
                    zero = refs.get((v, "std", 0, "zero")) if prot == "std" else repl_ctrl.get((v, "trivial_zero_noterm"))
                out[(v, prot, idx, "task")] = ms(task)
                out[(v, prot, idx, "zero")] = ms(zero)
                out[(v, prot, idx, "motion")] = ms(refs.get((v, prot, idx, "motion")))
    return out


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------
def f3(x):
    return f"{x:+.3f}".replace("-", "$-$")


def iv(e):
    return "n/a" if e is None else f"{f3(e['mean'])} [{f3(e['lower'])}, {f3(e['upper'])}]"


def _txt(s):
    return s.replace("$-$", "-")


def ladder_table(rd, usable, log):
    rows = []
    for fam in FAMS:
        for v in ("pooled",) + tuple(Q.VARIANTS):
            e = rd[fam].get(v)
            lab = "pooled (usable)" if v == "pooled" else v + ("" if v in usable else " (excluded)")
            cells = " & ".join(iv(None if e is None else e[k]) for k in ("with0", "with7", "d_with", "without0", "without7", "d_without"))
            rows.append(f"  {FAM_TEX[fam] if v == 'pooled' else ''} & {lab} & {cells} \\\\")
            if e is not None:
                log(f"  {fam:9s} {lab:28s} with0 {_txt(iv(e['with0']))}  with7 {_txt(iv(e['with7']))}  "
                    f"with7-0 {_txt(iv(e['d_with']))}  without0 {_txt(iv(e['without0']))}  without7 "
                    f"{_txt(iv(e['without7']))}  without7-0 {_txt(iv(e['d_without']))}")
            else:
                log(f"  {fam:9s} {lab:28s} not complete")
        rows.append("  \\midrule")
    rows = rows[:-1]
    return ("\\begin{tabular}{@{}l l l l l l l l@{}}\n  \\toprule\n"
            "  & & \\multicolumn{3}{c}{With terminals} & \\multicolumn{3}{c}{Without terminals} \\\\\n"
            "  \\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
            "  Family & Datasets & Rule N & Index 7 & Index 7 $-$ rule N & Rule N & Index 7 & Index 7 $-$ rule N \\\\\n"
            "  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n\\end{tabular}\n")


def refs_table(rm, usable, log):
    def pm(x):
        return "n/a" if x is None else f"${x[0]:.1f} \\pm {x[1]:.1f}$"
    rows = []
    for v in Q.VARIANTS:
        for rew, lab in (("task", "Task"), ("zero", "Zero"), ("motion", "Motion")):
            cells = [rm[(v, p, i, rew)] for p in ("std", "cand") for i in (0, 7)]
            rows.append(f"  {v + ('' if v in usable else ' (excluded)') if rew == 'task' else ''} & {lab} & "
                        + " & ".join(pm(c) for c in cells) + " \\\\")
            log(f"  {v:15s} {lab:6s} " + "  ".join("n/a" if c is None else f"{c[0]:.1f}±{c[1]:.1f}" for c in cells))
        rows.append("  \\midrule")
    rows = rows[:-1]
    return ("\\begin{tabular}{@{}l l r r r r@{}}\n  \\toprule\n"
            "  & & \\multicolumn{2}{c}{With terminals} & \\multicolumn{2}{c}{Without terminals} \\\\\n"
            "  \\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
            "  Dataset & Reference & Rule N & Index 7 & Rule N & Index 7 \\\\\n  \\midrule\n"
            + "\n".join(rows) + "\n  \\bottomrule\n\\end{tabular}\n")


def go_no_go(rds, usable):
    """The §14.228 fact, in words, per ladder, for PT and NMR (the other families beside)."""
    lines = []
    for ladder, rd in rds.items():
        for fam in FAMS:
            p = rd[fam]["pooled"]
            if p is None:
                lines.append(f"{ladder}: {fam} not complete")
                continue
            w7, d = p["with7"], p["d_with"]
            flat = w7["lower"] <= 0 <= w7["upper"]
            lower = d["upper"] < 0
            lines.append(f"{ladder}: {fam} with terminals, index 7 slope {_txt(iv(w7))} "
                         f"({'interval reaches 0: FLATTENED' if flat else 'interval excludes 0: NOT flattened'}); "
                         f"index 7 - rule N {_txt(iv(d))} ({'below 0' if lower else 'not below 0'})")
    return lines


def load(path):
    snap = json.load(open(path))
    import repl_readout as RP
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import replication as Y
    sys.argv = _argv
    repl, two = thaw(snap["repl"]), thaw(snap["leak2x2"])
    std0, cand0, full, ctrl = RP.arrange(repl, Y)
    std7, cand7, refs = arrange_2x2(two)
    return snap, {"with0": std0, "with7": std7, "without0": cand0, "without7": cand7}, refs, full, ctrl


def cmd_status(a):
    snap, arms, refs, full, ctrl = load(a.snapshot)
    usable = usable_datasets(full, ctrl)
    print(f"snapshot extracted {snap['meta']['extracted_utc']}; usable datasets {', '.join(usable)}")
    for ladder in LADDERS:
        o = outstanding(arms, usable, ladder)
        ok = not o
        print(f"  {ladder}: {'READY for the three-dataset reading' if ok else f'{len(o)} usable-dataset cell(s) outstanding'}")
        for arm, v, fam, lv, r in o[:8]:
            print(f"    {arm:9s} {v:15s} {fam:9s} {lv:5s} {r}")
        if len(o) > 8:
            print(f"    ... and {len(o) - 8} more")
    return 0


def cmd_render(a):
    snap, arms, refs, full, ctrl = load(a.snapshot)
    usable = usable_datasets(full, ctrl)
    m = snap["meta"]
    head = (f"% Generated by iqlpref results/leak2x2_readout.py from snapshot_2x2.json (extracted {m['extracted_utc']}, "
            f"iqlpref {m['iqlpref']['commit'][:7]}). Do not edit by hand.\n")
    rds, out = {}, {}
    for ladder in LADDERS:
        o = outstanding(arms, usable, ladder)
        label = ("THREE-DATASET READING (large_diverse not yet complete)" if any(
            R.cell_ready(arms[x].get(("large-diverse", f, lv))) for x in ARMS for f in FAMS
            for lv in tuple(Q.AXES[ladder]["levels"]) + (Q.FULL,)) else "READING (all four datasets complete)")
        print(f"\n{ladder.upper()}: " + (label if not o else f"NOT YET: {len(o)} usable-dataset cell(s) outstanding"))
        rds[ladder] = reading(arms, usable, ladder)
        out[f"tab_2x2_{ladder}.tex"] = ladder_table(rds[ladder], usable, print)
    print("\nREFERENCES (full data, x100, mean ± sd over seeds)")
    out["tab_2x2_refs.tex"] = refs_table(ref_means(refs, full, ctrl), usable, print)
    print("\nTHE GO / NO-GO FACT (§14.228): does index 7 with terminals flatten the slope?")
    for line in go_no_go(rds, usable):
        print("  " + line)
    os.makedirs(a.out, exist_ok=True)
    for name, body in out.items():
        open(os.path.join(a.out, name), "w").write(head + body)
        if not a.no_copy:
            os.makedirs(COPY, exist_ok=True)
            shutil.copy2(os.path.join(a.out, name), os.path.join(COPY, name))
    print(f"\nwrote {', '.join(out)} to {a.out}")
    return 0


# --------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(5)
    S = Q.SEEDS

    def cell(base):
        return {"sweep": "s", "index": 0, "audit": [], "incomplete": [],
                "scores": {s: float(np.clip(base + rng.normal(0, 0.01), 0, 1)) for s in S}}
    ladder = "sparsity"
    lvls = tuple(Q.AXES[ladder]["levels"]) + (Q.FULL,)
    # with0 falls with fewer pairs (slope > 0); with7 is flat; without arms fall
    arms = {a: {} for a in ARMS}
    for v in Q.VARIANTS:
        for fam in FAMS:
            for lv in lvls:
                x = Q.AXES[ladder]["x"](v, lv)
                arms["with0"][(v, fam, lv)] = cell(0.2 + 0.03 * x)
                arms["with7"][(v, fam, lv)] = cell(0.4)
                arms["without0"][(v, fam, lv)] = cell(0.1 + 0.02 * x)
                arms["without7"][(v, fam, lv)] = cell(0.1 + 0.02 * x)
    usable = list(Q.VARIANTS[:3])
    assert not outstanding(arms, usable, ladder)
    rd = reading(arms, usable, ladder)
    p = rd["PT"]["pooled"]
    assert p["with0"]["lower"] > 0 and p["with7"]["lower"] <= 0 <= p["with7"]["upper"], p
    assert p["d_with"]["upper"] < 0
    for k in ARMS:                                       # pooled = mean over usable datasets' unit means
        assert abs(p[k]["mean"] - np.mean([rd["PT"][v][k]["mean"] for v in usable])) < 1e-12
    lines = go_no_go({"sparsity": rd}, usable)
    assert "PT with terminals, index 7" in lines[0] and "FLATTENED" in lines[0] and "below 0" in lines[0]
    # the early reading: large_diverse missing does not block, a usable cell missing does
    del arms["with7"][("large-diverse", "PT", "r16")]
    assert not outstanding(arms, usable, ladder)
    rd = reading(arms, usable, ladder)
    assert rd["PT"]["pooled"] is not None and rd["PT"]["large-diverse"] is None
    arms["without7"][("large-play", "NMR", "r64")]["incomplete"].append("seed 103 running")
    o = outstanding(arms, usable, ladder)
    assert len(o) == 1 and o[0][:4] == ("without7", "large-play", "NMR", "r64")
    assert reading(arms, usable, ladder)["NMR"]["pooled"] is None
    # arrange: file names map onto the keys
    two = {"leak2x2_sweeps/idx7_std_r16_antmaze_large_play_ens_mean": "A",
           "leak2x2_sweeps/idx7_cand_full_antmaze_medium_play_pt": "B",
           "leak2x2_sweeps/idx1_std_full_antmaze_medium_play_task": "C",
           "leak2x2_sweeps/idx0_std_zero_antmaze_large_diverse": "D",
           "leak2x2_sweeps/idx7_cand_motion_antmaze_large_play": "E"}
    std7, cand7, refs = arrange_2x2(two)
    assert std7[("large-play", "ENS_MEAN", "r16")] == "A" and cand7[("medium-play", "PT", Q.FULL)] == "B"
    assert refs[("medium-play", "std", 0, "task")] == "C" and refs[("large-diverse", "std", 0, "zero")] == "D"
    assert refs[("large-play", "cand", 7, "motion")] == "E"
    # spec: every file, its index and family
    sp = spec()
    assert len(sp) == 352
    e = sp["leak2x2_sweeps/idx7_std_n03_antmaze_large_play_nmr"]
    assert e["index"] == 7 and e["fam"] == "nmr" and e["fixed"]["return_range_split"] == "terminals"
    assert sp["leak2x2_sweeps/idx0_cand_motion_antmaze_medium_play"]["fam"] == "motion"
    print("selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("extract", "status", "render"))
    ap.add_argument("--snapshot", default=SNAPSHOT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    hold.parse()
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cmd == "extract":
        return cmd_extract(a)
    if a.cmd == "status":
        return cmd_status(a)
    if a.cmd == "render":
        return cmd_render(a)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

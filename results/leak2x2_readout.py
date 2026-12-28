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
# §14.242 item 2: the 2x2's paper quantities; §14.283: the sparsity side read as soon as it is complete
# --------------------------------------------------------------------------
ORDER = ("MR", "ENS_MEAN", "PT", "NMR")                    # §14.283: MR's and the ensemble's first (the branch rule)
SCORING = os.path.join(HERE, "paper", "snapshot_scoring.json")
REGISTERED = {"sparsity": os.path.join(HERE, "repl_rq1_readout_latest.txt"),      # §14.201
              "noise": os.path.join(HERE, "repl_rq1n_readout_latest.txt")}         # §14.226
FACTOR = {"sparsity": 100.0, "noise": 10.0}                # points per halving; points per 10% flipped (§14.243)


class only_variants:
    """Run rq1_readout's own functions over a subset of the datasets (its module-level VARIANTS)."""

    def __init__(self, variants):
        self.v = tuple(variants)

    def __enter__(self):
        self.keep, Q.VARIANTS = Q.VARIANTS, self.v

    def __exit__(self, *exc):
        Q.VARIANTS = self.keep


def repl_accuracy(path=SCORING):
    """The replication's accuracies A, as units 1-10 -- the 2x2 uses the replication's own reward models."""
    import repl_readout as RP
    snap = json.load(open(path))
    return RP.rekey_accuracy({tuple(a["key"][:3]) + (int(a["key"][3]),): a["value"] if a["value"] is not None
                              else a["reason"] for a in snap["accuracy_repl"]})


def a_units(fam, ladder, acc, variants=None):
    """{variant: [10 slopes of A]} exactly as rq1_readout.family_units computes A, or None if an A is missing."""
    ax = Q.AXES[ladder]
    lvls = tuple(ax["levels"]) + (Q.FULL,)
    out = {}
    for v in variants or Q.VARIANTS:
        if not all(isinstance(acc.get((fam, v, lv, s)), float) for lv in lvls for s in Q.SEEDS):
            return None
        xs = [ax["x"](v, lv) for lv in lvls]
        out[v] = [Q.dslope(xs, [acc[(fam, v, lv, s)] for lv in lvls], ax["sign"]) for s in Q.SEEDS]
    return out


def read_registered_form(ladder, std, cand, full, ctrl, acc, variants):
    """§14.5's reading with rq1_readout's own functions, the slopes, usability and (a)-(c) over `variants` (the
    datasets whose cells are complete), and the manipulation check over ALL FOUR datasets from the accuracies
    alone, as the registered reading pools it.  With variants = all four this is rq1_readout.run's reading.
    Returns ({fam: reading}, use, why); a reading gains "manip_subset" when the subset's own check differs."""
    task = {v: full.get((v, "task_reward")) for v in variants}
    zero = {v: ctrl.get((v, "trivial_zero_noterm")) for v in variants}
    mean = {v: ctrl.get((v, "trivial_mean_noterm")) for v in variants}
    with only_variants(variants):
        use, why = Q.usability(task, zero)
    if use is None:
        return None, None, why
    res = {}
    for fam in Q.FAMILIES:
        if not hold.shown(fam):
            continue
        with only_variants(variants):
            r = Q.read_family(fam, ladder, std, cand, acc, use, {v: full.get((v, fam)) for v in variants}, zero, mean)
        if r["status"] == "READ" and tuple(variants) != tuple(Q.VARIANTS):
            au = a_units(fam, ladder, acc)
            if au is None:
                r = {"status": "NOT READ", "why": [f"A missing for the four-dataset manipulation check ({fam})"]}
            else:
                m4 = Q.pooled_test(au)
                if m4["rejects"] != r["manip"]["rejects"]:
                    r["manip_subset"] = r["manip"]
                    base = r["verdict"].split("[", 1)[1].rstrip("]") if r["verdict"].startswith("FLAGGED") else r["verdict"]
                    r["verdict"] = base if m4["rejects"] else \
                        f"FLAGGED: the manipulation check did not reject, so this is not a sensitivity test [{base}]"
                r["manip"] = m4
        res[fam] = r
    return res, use, None


def index7_inputs(arms, refs, full, ctrl):
    """The index-7 arms in rq1_readout's shapes: with terminals x index 7 as the standard protocol, without
    terminals x index 7 as the candidate, the task reward at index 7 for usability (§14.242 item 2(i)).  Zero and
    the mean-constant are constants -- no return range, so index-free -- and are the replication's own cells."""
    std7, cand7 = arms["with7"], arms["without7"]
    full7 = {}
    for v in Q.VARIANTS:
        for m in FAMS:
            full7[(v, m)] = cand7.get((v, m, Q.FULL))
        full7[(v, "task_reward")] = refs.get((v, "cand", 7, "task"))
    return std7, cand7, full7, ctrl


def complete_variants(arms, refs, ladder):
    """The datasets whose 2x2 cells on this ladder (both index-7 arms, every family) and index-7 task reward are all
    complete -- the datasets an early reading can use."""
    lvls = tuple(Q.AXES[ladder]["levels"]) + (Q.FULL,)
    out = []
    for v in Q.VARIANTS:
        cells = [arms[a].get((v, f, lv)) for a in ("with7", "without7") for f in FAMS for lv in lvls]
        if not any(R.cell_ready(c) for c in cells + [refs.get((v, "cand", 7, "task"))]):
            out.append(v)
    return out


def check_rule_n(ladder, arms, full, ctrl, acc, log):
    """§14.242 item 2(ii): the rule-N arms through the same code must reproduce the registered replication reading
    (§14.201 sparsity, §14.226 noise) exactly -- both rq1_readout.run itself and the subset form used for the early
    index-7 reading.  Returns the registered reading {fam: reading} (Table 4's rule-N verdicts)."""
    sys.path.insert(0, os.path.join(HERE, "paper"))
    import render_verdicts as V
    want = V.parse_readout(open(REGISTERED[ladder]).read())
    res, use, uwhy, _ = Q.run(ladder, arms["with0"], arms["without0"], full, ctrl, acc)
    assert uwhy is None or not uwhy, uwhy
    V.assert_matches(res, want, f"2x2 item 2(ii) rule N, {ladder}, rq1_readout.run")
    usable = [v for v in Q.VARIANTS if use[v]["usable"]]
    three, _, why = read_registered_form(ladder, arms["with0"], arms["without0"], full, ctrl, acc, usable)
    assert why is None, why
    V.assert_matches(three, want, f"2x2 item 2(ii) rule N, {ladder}, the subset form over {usable}")
    log(f"(ii) ASSERTED: the rule-N arms through rq1_readout's code reproduce the registered replication reading "
        f"({'§14.201' if ladder == 'sparsity' else '§14.226'}) exactly -- every verdict, every pooled estimate and p "
        f"of the manipulation check, (a), (b) and (c) -- both through rq1_readout.run and through the subset form "
        f"over the usable datasets ({', '.join(usable)}) used for the early index-7 reading.")
    return res


def pts(x, ladder):
    return FACTOR[ladder] * x


def piv(e, ladder, places=1):
    """An interval dict (mean, lower, upper) in points."""
    if e is None:
        return "n/a"
    f = lambda x: f"{pts(x, ladder):+.{places}f}"
    return f"{f(e['mean'])} [{f(e['lower'])}, {f(e['upper'])}]"


def report_family(fam, r, ladder, log):
    if r is None or r["status"] != "READ":
        log(f"  {fam}: NOT READ -- " + "; ".join((r or {}).get("why", ["no reading"])[:3]))
        return
    log(f"  {fam}: VERDICT under index 7: {r['verdict']}")
    log(f"      manipulation check (A, all 4 datasets): {piv(r['manip']['e'], ladder, 2)}  p = {r['manip']['t']['p']:.4g}  "
        f"{'REJECTS' if r['manip']['rejects'] else 'does NOT reject'}"
        + ("   [the three datasets' own check differs: AUTHOR TO NOTE]" if "manip_subset" in r else ""))
    log(f"      usable (task reward at index 7): {', '.join(r['usable'])}")
    for part, lab in (("a", "(a) candidate slope"), ("b", "(b) candidate - standard")):
        if part in r:
            t = r[part]
            log(f"      {lab:26s} pooled {piv(t['e'], ladder)}  p = {t['t']['p']:.4g}  {'REJECTS' if t['rejects'] else 'does NOT reject'}"
                + "   per dataset: " + ", ".join(f"{v} {piv(t['per'][v], ladder)}" for v in t["per"]))
    if "c" in r and r["c"]:
        for k in ("zero", "mean"):
            t = r["c"][k]
            log(f"      (c) family - {k:4s}            pooled {100 * t['e']['mean']:+.1f} [{100 * t['e']['lower']:+.1f}, "
                f"{100 * t['e']['upper']:+.1f}] points  p = {t['t']['p']:.4g}  {'REJECTS' if t['rejects'] else 'does NOT reject'}")


def report_delta(fam, rd, key, name, ladder, usable, log):
    e = rd[fam]
    if e["pooled"] is None:
        log(f"  {fam}: {name} not complete")
        return
    log(f"  {fam}: {name} pooled (usable: {', '.join(usable)}) {piv(e['pooled'][key], ladder)};  per dataset: "
        + ", ".join(f"{v} {piv(e[v][key], ladder)}" for v in usable if e.get(v)))


def table4(regs, idx7, rds, ladders, full=False):
    """Table 4: per family and ladder, the pooled slope in each of the four cells (points) and the verdict under each
    normalization.  full=True adds the exact intervals."""
    def vw(r):
        if r is None or r.get("status") != "READ":
            return "n/a"
        v = r["verdict"]
        return ("F" if v.startswith("FLAGGED") else "S" if v.startswith("SENSITIVE") else "--")
    def cell(e, ladder):
        if e is None:
            return "n/a"
        m = f"{pts(e['mean'], ladder):.1f}".replace("-", "$-$")
        if not full:
            return m
        lo, hi = (f"{pts(e[k], ladder):.1f}".replace("-", "$-$") for k in ("lower", "upper"))
        return f"{m} {{\\footnotesize [{lo}, {hi}]}}"
    rows = []
    for ladder in ladders:
        rows.append(f"  \\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{'Sparsity' if ladder == 'sparsity' else 'Label noise'}}}}} \\\\")
        for fam in ORDER:
            p = rds[ladder][fam]["pooled"]
            cells = [cell(None if p is None else p[k], ladder) for k in ("with0", "with7", "without0", "without7")]
            rows.append(f"  {FAM_TEX[fam]} & " + " & ".join(cells) + f" & {vw(regs[ladder].get(fam))} & {vw(idx7[ladder].get(fam))} \\\\")
        rows.append("  \\midrule")
    rows = rows[:-1]
    sep = "@{\\hspace{5pt}}" if not full else " "         # 5 pt between columns in one column (§14.285)
    spec = "@{}l" + "".join(sep + c for c in "rrrr") + "".join(sep + c for c in "cc") + "@{}"
    return ("\\begin{tabular}{" + spec + "}\n  \\toprule\n"
            "  & \\multicolumn{2}{c}{With terminals} & \\multicolumn{2}{c}{Without} & \\multicolumn{2}{c}{Verdict} \\\\\n"
            "  \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n"
            "  Family & N & 7 & N & 7 & N & 7 \\\\\n  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n"
            "  \\multicolumn{7}{@{}l}{\\footnotesize Pooled slopes in points: sparsity per halving,} \\\\\n"
            "  \\multicolumn{7}{@{}l}{\\footnotesize noise per 10\\% flipped. N: rule N; 7: index 7.} \\\\\n"
            "  \\multicolumn{7}{@{}l}{\\footnotesize S: sensitive; --: not sensitive; F: flagged.} \\\\\n"
            "  \\multicolumn{7}{@{}l}{\\footnotesize Three datasets: large-diverse is excluded} \\\\\n"
            "  \\multicolumn{7}{@{}l}{\\footnotesize by usability.} \\\\\n\\end{tabular}\n")


def appendix_table(rd, usable, ladder):
    """The full 2x2 per dataset, in points: rule N, index 7 and their difference, with and without terminals."""
    rows = []
    for fam in ORDER:
        for v in ("pooled",) + tuple(Q.VARIANTS):
            e = rd[fam].get(v)
            lab = "pooled" if v == "pooled" else _SHORT[v] + ("" if v in usable else "$^\\dagger$")
            def c(k):
                if e is None:
                    return "n/a"
                f = lambda x: f"{pts(x, ladder):.1f}".replace("-", "$-$")
                return f"{f(e[k]['mean'])} {{\\scriptsize [{f(e[k]['lower'])}, {f(e[k]['upper'])}]}}"
            rows.append(f"  {FAM_TEX[fam] if v == 'pooled' else ''} & {lab} & "
                        + " & ".join(c(k) for k in ("with0", "with7", "d_with", "without0", "without7", "d_without")) + " \\\\")
        rows.append("  \\midrule")
    rows = rows[:-1]
    unit = "per halving of the training pairs" if ladder == "sparsity" else "per 10\\% of labels flipped"
    sep = "@{\\hspace{5pt}}"                       # 5 pt between columns, not 12: the table fits 6.75 in
    return ("\\begin{tabular}{@{}l" + "".join(sep + "l" for _ in range(7)) + "@{}}\n  \\toprule\n"
            "  & & \\multicolumn{3}{c}{With terminals} & \\multicolumn{3}{c}{Without terminals} \\\\\n"
            "  \\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
            "  Family & Data & N & 7 & 7 $-$ N & N & 7 & 7 $-$ N \\\\\n  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n"
            f"  \\multicolumn{{8}}{{@{{}}l}}{{\\footnotesize Slopes in points {unit}; exact 95\\% intervals.}} \\\\\n"
            "  \\multicolumn{8}{@{}l}{\\footnotesize N: rule N; 7: index 7. $^\\dagger$ excluded by usability.} \\\\\n"
            "  \\multicolumn{8}{@{}l}{\\footnotesize The original study used the leak-free index 1 on medium-play "
            "for every family; the 2 $\\times$ 2 uses index 7 there.} \\\\\n\\end{tabular}\n")


_SHORT = {"medium-play": "m-play", "medium-diverse": "m-div", "large-play": "l-play", "large-diverse": "l-div"}


def cmd_item2(a):
    """The three-dataset reading of one ladder (§14.242 item 2, §14.283), or NOT YET with what is outstanding."""
    snap, arms, refs, full, ctrl = load(a.snapshot)
    usable = usable_datasets(full, ctrl)
    acc = repl_accuracy()
    ladder = a.ladder
    print(f"snapshot extracted {snap['meta']['extracted_utc']}; ladder {ladder}")
    o = outstanding(arms, usable, ladder)
    ref_missing = [v for v in usable if R.cell_ready(refs.get((v, "cand", 7, "task")))]
    lines = []
    log = lines.append
    reg = check_rule_n(ladder, arms, full, ctrl, acc, log)               # (ii) runs whatever the 2x2's state
    if o or ref_missing:
        print(f"NOT YET: {len(o)} usable-dataset 2x2 cell(s) outstanding" +
              (f"; index-7 task reward not complete on {', '.join(ref_missing)}" if ref_missing else ""))
        for arm, v, fam, lv, r in o[:10]:
            print(f"    {arm:9s} {v:15s} {fam:9s} {lv:5s} {r}")
        print("\n".join(lines))
        return 0                                  # nothing of the index-7 arms is computed before every cell is complete
    variants = complete_variants(arms, refs, ladder)
    std7, cand7, full7, ctrl7 = index7_inputs(arms, refs, full, ctrl)
    if tuple(variants) == tuple(Q.VARIANTS):
        res7, use7, why7, _ = Q.run(ladder, std7, cand7, full7, ctrl7, acc)
        label = f"READING, {ladder.upper()} (all four datasets complete)"
    else:
        res7, use7, why7 = read_registered_form(ladder, std7, cand7, full7, ctrl7, acc, variants)
        label = (f"THREE-DATASET READING, {ladder.upper()}" + (" ONLY" if ladder == "sparsity" else "")
                 + f"  (datasets complete: {', '.join(variants)}; large-diverse's rows follow when its tails finish)")
    rd = reading(arms, usable, ladder)
    out = [label, "No branch is labelled: the author applies the paper's rule (WRITING_PLAN.md section 0).", ""]
    L = out.append
    L("1. MR'S AND THE AVERAGING MR ENSEMBLE'S VERDICTS UNDER INDEX 7 (item 2(i), §14.5's code), AND THEIR Δa")
    if why7:
        L("  index-7 reading NOT READ: " + "; ".join(why7[:4]))
    else:
        L("  usability (task reward at index 7 - zero, without terminals): " + ", ".join(
            f"{v} {'USABLE' if use7[v]['usable'] else 'EXCLUDED'} ({100 * use7[v]['e']['mean']:+.1f} points, p {use7[v]['t']['p']:.4g})"
            for v in use7))
    for fam in ("MR", "ENS_MEAN"):
        report_family(fam, None if why7 else res7.get(fam), ladder, L)
        report_delta(fam, rd, "d_without", "Δa (without terminals: index 7 - rule N)", ladder, usable, L)
    L("")
    L("2. PT'S AND NMR'S VERDICTS UNDER INDEX 7")
    for fam in ("PT", "NMR"):
        report_family(fam, None if why7 else res7.get(fam), ladder, L)
        report_delta(fam, rd, "d_without", "Δa (without terminals: index 7 - rule N)", ladder, usable, L)
    L("")
    L("   Δstd (with terminals: index 7 - rule N), every family")
    for fam in ORDER:
        report_delta(fam, rd, "d_with", "Δstd", ladder, usable, L)
    L("")
    L("   THE REFERENCES (full data, points, mean ± sd over seeds; every 2x2 cell)")
    rm = ref_means(refs, full, ctrl)
    refs_tex = refs_table(rm, usable, lambda s: L(s))
    L("")
    L("   THE PER-DATASET ROWS (raw slope units, as the readout's tables)")
    ladder_tex = ladder_table(rd, usable, lambda s: L(s))
    L("")
    L("3. " + lines[0])
    L("")
    L("   Rule-N verdicts (the registered replication reading): " + ", ".join(f"{f} {reg[f]['verdict']}" for f in ORDER))
    print("\n".join(out))
    regs, idx7, rds = {ladder: reg}, {ladder: ({} if why7 else res7)}, {ladder: rd}
    files = {"tab_2x2_table4_onecol.tex": table4(regs, idx7, rds, (ladder,)),
             "tab_2x2_table4_full.tex": table4(regs, idx7, rds, (ladder,), full=True),
             f"tab_2x2_appendix_{ladder}.tex": appendix_table(rd, usable, ladder),
             "tab_2x2_refs.tex": refs_tex}
    m = snap["meta"]
    head = (f"% Generated by iqlpref results/leak2x2_readout.py item2 --ladder {ladder} from snapshot_2x2.json (extracted "
            f"{m['extracted_utc']}, iqlpref {m['iqlpref']['commit'][:7]}). {label.split('  ')[0]}. Do not edit by hand.\n")
    sys.path.insert(0, os.path.join(HERE, "paper"))
    import icml_style as IS
    os.makedirs(a.out, exist_ok=True)
    for name, body in files.items():
        open(os.path.join(a.out, name), "w").write(head + body)
        if not a.no_copy:
            os.makedirs(COPY, exist_ok=True)
            shutil.copy2(os.path.join(a.out, name), os.path.join(COPY, name))
        w = IS.tabular_width(body)
        print(f"  {name}: {w:.2f} pt under \\small (column 234.88, full 487.82)")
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
    # ---- item 2 (§14.242, §14.283): the early form equals rq1_readout.run when large-diverse is unusable ----
    lv_all = tuple(Q.AXES["sparsity"]["levels"]) + (Q.FULL,)
    arms2 = {a: {} for a in ARMS}
    full2, ctrl2, acc2 = {}, {}, {}
    slope = {"with0": 0.010, "with7": 0.0, "without0": 0.020, "without7": 0.035}
    for i, v in enumerate(Q.VARIANTS):
        for fam in FAMS:
            for lv in lv_all:
                x = Q.AXES["sparsity"]["x"](v, lv)
                for a, b in slope.items():
                    arms2[a][(v, fam, lv)] = cell(0.3 + b * x * (1 + 0.1 * i))
                for s_ in S:
                    acc2[(fam, v, lv, s_)] = float(0.8 - 0.03 * x + rng.normal(0, 0.003))
            full2[(v, fam)] = arms2["without0"][(v, fam, Q.FULL)]
        full2[(v, "task_reward")] = cell(0.5 if v != "large-diverse" else 0.0)
        ctrl2[(v, "trivial_zero_noterm")] = cell(0.0)
        ctrl2[(v, "trivial_mean_noterm")] = cell(0.0)
    for c_ in list(full2.values()) + list(ctrl2.values()):
        if c_ is not None:
            c_["scores"] = {k: max(0.0, x) for k, x in c_["scores"].items()}
    ref, _, uw, _ = Q.run("sparsity", arms2["with7"], arms2["without7"], full2, ctrl2, acc2)
    assert not uw
    early, use_e, why = read_registered_form("sparsity", arms2["with7"], arms2["without7"], full2, ctrl2, acc2,
                                             Q.VARIANTS[:3])
    assert why is None and Q.VARIANTS == ("medium-play", "medium-diverse", "large-play", "large-diverse")
    for fam in FAMS:
        assert ref[fam]["verdict"] == early[fam]["verdict"], (fam, ref[fam]["verdict"], early[fam]["verdict"])
        for part in ("a", "b"):
            assert ref[fam][part]["e"] == early[fam][part]["e"] and ref[fam][part]["t"]["p"] == early[fam][part]["t"]["p"]
        assert ref[fam]["manip"]["e"] == early[fam]["manip"]["e"], fam            # pooled over all four, as registered
        assert ref[fam]["c"]["zero"]["e"] == early[fam]["c"]["zero"]["e"]
    assert a_units("MR", "sparsity", acc2) is not None and a_units("MR", "sparsity", {}) is None
    rd2 = reading(arms2, list(Q.VARIANTS[:3]), "sparsity")
    for t4 in (table4({"sparsity": ref}, {"sparsity": early}, {"sparsity": rd2}, ("sparsity",)),
               table4({"sparsity": ref}, {"sparsity": early}, {"sparsity": rd2}, ("sparsity",), full=True),
               appendix_table(rd2, list(Q.VARIANTS[:3]), "sparsity")):
        body = t4.split("\\midrule", 1)[1].split("\\bottomrule")[0]
        assert body.count("\\\\") >= 4 and "n/a" not in body, t4
    t4 = table4({"sparsity": ref}, {"sparsity": early}, {"sparsity": rd2}, ("sparsity",))
    mr = [l for l in t4.splitlines() if l.strip().startswith("MR &")][0]
    assert f"{100 * rd2['MR']['pooled']['without7']['mean']:.1f}" in mr, mr
    assert complete_variants(arms2, {(v, "cand", 7, "task"): full2[(v, "task_reward")] for v in Q.VARIANTS},
                             "sparsity") == list(Q.VARIANTS)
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
    ap.add_argument("cmd", nargs="?", choices=("extract", "status", "render", "item2"))
    ap.add_argument("--ladder", choices=LADDERS, default="sparsity", help="item2: the ladder to read (§14.283)")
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
    if a.cmd == "item2":
        return cmd_item2(a)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""render_scoring.py -- the scoring-statistic ablation, from the snapshot only (gp_reward-priors HANDOFF
§14.221; built §14.222).  DESCRIPTIVE: no test, and no change to any registered statistic (L10 stays).

Never touches W&B: it reads results/paper/snapshot_scoring.json (extract_scoring.py).  Per run, from
its 200 evaluations:
    L10   mean of evaluations 191-200 (the registered statistic)
    LAST  evaluation 200 alone (what PT's released code reports)
    MAX   the maximum over all 200
Units: points (x100 of the success fraction).  A run without all 200 evaluations is listed and
skipped; a cell is used only when it is audit-clean, complete, and has 10 such runs.

THE RULES IT KEEPS.
- Within-reward only: every number compares statistics WITHIN one reward's runs; no table ranks or
  contrasts families (the cross-family rule).  Pooled summaries pool runs, not families' contrasts.
- §14.5's reading gate: a candidate (no-terminals) ladder cell is used only after its family's
  registered reading on that ladder (rescale_readout.REGISTERED_READ for Study 1, seeds 1-10;
  repl_readout.REGISTERED_READ for the replication).  4e reruns a reading only where it was made.
- The BNN/CVaR hold: the snapshot holds none of those cells; any that appear are dropped.
- Dissertation wording: "with terminals" / "without terminals".

OUTPUTS (tabular environments only, booktabs; captions stay in LaTeX):
    tab_scoring_stats.tex    item 3: L10, LAST, MAX and the paired LAST - L10, MAX - L10 (exact
                             stratified 95% intervals over the condition's cells), by family x
                             dataset x protocol
    tab_scoring_noise.tex    items 4a-4d: drift, variance ratio to episode sampling, lag-1
                             autocorrelation, SD(LAST)/SD(L10) between seeds, by family x dataset x
                             protocol
    tab_scoring_rq1.tex      item 4e: the registered RQ1 readings rerun under each statistic
    tab_scoring_ptarm.tex    item 2: the PT-pipeline reference arm R under each statistic
    scoring_conditions.csv   item 4d per condition (results/paper/out/ only)
The script prints every number it renders, the skipped runs, and the citable sentences for 4a-4e.

    python results/paper/render_scoring.py [--out DIR] [--snapshot PATH] [--no-copy]
    python results/paper/render_scoring.py --selftest
--out defaults to ~/Research/loren/proposal/figures/generated/ (left uncommitted there); a copy goes to
results/paper/out/ unless --no-copy.
"""

import argparse
import copy
import csv
import decimal
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.path.dirname(RESULTS)
sys.path.insert(0, RESULTS)
sys.path.insert(0, ROOT)

import eval_readout as R                                   # noqa: E402
import exp_readout as X                                    # noqa: E402
import hold                                                # noqa: E402

SNAPSHOT = os.path.join(HERE, "snapshot_scoring.json")
OUT = os.path.expanduser("~/Research/loren/proposal/figures/generated")
COPY = os.path.join(HERE, "out")
OUT_ICML = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY_ICML = os.path.join(HERE, "out", "icml")
STATS = ("L10", "LAST", "MAX")
FAMS = ("MR", "PT", "NMR", "ENS_MEAN")
FAM_TEX = {"MR": "MR", "PT": "PT", "NMR": "NMR", "ENS_MEAN": "Ensemble mean"}
DATASETS = ("medium-play", "medium-diverse", "large-play", "large-diverse")
PROTOCOLS = ("with", "without")
PROT_TEX = {"with": "with terminals", "without": "without terminals"}
EPISODES = 100                                             # episodes per evaluation
EVAL_POINTS = 200
DRIFT_BIG = 5.0                                            # points
REPL_FAM = {"mr": "MR", "pt": "PT", "nmr": "NMR", "ens_mean": "ENS_MEAN", "task": "task_reward"}
NOISE_LEVELS = tuple(X.NOISE_LEVELS)
SPARSE_LEVELS = tuple(X.LEVELS)
SENS_LEVELS = tuple(f"{lv}o" for lv in NOISE_LEVELS)
HELD = ("BNN", "ENS_CVAR", "CVAR", "bnn")


# --------------------------------------------------------------------------
# Labels (pure)
# --------------------------------------------------------------------------
def _dash(v):
    return v.replace("_", "-")


def labels(group, key, name=None):
    """dict(study, reward, dataset, level, arm) for one collector cell, or None if out of scope.
    Rewards: MR PT NMR ENS_MEAN task_reward task_reward_r1 motion zero mean (and their own names)."""
    key = list(key)
    if group == "timeonly":
        return None                                        # the pre-fix PT cells: a defective control
    if group == "anchor":
        return {"study": "study1", "reward": key[1], "dataset": X._short(key[0]), "level": "full", "arm": "anchor"}
    if group == "ctrl":
        v, kind = key
        if kind.startswith("trivial_"):
            return {"study": "study1", "reward": kind.split("_")[1], "dataset": v, "level": "full",
                    "arm": "trivial" + ("_noterm" if kind.endswith("_noterm") else "")}
        if kind == "heuristic":
            return {"study": "study1", "reward": "motion", "dataset": v, "level": "full", "arm": "heuristic"}
        arm, method = kind.split("_", 1)
        return {"study": "study1", "reward": "motion" if method == "heuristic" else method, "dataset": v,
                "level": "full", "arm": arm}
    if group.startswith(("std_", "cand_", "rescale_")):
        v, method, lv = key
        return {"study": "study1", "reward": method, "dataset": v, "level": lv,
                "arm": "rescale" if group.startswith("rescale_") else group.split("_")[0]}
    if group == "normtest":
        fam, v, prot, idx = key
        return {"study": "normtest", "reward": REPL_FAM[fam], "dataset": _dash(v), "level": f"idx{idx}", "arm": prot}
    if group == "normtest_zero":
        v, prot = key
        return {"study": "normtest", "reward": "zero", "dataset": _dash(v), "level": "full", "arm": prot}
    if group == "repl":
        base = (name or key[0]).split("/")[-1]
        prot, lv, rest = base.split("_", 2)
        rest = rest.split("antmaze_", 1)[1]
        v = next(x for x in ("medium_play", "medium_diverse", "large_play", "large_diverse") if rest.startswith(x))
        fam = rest[len(v) + 1:]
        if lv in ("zero", "mean"):
            return {"study": "repl", "reward": lv, "dataset": _dash(v), "level": "full", "arm": prot}
        return {"study": "repl", "reward": REPL_FAM.get(fam, fam), "dataset": _dash(v), "level": lv, "arm": prot}
    raise ValueError(f"unknown group {group!r}")


def run_stats(r):
    t = np.asarray(r["tail"], dtype=float)
    return {"L10": float(t.mean()), "LAST": float(t[-1]), "MAX": float(r["max"])}


def held(cell):
    return not hold.INCLUDE and any(t in " ".join(cell["key"]) + " " + str(cell.get("name") or "") for t in HELD)


# --------------------------------------------------------------------------
# Cells (pure)
# --------------------------------------------------------------------------
def rebuild(snap):
    """[cond]: one entry per collector cell, with its labels, protocol, runs by seed and readiness.
    Plus [skipped runs]."""
    by_sweep = {}
    for r in snap["runs"]:
        by_sweep.setdefault(r["sweep"], []).append(r)
    conds, skipped = [], []
    seen_skip = set()
    for c in snap["cells"]:
        if held(c):
            continue
        lab = labels(c["group"], c["key"], c.get("name"))
        if lab is None:
            continue
        runs = by_sweep.get(c["sweep"], [])
        why = []
        if c["audit"]:
            why.append(f"audit: {c['audit'][0]}")
        if c["incomplete"]:
            why.append(f"incomplete: {c['incomplete'][0]}")
        prots = {r["drop_terminals"] for r in runs}
        if len(prots) > 1:
            why.append("runs disagree on drop_terminals")
        good = {}
        for r in runs:
            if r["n_points"] != EVAL_POINTS or r["state"] != "finished":
                if r["run"] not in seen_skip:
                    seen_skip.add(r["run"])
                    skipped.append((r["run"], r["sweep"], r["seed"], r["n_points"], r["state"]))
                continue
            if r["seed"] in good:
                why.append(f"seed {r['seed']} twice")
            good[r["seed"]] = r
        if len(good) != 10:
            why.append(f"{len(good)} runs with {EVAL_POINTS} evaluations")
        conds.append({"group": c["group"], "key": tuple(c["key"]), "name": c.get("name"), "sweep": c["sweep"],
                      "index": c.get("index"), "audit": c["audit"], "incomplete": c["incomplete"],
                      "protocol": ("without" if prots == {True} else "with" if prots == {False} else None),
                      "runs": good, "ready": not why, "why": why, **lab})
    return conds, skipped


def registered_read():
    """{(study, ladder): {families read}} -- the gates, from the readouts' own records."""
    import repl_readout as RP
    import rescale_readout as RS
    out = {}
    for ladder in ("sparsity", "noise"):
        out[("study1", ladder)] = set(RS.REGISTERED_READ[ladder])
        out[("repl", ladder)] = set(RP.REGISTERED_READ[ladder])
    return out


def ladder_of(level):
    return ("sparsity" if level in SPARSE_LEVELS else "noise" if level in NOISE_LEVELS + SENS_LEVELS else None)


def gated(cond, read):
    """True if §14.5's gate keeps this cell out: a no-terminals ladder cell (or its rescaling
    companion) of a family whose registered reading on that ladder is not made."""
    lad = ladder_of(cond["level"])
    if cond["protocol"] != "without" or lad is None or cond["study"] not in ("study1", "repl"):
        return False
    return cond["reward"] not in read.get((cond["study"], lad), set())


def usable(conds, read):
    """Ready, ungated cells, each sweep once (a sweep can sit under two collectors' keys)."""
    out, seen = [], set()
    for c in conds:
        if not c["ready"] or gated(c, read) or c["sweep"] in seen:
            continue
        seen.add(c["sweep"])
        out.append(c)
    return out


# --------------------------------------------------------------------------
# Item 3 and items 4a-4d (pure)
# --------------------------------------------------------------------------
def stat_matrix(cond):
    """{stat: array over the cell's seeds, sorted} in points."""
    seeds = sorted(cond["runs"])
    st = [run_stats(cond["runs"][s]) for s in seeds]
    return {k: 100 * np.array([x[k] for x in st]) for k in STATS}


def paired_interval(groups):
    """Exact stratified 95% interval of the pooled mean of per-cell paired differences (points)."""
    units = [u / 100 for g in groups for u in g]
    delta, exact = X.unit_delta(units, X.SCORE_LATTICE)
    if not exact:
        return None
    e = X.stratified_exact([np.asarray(g) / 100 for g in groups], delta)
    return {"mean": 100 * e["mean"], "lower": 100 * e["lower"], "upper": 100 * e["upper"]}


def item3(cells):
    """{(fam, dataset, protocol): dict} -- L10, LAST, MAX means and the paired differences."""
    out = {}
    for fam in FAMS:
        for ds in DATASETS:
            for p in PROTOCOLS:
                cs = [c for c in cells if (c["reward"], c["dataset"], c["protocol"]) == (fam, ds, p)]
                if not cs:
                    continue
                ms = [stat_matrix(c) for c in cs]
                row = {"cells": len(cs), "runs": 10 * len(cs)}
                for k in STATS:
                    row[k] = float(np.mean(np.concatenate([m[k] for m in ms])))
                row["LAST-L10"] = paired_interval([m["LAST"] - m["L10"] for m in ms])
                row["MAX-L10"] = paired_interval([m["MAX"] - m["L10"] for m in ms])
                out[(fam, ds, p)] = row
    return out


def run_noise(r):
    """Per-run quantities for 4a-4c (points)."""
    t = 100 * np.asarray(r["tail"], dtype=float)
    drift = float(t[5:].mean() - t[:5].mean())
    slope = float(np.polyfit(np.arange(1, 11), t, 1)[0])
    p = t.mean() / 100
    sd_obs = float(t.std(ddof=1))
    var_bin = p * (1 - p) / EPISODES * 1e4
    ratio = float(sd_obs ** 2 / var_bin) if var_bin > 0 else None
    dev = t - t.mean()
    return {"drift": drift, "slope": slope, "l10_minus_last": float(t.mean() - t[-1]), "sd": sd_obs,
            "var_ratio": ratio, "ac_num": float((dev[:-1] * dev[1:]).sum()), "ac_den": float((dev ** 2).sum())}


def cond_spread(cond):
    """Item 4d for one condition: SD across seeds of each statistic, and SD(LAST)/SD(L10)."""
    m = stat_matrix(cond)
    sd = {k: float(m[k].std(ddof=1)) for k in STATS}
    return {**{f"sd_{k}": sd[k] for k in STATS},
            "ratio_last": sd["LAST"] / sd["L10"] if sd["L10"] > 0 else None,
            "ratio_max": sd["MAX"] / sd["L10"] if sd["L10"] > 0 else None}


def summarize_noise(runs_q, spreads):
    """One condition-group's 4a-4d summary."""
    d = np.array([q["drift"] for q in runs_q])
    sl = np.array([q["slope"] for q in runs_q])
    vr = np.array([q["var_ratio"] for q in runs_q if q["var_ratio"] is not None])
    num = sum(q["ac_num"] for q in runs_q)
    den = sum(q["ac_den"] for q in runs_q)
    rho = num / den if den > 0 else None
    rl = np.array([s["ratio_last"] for s in spreads if s["ratio_last"] is not None])
    return {"runs": len(runs_q), "drift_median": float(np.median(d)),
            "drift_q1": float(np.percentile(d, 25)), "drift_q3": float(np.percentile(d, 75)),
            "drift_big": float(np.mean(np.abs(d) > DRIFT_BIG)), "slope_median": float(np.median(sl)),
            "l10_minus_last": float(np.mean([q["l10_minus_last"] for q in runs_q])),
            "var_ratio_median": float(np.median(vr)) if vr.size else None, "var_ratio_n": int(vr.size),
            "rho1": rho, "n_eff": (10 * (1 - rho) / (1 + rho)) if rho is not None and rho > -1 else None,
            "sd_ratio_median": float(np.median(rl)) if rl.size else None, "sd_ratio_n": int(rl.size),
            "conditions": len(spreads)}


def item4(cells):
    """{(fam, dataset, protocol): 4a-4d summary}, [per-condition rows], and the pooled summary."""
    out, rows, all_q, all_s = {}, [], [], []
    for fam in FAMS:
        for ds in DATASETS:
            for p in PROTOCOLS:
                cs = [c for c in cells if (c["reward"], c["dataset"], c["protocol"]) == (fam, ds, p)]
                if not cs:
                    continue
                q = [run_noise(r) for c in cs for r in c["runs"].values()]
                s = []
                for c in cs:
                    sp = cond_spread(c)
                    s.append(sp)
                    rows.append({"study": c["study"], "family": fam, "dataset": ds, "protocol": p,
                                 "level": c["level"], "arm": c["arm"], "sweep": c["sweep"], **sp})
                out[(fam, ds, p)] = summarize_noise(q, s)
                all_q += q
                all_s += s
    return out, rows, (summarize_noise(all_q, all_s) if all_q else None)


# --------------------------------------------------------------------------
# Item 4e: the registered readings under each statistic
# --------------------------------------------------------------------------
def as_cells(conds, stat, unit_of=lambda s: s):
    """{(group, key): cell} in the collectors' shape, "scores" = the statistic; unready cells keep
    their audit / incomplete so the readouts' own readiness check refuses them."""
    out = {}
    for c in conds:
        scores = {unit_of(s): run_stats(r)[stat] for s, r in c["runs"].items()}
        cell = {"sweep": c["sweep"], "index": c["index"], "name": c["name"], "audit": list(c["audit"]),
                "incomplete": list(c["incomplete"]) + ([] if c["ready"] else c["why"]),
                "scores": scores, "robust": dict(scores), "max": dict(scores)}
        out[(c["group"], c["key"])] = cell
    return out


def _group(cells, g):
    return {k: v for (gg, k), v in cells.items() if gg == g}


def gate_cand(cand, read_fams):
    """No-terminals ladder cells of families not read are withheld (NOT READ, never computed)."""
    return {k: (v if (k[1] in read_fams or k[2] == X.FULL) else None) for k, v in cand.items()}


def effect(units):
    """Δ, σ (SD of the pooled units), Δ/σ and P(one unit has Δ's sign) = Φ(|Δ|/σ)."""
    u = np.asarray(units, dtype=float)
    d, s = float(u.mean()), float(u.std(ddof=1))
    z = d / s if s > 0 else None
    return {"delta": 100 * d, "sigma": 100 * s, "z": z,
            "p_one": 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))) if z is not None else None}


def icml_units(t5):
    """The paper's units (§14.242, §14.243): summarize_reading reports every slope x100; on the noise
    ladder that is points per unit of flip fraction, so x0.1 gives points per 10% of labels flipped.
    Δ/σ, P(one unit) and p are unitless and stay."""
    out = {}
    for (study, ladder, fam), by in t5.items():
        f = 0.1 if ladder == "noise" else 1.0
        nb = {}
        for stat, sm in by.items():
            sm = dict(sm)
            for part in ("a", "b"):
                if part in sm:
                    sm[part] = dict(sm[part], **{k: f * sm[part][k] for k in ("mean", "lower", "upper", "width", "delta", "sigma")})
            nb[stat] = sm
        out[(study, ladder, fam)] = nb
    return out


def summarize_reading(r):
    if not r or r.get("status") != "READ":
        return {"status": "NOT READ", "why": (r or {}).get("why")}
    out = {"status": "READ", "verdict": r["verdict"].split(" (")[0].split(":")[0], "verdict_full": r["verdict"]}
    for part, unit in (("a", "S_cand"), ("b", "diff")):
        if part not in r:
            continue
        e = r[part]["e"]
        units = [x for v in r["usable"] for x in r["units"][v][unit]]
        out[part] = {"mean": 100 * e["mean"], "lower": 100 * e["lower"], "upper": 100 * e["upper"],
                     "width": 100 * (e["upper"] - e["lower"]), "p": r[part]["t"]["p"],
                     "rejects": r[part]["rejects"], **effect(units)}
    return out


def raw_readings(snap, conds, read, stat="L10"):
    """{(study, ladder): (res, use)} -- rq1_readout.run's own output for the four registered readings, with
    each cell scored by `stat` (L10 = the registered score).  Gated as §14.5 gates (read = registered_read())."""
    import rq1_readout as Q
    import repl_readout as RP
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import replication as Y
    sys.argv = _argv
    acc1 = {tuple(a["key"][:3]) + (int(a["key"][3]),): a["value"] if a["value"] is not None else a["reason"]
            for a in snap["accuracy"]}
    accr = RP.rekey_accuracy({tuple(a["key"][:3]) + (int(a["key"][3]),): a["value"] if a["value"] is not None
                              else a["reason"] for a in snap["accuracy_repl"]})
    winners, gwin = snap["winners"], snap["grid_winners"]
    s1 = [c for c in conds if c["study"] == "study1"]
    rp = [c for c in conds if c["study"] == "repl"]
    c1 = as_cells(s1, stat)
    cr = as_cells(rp, stat, unit_of=lambda s: s - RP.OFFSET)
    out = {}
    for ladder in ("sparsity", "noise"):
        fams = read[("study1", ladder)]
        std, cand = copy.deepcopy(_group(c1, f"std_{ladder}")), gate_cand(copy.deepcopy(_group(c1, f"cand_{ladder}")), fams)
        std, cand, full = Q.assemble(std, cand, _group(c1, "anchor"), _group(c1, "ctrl"), winners, gwin)
        full = {k: (v if (k[1] in fams or k[1] == "task_reward") else None) for k, v in full.items()}
        cand = {k: (v if k[1] in fams else None) for k, v in cand.items()}
        res, use, _, _ = Q.run(ladder, std, cand, full, _group(c1, "ctrl"), acc1)
        out[("study1", ladder)] = ({f: r for f, r in res.items() if f in fams}, use)
        fams = read[("repl", ladder)]
        rcells = {c["name"]: v for (g, k), v in cr.items() for c in rp if (c["group"], c["key"]) == (g, k)}
        std, cand, full, ctrl = RP.arrange(rcells, Y)
        cand = {k: (v if k[1] in fams else None) for k, v in cand.items()}
        full = {k: (v if (k[1] in fams or k[1] == "task_reward") else None) for k, v in full.items()}
        res, use, _, _ = Q.run(ladder, std, cand, full, ctrl, accr)
        out[("repl", ladder)] = ({f: r for f, r in res.items() if f in fams}, use)
    return out


def readings(snap, conds, read):
    """{(study, ladder, fam): {stat: summary}} for every family whose registered reading was made."""
    out = {}
    for stat in STATS:
        for (study, ladder), (res, _) in raw_readings(snap, conds, read, stat).items():
            for fam, r in res.items():
                out.setdefault((study, ladder, fam), {})[stat] = summarize_reading(r)
    return out


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------
def r1(x, places="0.1"):
    q = decimal.Decimal(repr(round(float(x), 9))).quantize(decimal.Decimal(places), decimal.ROUND_HALF_UP)
    return f"{q}"


def sr1(x, places="0.1"):
    t = r1(x, places)
    return t if t.startswith("-") else "+" + t


def iv(e):
    return "n/a" if e is None else f"${sr1(e['mean'])}$ [${sr1(e['lower'])}, {sr1(e['upper'])}$]"


def opt(x, places="0.1", signed=False):
    return "n/a" if x is None else f"${(sr1 if signed else r1)(x, places)}$"


def fmt_p(p):
    """The registered one-sided Wilcoxon p, as the readout prints it."""
    return f"{p:.2g}" if p >= 0.001 else f"{p:.1e}".replace("e-0", "e-").replace("e-", "\\times 10^{-") + "}"


def tabular(spec, head, body):
    return ("\\begin{tabular}{" + spec + "}\n  \\toprule\n  " + head + " \\\\\n  \\midrule\n" +
            "\n".join(body) + "\n  \\bottomrule\n\\end{tabular}\n")


def stats_table(t3, log):
    body, last = [], None
    for (fam, ds, p), r in t3.items():
        if last is not None and fam != last:
            body.append("  \\midrule")
        last = fam
        line = (f"  {FAM_TEX[fam]} & {ds} & {PROT_TEX[p]} & {r['runs']} & ${r1(r['L10'])}$ & ${r1(r['LAST'])}$ & "
                f"${r1(r['MAX'])}$ & {iv(r['LAST-L10'])} & {iv(r['MAX-L10'])} \\\\")
        body.append(line)
        log(f"  {fam:9s} {ds:15s} {p:8s} runs {r['runs']:4d}  L10 {r['L10']:6.2f}  LAST {r['LAST']:6.2f}  "
            f"MAX {r['MAX']:6.2f}  LAST-L10 {r['LAST-L10']}  MAX-L10 {r['MAX-L10']}")
    return tabular("@{}l l l r r r r l l@{}",
                   "Reward & Dataset & Protocol & Runs & L10 & LAST & MAX & LAST $-$ L10 [95\\%] & MAX $-$ L10 [95\\%]",
                   body)


def noise_table(t4, log):
    body, last = [], None
    for (fam, ds, p), s in t4.items():
        if last is not None and fam != last:
            body.append("  \\midrule")
        last = fam
        body.append(f"  {FAM_TEX[fam]} & {ds} & {PROT_TEX[p]} & {s['runs']} & "
                    f"${sr1(s['drift_median'])}$ [${sr1(s['drift_q1'])}, {sr1(s['drift_q3'])}$] & "
                    f"${r1(100 * s['drift_big'], '1')}\\%$ & {opt(s['slope_median'], '0.01', True)} & "
                    f"${sr1(s['l10_minus_last'])}$ & {opt(s['var_ratio_median'], '0.01')} & "
                    f"{opt(s['rho1'], '0.01', True)} & {opt(s['sd_ratio_median'], '0.01')} \\\\")
        log(f"  {fam:9s} {ds:15s} {p:8s} " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                          for k, v in s.items()}))
    return tabular("@{}l l l r l r r r r r r@{}",
                   "Reward & Dataset & Protocol & Runs & Drift, median [IQR] & $|$drift$|>5$ & Slope & "
                   "L10 $-$ LAST & Var.\\ ratio & $\\rho_1$ & SD(LAST)/SD(L10)", body)


def rq1_table(t5, log):
    body, last = [], None
    for (study, ladder, fam), by in sorted(t5.items()):
        if last is not None and (study, ladder) != last:
            body.append("  \\midrule")
        last = (study, ladder)
        for stat in STATS:
            s = by.get(stat, {})
            if s.get("status") != "READ" or "b" not in s:
                body.append(f"  {'Study 1' if study == 'study1' else 'Replication'} & {ladder} & {FAM_TEX[fam]} & "
                            f"{stat} & \\multicolumn{{7}}{{l}}{{not read}} \\\\")
                continue
            a, b = s["a"], s["b"]
            body.append(f"  {'Study 1' if study == 'study1' else 'Replication'} & {ladder} & {FAM_TEX[fam]} & {stat} & "
                        f"{iv(a)} & ${fmt_p(a['p'])}$ & {iv(b)} & ${fmt_p(b['p'])}$ & "
                        f"${r1(b['width'])}$ & {opt(b['z'], '0.01', True)} & {s['verdict']} \\\\")
            log(f"  {study:6s} {ladder:8s} {fam:9s} {stat:4s}  (a) {a['mean']:+.2f} [{a['lower']:+.2f},{a['upper']:+.2f}] "
                f"p {a['p']:.4g} w {a['width']:.2f} Δ/σ {a['z']:+.2f}   (b) p {b['p']:.4g} {b['mean']:+.2f} [{b['lower']:+.2f},{b['upper']:+.2f}] "
                f"w {b['width']:.2f} Δ/σ {b['z']:+.2f} P1 {b['p_one']:.2f}   {s['verdict_full']}")
    return tabular("@{}l l l l l r l r r r l@{}",
                   "Study & Ladder & Family & Statistic & (a) slope [95\\%] & $p$ & (b) slope diff.\\ [95\\%] & $p$ & "
                   "(b) width & (b) $\\Delta/\\sigma$ & Verdict", body)


SHORT_DS = {"medium-play": "m-play", "medium-diverse": "m-div", "large-play": "l-play", "large-diverse": "l-div"}
SHORT_PROT = {"with": "with", "without": "without"}


def _blocks(items, key):
    """Rows grouped under a \\multicolumn heading whenever key(item) changes."""
    last = object()
    for it in items:
        k = key(it)
        yield (k if k != last else None), it
        last = k


def stats_table_icml(t3, ncol=8):
    body = []
    for head, ((fam, ds, p), r) in _blocks(t3.items(), lambda kv: kv[0][0]):
        if head is not None:
            if body:
                body.append("  \\midrule")
            body.append(f"  \\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{FAM_TEX[head]}}}}} \\\\")
        body.append(f"  {SHORT_DS[ds]} & {SHORT_PROT[p]} & {r['runs']} & ${r1(r['L10'])}$ & ${r1(r['LAST'])}$ & "
                    f"${r1(r['MAX'])}$ & {iv(r['LAST-L10'])} & {iv(r['MAX-L10'])} \\\\")
    return tabular("@{}l l r r r r l l@{}",
                   "Dataset & Terminals & Runs & L10 & LAST & MAX & LAST $-$ L10 [95\\%] & MAX $-$ L10 [95\\%]", body)


def noise_table_icml(t4, ncol=10):
    body = []
    for head, ((fam, ds, p), s) in _blocks(t4.items(), lambda kv: kv[0][0]):
        if head is not None:
            if body:
                body.append("  \\midrule")
            body.append(f"  \\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{FAM_TEX[head]}}}}} \\\\")
        body.append(f"  {SHORT_DS[ds]} & {SHORT_PROT[p]} & {s['runs']} & "
                    f"${sr1(s['drift_median'])}$ {{\\footnotesize [${sr1(s['drift_q1'])}, {sr1(s['drift_q3'])}$]}} & "
                    f"${r1(100 * s['drift_big'], '1')}\\%$ & {opt(s['slope_median'], '0.01', True)} & "
                    f"${sr1(s['l10_minus_last'])}$ & {opt(s['var_ratio_median'], '0.01')} & "
                    f"{opt(s['rho1'], '0.01', True)} & {opt(s['sd_ratio_median'], '0.01')} \\\\")
    return tabular("@{}l l r l r r r r r r@{}",
                   "Dataset & Term. & Runs & Drift [IQR] & $|d|{>}5$ & Slope & L10$-$LAST & Var.\\ r. & $\\rho_1$ & SD r.", body)


def rq1_table_icml(t5, ncol=8):
    body = []
    order = {"study1": 0, "repl": 1, "sparsity": 0, "noise": 1}
    items = sorted(t5.items(), key=lambda kv: (order[kv[0][0]], order[kv[0][1]], FAMS.index(kv[0][2])))
    for head, ((study, ladder, fam), by) in _blocks(items, lambda kv: kv[0][:2]):
        if head is not None:
            if body:
                body.append("  \\midrule")
            title = f"{'Original' if head[0] == 'study1' else 'Replication'}, {'sparsity' if head[1] == 'sparsity' else 'label noise'}"
            body.append(f"  \\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for i, stat in enumerate(STATS):
            sm = by.get(stat, {})
            lab = FAM_TEX[fam] if i == 0 else ""
            if sm.get("status") != "READ" or "b" not in sm:
                body.append(f"  {lab} & {stat} & \\multicolumn{{6}}{{l}}{{not read}} \\\\")
                continue
            a, b = sm["a"], sm["b"]
            vf = sm["verdict_full"]
            tags = [t for t in ("(a)", "(b)", "(c)") if t in vf] if not vf.startswith("SENSITIVE") else []
            short = "flagged" if vf.startswith("FLAGGED") else ("S" if not tags else ", ".join(tags))
            body.append(f"  {lab} & {stat} & {iv(a)} & ${fmt_p(a['p'])}$ & {iv(b)} & ${fmt_p(b['p'])}$ & "
                        f"{opt(b['z'], '0.01', True)} & {short} \\\\")
    return tabular("@{}l l l r l r r l@{}",
                   "Family & Stat. & (a) slope [95\\%] & $p$ & (b) slope diff.\\ [95\\%] & $p$ & (b) $\\Delta/\\sigma$ & Verdict",
                   body)


def ptarm_table(cells, log):
    body = []
    for fam in FAMS:
        cs = [c for c in cells if c["arm"] == "levR" and c["reward"] == fam]
        if not cs:
            continue
        m = stat_matrix(cs[0])
        e1, e2 = paired_interval([m["LAST"] - m["L10"]]), paired_interval([m["MAX"] - m["L10"]])
        body.append(f"  {FAM_TEX[fam]} & {cs[0]['dataset']} & ${r1(m['L10'].mean())}$ & ${r1(m['LAST'].mean())}$ & "
                    f"${r1(m['MAX'].mean())}$ & {iv(e1)} & {iv(e2)} \\\\")
        log(f"  R {fam:9s} {cs[0]['dataset']}  L10 {m['L10'].mean():.2f}  LAST {m['LAST'].mean():.2f}  "
            f"MAX {m['MAX'].mean():.2f}  LAST-L10 {e1}  MAX-L10 {e2}")
    return tabular("@{}l l r r r l l@{}",
                   "Family & Dataset & L10 & LAST & MAX & LAST $-$ L10 [95\\%] & MAX $-$ L10 [95\\%]", body)


def fmt_num(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def sentences(t4_all, t5, cells):
    """The plain sentences §14.221 asks for, one per item 4a-4e."""
    s = t4_all
    out = {
        "4a": (f"Over the last ten evaluations, scores drifted by a median of {sr1(s['drift_median'])} points "
               f"(second half minus first half; IQR {sr1(s['drift_q1'])} to {sr1(s['drift_q3'])}); "
               f"{r1(100 * s['drift_big'], '1')}% of runs moved by more than {DRIFT_BIG:g} points, and the "
               f"last-ten mean sat on average {sr1(s['l10_minus_last'])} points from the final evaluation."),
        "4b": (f"The variance of a run's last ten evaluations was a median of {r1(s['var_ratio_median'], '0.01')} "
               f"times the variance that sampling 100 episodes alone would give; " +
               ("so the evaluation-to-evaluation noise is essentially episode sampling, which the final evaluation "
                "carries from 100 episodes and the last-ten mean averages over 1,000."
                if 0.8 <= s["var_ratio_median"] <= 1.25 else
                "so beyond episode sampling the policy itself varies from checkpoint to checkpoint; the final "
                "evaluation carries that variation in full and the last-ten mean averages it."
                if s["var_ratio_median"] > 1.25 else
                "successive evaluations vary less than episode sampling alone would predict.")),
        "4c": (f"Successive evaluations had a pooled lag-1 autocorrelation of {sr1(s['rho1'], '0.01')}, " +
               ("so the last ten evaluations are effectively independent: the last-ten mean averages about ten "
                "checkpoints' worth of evaluation noise." if abs(s["rho1"]) < 0.1 else
                f"so the last ten evaluations are worth about {r1(s['n_eff'], '0.1')} independent checkpoints.")),
        "4d": (f"Across seeds, the final evaluation's standard deviation was a median of "
               f"{r1(s['sd_ratio_median'], '0.01')} times the last-ten mean's ({s['sd_ratio_n']} conditions)."),
    }
    changed = []
    for (study, ladder, fam), by in sorted(t5.items()):
        base = (by.get("L10") or {}).get("verdict")
        for stat in ("LAST", "MAX"):
            v = (by.get(stat) or {}).get("verdict")
            if base and v and v != base:
                moved = [f"({x}) p {fmt_num(by['L10'][x]['p'])} under L10, {fmt_num(by[stat][x]['p'])} under {stat}"
                         for x in ("a", "b") if x in by["L10"] and x in by[stat]
                         and by["L10"][x]["rejects"] != by[stat][x]["rejects"]]
                changed.append(f"{fam} on the {'replication' if study == 'repl' else 'Study 1'} {ladder} ladder "
                               f"({base} under L10, {v} under {stat}: " + "; ".join(moved) + ")")
    widths = [(by["LAST"]["b"]["width"] / by["L10"]["b"]["width"]) for by in t5.values()
              if all((by.get(k) or {}).get("b") for k in ("L10", "LAST")) and by["L10"]["b"]["width"] > 0]
    w = f"a median of {r1(float(np.median(widths)), '0.01')} times as wide" if widths else "n/a"
    out["4e"] = ((f"Scored by the final evaluation, the registered comparison (b)'s 95% interval was {w} as under "
                  f"the last-ten mean; ") +
                 ("no family's verdict would change under the final evaluation or the maximum." if not changed else
                  "verdicts would change for " + "; ".join(changed) + "."))
    return out


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=SNAPSHOT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--target", choices=("proposal", "icml"), default="proposal",
                    help="icml (§14.242 item 7): the paper's units (noise slopes per 10%% flipped), to the ICML folders")
    ap.add_argument("--selftest", action="store_true")
    hold.parse()
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    icml = a.target == "icml"
    if icml and a.out == OUT:
        a.out = OUT_ICML
    snap = json.load(open(a.snapshot))
    m = snap["meta"]
    print(f"snapshot {os.path.relpath(a.snapshot)}: extracted {m['extracted_utc']} from {m['wandb']}, "
          f"iqlpref {m['iqlpref']['commit'][:7]}{' (dirty)' if m['iqlpref']['dirty'] else ''}; "
          f"{m['n_cells']} cells, {m['n_runs']} runs")
    conds, skipped = rebuild(snap)
    read = registered_read()
    cells = usable(conds, read)
    gated_n = sum(1 for c in conds if c["ready"] and gated(c, read))
    print(f"\n{len(cells)} usable cells ({sum(len(c['runs']) for c in cells)} runs); {gated_n} withheld by §14.5's "
          f"gate; {sum(not c['ready'] for c in conds)} not ready")
    for c in conds:
        if not c["ready"]:
            print(f"  not ready: {c['group']} {c['key']} sweep {c['sweep']}: {'; '.join(c['why'])}")
    print(f"runs without {EVAL_POINTS} evaluations or not finished (skipped): {len(skipped)}")
    for x in skipped:
        print(f"  run {x[0]}  sweep {x[1]}  seed {x[2]}  {x[3]} evaluations  {x[4]}")
    out, log = {}, print
    print("\nITEM 3 -- tab_scoring_stats.tex")
    t3 = item3(cells)
    out["tab_scoring_stats.tex"] = stats_table(t3, log)
    print("\nITEMS 4a-4d -- tab_scoring_noise.tex")
    t4, rows, t4_all = item4(cells)
    out["tab_scoring_noise.tex"] = noise_table(t4, log)
    print("  pooled:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t4_all.items()}))
    print("\nITEM 4e -- tab_scoring_rq1.tex")
    t5 = readings(snap, conds, read)
    if icml:
        t5 = icml_units(t5)
    out["tab_scoring_rq1.tex"] = rq1_table(t5, log)
    if icml:
        out["tab_scoring_stats.tex"] = stats_table_icml(t3)
        out["tab_scoring_noise.tex"] = noise_table_icml(t4)
        out["tab_scoring_rq1.tex"] = rq1_table_icml(t5)
        out["tab_scoring_rq1.tex"] = out["tab_scoring_rq1.tex"].replace(
            "\\end{tabular}", "  \\multicolumn{8}{@{}l}{\\footnotesize Slopes in points per halving of the training pairs "
            "(sparsity) and per 10\\% of labels flipped (noise).} \\\\\n\\end{tabular}")
    print("\nITEM 2 -- tab_scoring_ptarm.tex (the PT-pipeline reference arm R, medium-diverse)")
    out["tab_scoring_ptarm.tex"] = ptarm_table(cells, log)
    print("\nSENTENCES")
    for k, s in sentences(t4_all, t5, cells).items():
        print(f"  {k}. {s}")
    stamp = (f"% generated by results/paper/render_scoring.py from snapshot_scoring.json "
             f"(extracted {m['extracted_utc']}, iqlpref {m['iqlpref']['commit'][:7]}); handoff §14.221\n")
    if icml:
        stamp = stamp.replace("handoff §14.221", "handoff §14.221; ICML target, §14.242 item 7")
    os.makedirs(a.out, exist_ok=True)
    for name, body in out.items():
        open(os.path.join(a.out, name), "w").write(stamp + body)
    if icml:
        import icml_style as IS
        if not a.no_copy:
            os.makedirs(COPY_ICML, exist_ok=True)
            for name in out:
                shutil.copy(os.path.join(a.out, name), os.path.join(COPY_ICML, name))
        for name, body in out.items():
            w = IS.tabular_width(body)
            lim = IS.TEXT_W * 72.27
            print(f"  {name}: {w:.2f} pt under \\small; full width {lim:.2f} pt: " + ("fits" if w <= lim else f"TOO WIDE by {w - lim:.2f} pt"))
        print(f"\nwrote {', '.join(out)} to {a.out}" + ("" if a.no_copy else f" (copy in {COPY_ICML})"))
        return 0
    if not a.no_copy:
        os.makedirs(COPY, exist_ok=True)
        for name in out:
            shutil.copy(os.path.join(a.out, name), os.path.join(COPY, name))
        with open(os.path.join(COPY, "scoring_conditions.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"\nwrote {', '.join(out)} to {a.out}" + ("" if a.no_copy else f" (copy and scoring_conditions.csv in {COPY})"))
    return 0


# --------------------------------------------------------------------------
def selftest():
    hold.INCLUDE = False
    # labels for every collector shape
    assert labels("anchor", ("antmaze-medium-play-v2", "PT")) == \
        {"study": "study1", "reward": "PT", "dataset": "medium-play", "level": "full", "arm": "anchor"}
    assert labels("ctrl", ("medium-diverse", "levR_ENS_MEAN"))["arm"] == "levR"
    assert labels("ctrl", ("medium-diverse", "levR_ENS_MEAN"))["reward"] == "ENS_MEAN"
    assert labels("ctrl", ("large-play", "atwin_heuristic"))["reward"] == "motion"
    assert labels("ctrl", ("large-play", "trivial_mean_noterm")) == \
        {"study": "study1", "reward": "mean", "dataset": "large-play", "level": "full", "arm": "trivial_noterm"}
    assert labels("ctrl", ("large-play", "rerun_task_reward"))["reward"] == "task_reward"
    assert labels("cand_noise", ("large-play", "NMR", "n03"))["level"] == "n03"
    assert labels("rescale_sensitivity", ("medium-play", "MR", "n01o"))["arm"] == "rescale"
    assert labels("normtest", ("ens_mean", "large_play", "cand", 2)) == \
        {"study": "normtest", "reward": "ENS_MEAN", "dataset": "large-play", "level": "idx2", "arm": "cand"}
    assert labels("normtest_zero", ("medium_play", "std"))["reward"] == "zero"
    assert labels("repl", ("repl_sweeps/cand_n045_antmaze_large_diverse_ens_mean",)) == \
        {"study": "repl", "reward": "ENS_MEAN", "dataset": "large-diverse", "level": "n045", "arm": "cand"}
    assert labels("repl", ("repl_sweeps/cand_full_antmaze_medium_play_task",))["reward"] == "task_reward"
    assert labels("repl", ("repl_sweeps/cand_zero_antmaze_medium_play",))["reward"] == "zero"
    assert labels("timeonly", ("antmaze-medium-play-v2", "PT_TIMEONLY")) is None
    # per-run quantities on a known tail
    tail = [0.50, 0.52, 0.48, 0.50, 0.50, 0.60, 0.62, 0.58, 0.60, 0.60]
    q = run_noise({"tail": tail})
    assert abs(q["drift"] - 10.0) < 1e-9 and q["slope"] > 0 and abs(q["l10_minus_last"] - (-5.0)) < 1e-9
    p = np.mean(tail)
    assert abs(q["var_ratio"] - (np.std(100 * np.array(tail), ddof=1) ** 2) / (p * (1 - p) / 100 * 1e4)) < 1e-9
    assert run_noise({"tail": [0.0] * 10})["var_ratio"] is None
    st = run_stats({"tail": tail, "max": 0.7})
    assert abs(st["L10"] - 0.55) < 1e-12 and st["LAST"] == 0.60 and st["MAX"] == 0.7
    # a synthetic snapshot: rebuild, readiness, gate, item 3, item 4
    rng = np.random.default_rng(3)

    def runs_for(sweep, seeds, prot, level=0.5, n=200):
        out = []
        for s in seeds:
            t = np.clip(np.round(level + rng.normal(0, 0.05, 10), 2), 0, 1)
            out.append({"run": f"{sweep}-{s}", "sweep": sweep, "seed": s, "state": "finished",
                        "drop_terminals": prot, "n_points": n, "tail": [float(x) for x in t],
                        "max": float(min(1.0, t.max() + 0.1)), "argmax": 150})
        return out
    cells = [{"group": "anchor", "key": ["antmaze-medium-play-v2", "PT"], "sweep": "a", "audit": [], "incomplete": []},
             {"group": "std_sparsity", "key": ["medium-play", "PT", "r16"], "sweep": "b", "audit": [], "incomplete": []},
             {"group": "repl", "key": ["repl_sweeps/cand_n03_antmaze_medium_play_pt"], "name":
              "repl_sweeps/cand_n03_antmaze_medium_play_pt", "sweep": "c", "audit": [], "incomplete": []},
             {"group": "ctrl", "key": ["medium-play", "noterm_BNN_CVAR"], "sweep": "d", "audit": [], "incomplete": []},
             {"group": "std_noise", "key": ["medium-play", "PT", "n01"], "sweep": "e", "audit": [], "incomplete": []}]
    runs = (runs_for("a", range(1, 11), False) + runs_for("b", range(1, 11), False) +
            runs_for("c", range(101, 111), True) + runs_for("d", range(1, 11), True) +
            runs_for("e", range(1, 10), False) + runs_for("e", [10], False, n=150))
    conds, skipped = rebuild({"cells": cells, "runs": runs})
    assert len(conds) == 4 and [x[0] for x in skipped] == ["e-10"]                 # BNN dropped; short run listed
    e = next(c for c in conds if c["sweep"] == "e")
    assert not e["ready"] and "9 runs" in e["why"][0]
    read = {("study1", "sparsity"): {"PT"}, ("study1", "noise"): {"PT"}, ("repl", "sparsity"): {"PT"},
            ("repl", "noise"): {"NMR"}}
    c = next(c for c in conds if c["sweep"] == "c")
    assert c["protocol"] == "without" and gated(c, read)                           # PT's replication noise: unread
    read[("repl", "noise")].add("PT")
    assert not gated(c, read)
    ok = usable(conds, read)
    assert sorted(x["sweep"] for x in ok) == ["a", "b", "c"]
    t3 = item3(ok)
    r = t3[("PT", "medium-play", "with")]
    assert r["cells"] == 2 and r["runs"] == 20
    ms = [stat_matrix(x) for x in ok if x["protocol"] == "with"]
    want = np.mean(np.concatenate([m["LAST"] - m["L10"] for m in ms]))
    assert abs(r["LAST-L10"]["mean"] - want) < 1e-9 and r["LAST-L10"]["lower"] <= want <= r["LAST-L10"]["upper"]
    assert r["MAX-L10"]["lower"] > 0                                               # MAX >= every evaluation
    t4, rows, allq = item4(ok)
    assert t4[("PT", "medium-play", "with")]["runs"] == 20 and len(rows) == 3 and allq["runs"] == 30
    sp = cond_spread(ok[0])
    assert abs(sp["ratio_last"] - sp["sd_LAST"] / sp["sd_L10"]) < 1e-12
    # effect sizes
    ef = effect([0.01, 0.02, 0.03])
    assert abs(ef["delta"] - 2.0) < 1e-9 and abs(ef["z"] - 2.0) < 1e-9 and abs(ef["p_one"] - 0.97725) < 1e-4
    # the tables render
    assert "\\toprule" in stats_table(t3, lambda s: None) and "\\bottomrule" in noise_table(t4, lambda s: None)
    # gate_cand keeps the full level and read families only
    gc = gate_cand({("medium-play", "PT", "r16"): 1, ("medium-play", "MR", "r16"): 2,
                    ("medium-play", "MR", X.FULL): 3}, {"PT"})
    assert gc == {("medium-play", "PT", "r16"): 1, ("medium-play", "MR", "r16"): None, ("medium-play", "MR", X.FULL): 3}
    # formatting rounds half up
    assert r1(46.95) == "47.0" and sr1(-0.04) == "-0.0" and r1(0.125, "0.01") == "0.13"
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

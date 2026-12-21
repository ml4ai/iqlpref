#!/usr/bin/env python
"""render_terminals_study1.py -- Study 1's WITH-terminals slopes beside the replication's (gp_reward-priors HANDOFF
§14.250 item 1; built §14.252).  DESCRIPTIVE: no test, no registered reading changes.  Never touches W&B.

From the committed snapshot_scoring.json (L10, the registered score), it reruns both studies' registered readings with
rq1_readout's own code (render_scoring.raw_readings) and takes each unit's with-terminals degradation slope (S_std,
which every reading computes).  Per family and ladder:
  Study 1      pooled over its four datasets (all four usable in Study 1) and over the replication's three usable ones,
               exact stratified 95% intervals; per dataset, exact 10-seed intervals; each cell's with-terminals
               normalization index beside it (phase2_winners.json, §14.243)
  replication  pooled over its three usable datasets, and per dataset (rule N: index 0 everywhere)
  difference   replication - Study 1, on the SAME datasets (the replication's three, or one), as a difference of two
               independent means: the two studies' units are different seeds and models, so nothing is paired.  Its
               95% interval is exact: the two stratified bootstrap distributions of the sum are enumerated on a
               lattice and convolved (one negated), the same enumeration as §14.5's intervals.
Units: points per halving of the training pairs (sparsity), points per 10% of labels flipped (noise).
Asserted: each study's pooled with-terminals slope equals its registered (a) minus (b), as the pooled means are linear.

    tab_terminals_study1.tex  to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/

    python results/paper/render_terminals_study1.py [--out DIR] [--no-copy]
    python results/paper/render_terminals_study1.py --selftest
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.path.dirname(RESULTS)
sys.path.insert(0, HERE)
sys.path.insert(0, RESULTS)
sys.path.insert(0, ROOT)

import icml_style as I                                     # noqa: E402

SNAPSHOT = os.path.join(HERE, "snapshot_scoring.json")
OUT = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY = os.path.join(HERE, "out", "icml")
FAMS = ("MR", "PT", "NMR", "ENS_MEAN")
FAM_TEX = {"MR": "MR", "PT": "PT", "NMR": "NMR", "ENS_MEAN": "Ensemble mean"}
ANCHOR = {"MR": "mr_sweeps/sweep_antmaze_{v}", "PT": "pt_sweeps/sweep_antmaze_{v}", "NMR": "nmr_sweeps/sweep_antmaze_{v}",
          "ENS_MEAN": "ensemble_sweeps/sweep_antmaze_{v}_mean"}
SHORT = {"medium-play": "m-play", "medium-diverse": "m-div", "large-play": "l-play", "large-diverse": "l-div"}
DELTA = 1e-5                                               # the lattice for the difference's exact interval


def sum_pmf(groups, delta):
    """(offset, pmf) of the sum over groups of each group's resampled sum, on the lattice delta."""
    import exp_readout as X
    off, pmf = 0, np.array([1.0])
    for g in groups:
        lo, p, _ = X.group_pmf(g, delta)
        off += lo
        pmf = X._convolve(pmf, p) if pmf.size > 1 else p * pmf[0]
    return off, pmf


def diff_interval(groups_r, groups_s, delta=DELTA, coverage=0.95):
    """Exact bootstrap interval of mean(R) - mean(S), each the pooled mean of equal-size groups, R and S independent."""
    import exp_readout as X
    n_r = sum(len(g) for g in groups_r)
    n_s = sum(len(g) for g in groups_s)
    assert n_r == n_s, "the difference is taken on the same datasets, so the same number of units"
    o_r, p_r = sum_pmf(groups_r, delta)
    o_s, p_s = sum_pmf(groups_s, delta)
    p = X._convolve(p_r, p_s[::-1])
    off = o_r - (o_s + p_s.size - 1)
    vals = (off + np.arange(p.size)) * delta / n_r
    cum = np.cumsum(p) / p.sum()
    lo = float(vals[np.searchsorted(cum, (1 - coverage) / 2 - 1e-10)])
    hi = float(vals[np.searchsorted(cum, 1 - (1 - coverage) / 2 - 1e-10)])
    mean = float(np.mean([u for g in groups_r for u in g]) - np.mean([u for g in groups_s for u in g]))
    return {"mean": mean, "lower": lo, "upper": hi}


def pooled(units, vs):
    import rq1_readout as Q
    e = Q.pooled_test({v: units[v]["S_std"] for v in vs})["e"]
    return {"mean": e["mean"], "lower": e["lower"], "upper": e["upper"]}


def per(units, v):
    import eval_readout as R
    bs = R.exact_bootstrap(units[v]["S_std"])
    return {"mean": float(np.mean(units[v]["S_std"])), "lower": bs["lower"], "upper": bs["upper"]}


def compute(snap):
    import render_scoring as RSC
    import rq1_readout as Q
    conds, _ = RSC.rebuild(snap)
    raw = RSC.raw_readings(snap, conds, RSC.registered_read(), "L10")
    out = {}
    for ladder in ("sparsity", "noise"):
        s1, _ = raw[("study1", ladder)]
        rp, _ = raw[("repl", ladder)]
        for fam in FAMS:
            us, ur = s1[fam]["units"], rp[fam]["units"]
            use_s, use_r = s1[fam]["usable"], rp[fam]["usable"]
            row = {"s1_all": pooled(us, use_s), "s1_usable": pooled(us, use_r), "repl": pooled(ur, use_r),
                   "diff": diff_interval([ur[v]["S_std"] for v in use_r], [us[v]["S_std"] for v in use_r]),
                   "datasets": {}, "use_s": use_s, "use_r": use_r}
            for v in Q.VARIANTS:
                row["datasets"][v] = {"s1": per(us, v), "repl": per(ur, v),
                                      "diff": diff_interval([ur[v]["S_std"]], [us[v]["S_std"]]),
                                      "index": snap["winners"][ANCHOR[fam].format(v=v.replace("-", "_"))]}
            # each study's pooled with-terminals slope equals its registered (a) - (b) (pooled means are linear)
            for r, key, use in ((s1[fam], "s1_all", use_s), (rp[fam], "repl", use_r)):
                want = r["a"]["e"]["mean"] - r["b"]["e"]["mean"]
                assert abs(row[key]["mean"] - want) < 1e-9, (ladder, fam, key, row[key]["mean"], want)
            out[(ladder, fam)] = row
    return out


def pts(e, ladder):
    return {k: I.slope_points(e[k], ladder) for k in ("mean", "lower", "upper")}


def f1(x):
    return f"{x:+.1f}".replace("-", "$-$")


def iv(e):
    return f"{f1(e['mean'])} {{\\footnotesize [{f1(e['lower'])}, {f1(e['upper'])}]}}"


def table(C, log):
    import rq1_readout as Q
    rows = []
    for ladder in ("sparsity", "noise"):
        if rows:
            rows.append("  \\midrule")
        unit = "points per halving" if ladder == "sparsity" else "points per 10\\% flipped"
        rows.append(f"  \\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{'Sparsity' if ladder == 'sparsity' else 'Label noise'}}} ({unit})}} \\\\")
        for fam in FAMS:
            r = C[(ladder, fam)]
            P = lambda e: pts(e, ladder)
            rows.append(f"  {FAM_TEX[fam]} & pooled, all four & & {iv(P(r['s1_all']))} & & \\\\")
            rows.append(f"  & pooled, usable three & & {iv(P(r['s1_usable']))} & {iv(P(r['repl']))} & {iv(P(r['diff']))} \\\\")
            for v in Q.VARIANTS:
                d = r["datasets"][v]
                ex = "" if v in r["use_r"] else "$^\\dagger$"
                rows.append(f"  & {SHORT[v]}{ex} & {d['index']} & {iv(P(d['s1']))} & {iv(P(d['repl']))} & {iv(P(d['diff']))} \\\\")
            log(f"  {ladder:8s} {fam:9s} S1 all {_t(P(r['s1_all']))}  S1 usable {_t(P(r['s1_usable']))}  repl {_t(P(r['repl']))}  "
                f"repl-S1 {_t(P(r['diff']))}")
    return ("\\begin{tabular}{@{}l l c l l l@{}}\n  \\toprule\n  Family & Datasets & Index & Original, with terminals & "
            "Replication, with terminals & Replication $-$ original \\\\\n  \\midrule\n" + "\n".join(rows) +
            "\n  \\bottomrule\n"
            "  \\multicolumn{6}{@{}l}{\\footnotesize Degradation slopes with terminals (positive = the score falls).} \\\\\n"
            "  \\multicolumn{6}{@{}l}{\\footnotesize Index: the original study's with-terminals normalization index; "
            "the replication uses index 0 throughout.} \\\\\n"
            "  \\multicolumn{6}{@{}l}{\\footnotesize The difference is on the same datasets, unpaired "
            "(different seeds and models), with an exact 95\\% interval.} \\\\\n"
            "  \\multicolumn{6}{@{}l}{\\footnotesize $^\\dagger$ excluded from the replication's pooled values by its usability "
            "check.} \\\\\n\\end{tabular}\n")


def _t(e):
    return f"{e['mean']:+.1f} [{e['lower']:+.1f}, {e['upper']:+.1f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    snap = json.load(open(SNAPSHOT))
    C = compute(snap)
    print("asserted: each study's pooled with-terminals slope = its registered (a) - (b)")
    body = table(C, print)
    m = snap["meta"]
    head = (f"% Generated by iqlpref results/paper/render_terminals_study1.py from snapshot_scoring.json (extracted "
            f"{m['extracted_utc']}, iqlpref {m['iqlpref']['commit'][:7]}). Do not edit by hand.\n")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "tab_terminals_study1.tex"), "w").write(head + body)
    if not a.no_copy:
        os.makedirs(COPY, exist_ok=True)
        shutil.copy2(os.path.join(a.out, "tab_terminals_study1.tex"), os.path.join(COPY, "tab_terminals_study1.tex"))
    w = I.tabular_width(body)
    print(f"  tab_terminals_study1.tex: {w:.2f} pt under \\small; full width {I.TEXT_W * 72.27:.2f}: "
          + ("fits" if w <= I.TEXT_W * 72.27 else "TOO WIDE"))
    return 0


def selftest():
    import eval_readout as R
    rng = np.random.default_rng(2)
    a = [list(np.round(rng.normal(0.05, 0.02, 10), 4)) for _ in range(3)]
    b = [list(np.round(rng.normal(0.02, 0.02, 10), 4)) for _ in range(3)]
    d = diff_interval(a, b)
    assert abs(d["mean"] - (np.mean(a) - np.mean(b))) < 1e-12 and d["lower"] < d["mean"] < d["upper"]
    # one group each: against a brute-force Monte Carlo of the two independent bootstraps
    x, y = np.array(a[0]), np.array(b[0])
    mc = [rng.choice(x, 10).mean() - rng.choice(y, 10).mean() for _ in range(40000)]
    e = diff_interval([list(x)], [list(y)])
    lo, hi = np.percentile(mc, [2.5, 97.5])
    assert abs(e["lower"] - lo) < 0.002 and abs(e["upper"] - hi) < 0.002, (e, lo, hi)
    # identical samples: the interval is symmetric about 0
    s = diff_interval([list(x)], [list(x)])
    assert abs(s["mean"]) < 1e-12 and abs(s["lower"] + s["upper"]) < 2e-5
    assert R.exact_bootstrap(list(x))["lower"] < x.mean()
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

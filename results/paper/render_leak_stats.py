#!/usr/bin/env python
"""render_leak_stats.py -- do the leak controls depend on the scoring statistic?  (gp_reward-priors HANDOFF §14.255
item 6; built §14.256).  DESCRIPTIVE.  Never touches W&B: the committed snapshot_scoring.json, whose runs keep their
last ten evaluations and their maximum.

Table 1(b)'s leak control -- the movement heuristic and MR on large-diverse WITHOUT terminals, as run (the leaking
index: 7 and 6) against leak-free (the same index, return ranges cut every 1,000 steps) -- under the last-ten mean
(L10, the pre-specified statistic), the final evaluation (LAST) and the maximum (MAX).  Paired by seed (the same seeds
1-10 in both cells), exact 95% bootstrap intervals (eval_readout.exact_bootstrap).  Beside it, the heuristic's own
seeds 1-10 cells on every dataset (with terminals at its fixed index 3; without, at its grid winner) under each
statistic.  Asserted: the L10 rows reproduce §14.86's published leak-control numbers.

    tab_app_leak_stats.tex  to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/

    python results/paper/render_leak_stats.py [--out DIR] [--no-copy]
    python results/paper/render_leak_stats.py --selftest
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
STATS = ("L10", "LAST", "MAX")
VARIANTS = ("medium-play", "medium-diverse", "large-play", "large-diverse")
SHORT = {"medium-play": "m-play", "medium-diverse": "m-div", "large-play": "l-play", "large-diverse": "l-div"}
LEAK = (("Motion", "atwin_heuristic", "leakfree_heuristic"), ("MR", "rerun_MR", "leakfree_MR"))
# §14.86's published leak control (L10, large-diverse): as run, leak-free (mean), and the difference with its interval
PUBLISHED = {"Motion": (0.134, 0.001, 0.133, 0.109, 0.155), "MR": (0.114, 0.024, 0.089, 0.062, 0.116)}


def seeds_by_stat(cell_runs):
    """{stat: {seed: value}} for one cell, from its runs' last ten evaluations and maximum."""
    out = {s: {} for s in STATS}
    for seed, r in cell_runs.items():
        t = np.asarray(r["tail"], dtype=float)
        out["L10"][seed], out["LAST"][seed], out["MAX"][seed] = float(t.mean()), float(t[-1]), float(r["max"])
    return out


def contrast(a, b):
    """mean(a), mean(b), and a - b paired by seed with its exact 95% interval, all in points."""
    import eval_readout as R
    seeds = sorted(set(a) & set(b))
    assert len(seeds) == 10, seeds
    d = [a[s] - b[s] for s in seeds]
    bs = R.exact_bootstrap(d)
    return {"a": I.points(np.mean([a[s] for s in seeds])), "b": I.points(np.mean([b[s] for s in seeds])),
            "d": I.points(np.mean(d)), "lo": I.points(bs["lower"]), "hi": I.points(bs["upper"])}


def compute(snap):
    import render_scoring as RSC
    conds, _ = RSC.rebuild(snap)
    cells = {c["key"]: c for c in conds if c["study"] == "study1" and c["group"] == "ctrl"}
    out = {"leak": {}, "heuristic": {}}
    for label, run_kind, lf_kind in LEAK:
        a, b = cells[("large-diverse", run_kind)], cells[("large-diverse", lf_kind)]
        assert a["ready"] and b["ready"] and a["index"] == b["index"], (label, a["why"], b["why"])
        A, B = seeds_by_stat(a["runs"]), seeds_by_stat(b["runs"])
        out["leak"][label] = {"index": a["index"], **{s: contrast(A[s], B[s]) for s in STATS}}
        p = PUBLISHED[label]
        c = out["leak"][label]["L10"]
        assert abs(c["a"] / 100 - p[0]) <= 5e-4 + 1e-9 and abs(c["b"] / 100 - p[1]) <= 5e-4 + 1e-9, (label, c, p)
        assert abs(c["d"] / 100 - p[2]) <= 5e-4 + 1e-9 and abs(c["lo"] / 100 - p[3]) <= 5e-4 + 1e-9 and abs(c["hi"] / 100 - p[4]) <= 5e-4 + 1e-9, (label, c, p)
    for v in VARIANTS:
        for arm, kind in (("with", "heuristic"), ("without", "atwin_heuristic")):
            c = cells[(v, kind)]
            S = seeds_by_stat(c["runs"])
            out["heuristic"][(v, arm)] = {"index": c["index"],
                                          **{s: (I.points(np.mean(list(S[s].values()))),
                                                 I.points(np.std(list(S[s].values()), ddof=1))) for s in STATS}}
    return out


def f1(x):
    return f"{x:+.1f}".replace("-", "$-$")


def table(C):
    rows = ["  \\multicolumn{5}{@{}l}{\\textit{The leak control: l-div, without terminals}} \\\\"]
    for label, _, _ in LEAK:
        r = C["leak"][label]
        for i, s in enumerate(STATS):
            c = r[s]
            rows.append(f"  {label + ' (' + str(r['index']) + ')' if i == 0 else ''} & {s} & {c['a']:.1f} & {c['b']:.1f} & "
                        f"{f1(c['d'])} {{\\footnotesize [{f1(c['lo'])}, {f1(c['hi'])}]}} \\\\")
    rows += ["  \\midrule", "  \\multicolumn{5}{@{}l}{\\textit{The movement heuristic, seeds 1--10 (mean $\\pm$ SD)}} \\\\",
             "  Dataset & Statistic & With terminals & Without terminals & \\\\"]
    for v in VARIANTS:
        for i, s in enumerate(STATS):
            w, o = C["heuristic"][(v, "with")], C["heuristic"][(v, "without")]
            lab = f"{SHORT[v]} ({w['index']}; {o['index']})" if i == 0 else ""
            rows.append(f"  {lab} & {s} & ${w[s][0]:.1f} \\pm {w[s][1]:.1f}$ & ${o[s][0]:.1f} \\pm {o[s][1]:.1f}$ & \\\\")
    return ("\\begin{tabular}{@{}l l r r l@{}}\n  \\toprule\n  Reward (index) & Statistic & As run & Leak-free & "
            "As run $-$ leak-free {\\footnotesize [95\\%]} \\\\\n  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n"
            "  \\multicolumn{5}{@{}l}{\\footnotesize Points. L10: the last-ten mean (pre-specified); LAST: the final evaluation; "
            "MAX: the maximum.} \\\\\n"
            "  \\multicolumn{5}{@{}l}{\\footnotesize Differences paired by seed, exact 95\\% intervals. In parentheses: the "
            "normalization index (with; without).} \\\\\n\\end{tabular}\n")


def sentence(C):
    keep = []
    for label, _, _ in LEAK:
        r = C["leak"][label]
        for s in STATS:
            keep.append(r[s]["d"] > 0 and r[s]["lo"] > 0)
    parts = "; ".join(f"{label} {', '.join(f'{s} {f1(C['leak'][label][s]['d'])} [{f1(C['leak'][label][s]['lo'])}, '
                                         f'{f1(C['leak'][label][s]['hi'])}]' for s in STATS)}".replace("$-$", "-")
                      for label, _, _ in LEAK)
    return (("Under all three statistics, both leak-control contrasts keep their sign and their interval excludes zero"
             if all(keep) else "Not every leak-control contrast keeps its sign and its interval's exclusion of zero")
            + f" (as run minus leak-free, points: {parts}).")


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
    print("asserted: the L10 rows reproduce §14.86's leak control")
    for label, _, _ in LEAK:
        for s in STATS:
            c = C["leak"][label][s]
            print(f"  {label:6s} {s:4s} as run {c['a']:5.1f}  leak-free {c['b']:5.1f}  diff {c['d']:+5.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]")
    for (v, arm), h in C["heuristic"].items():
        print(f"  heuristic {v:15s} {arm:7s} idx {h['index']}  " + "  ".join(f"{s} {h[s][0]:.1f}±{h[s][1]:.1f}" for s in STATS))
    print("SENTENCE: " + sentence(C))
    body = table(C)
    m = snap["meta"]
    head = (f"% Generated by iqlpref results/paper/render_leak_stats.py from snapshot_scoring.json (extracted "
            f"{m['extracted_utc']}, iqlpref {m['iqlpref']['commit'][:7]}). Do not edit by hand.\n")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "tab_app_leak_stats.tex"), "w").write(head + body)
    if not a.no_copy:
        os.makedirs(COPY, exist_ok=True)
        shutil.copy2(os.path.join(a.out, "tab_app_leak_stats.tex"), os.path.join(COPY, "tab_app_leak_stats.tex"))
    w = I.tabular_width(body)
    print(f"  tab_app_leak_stats.tex: {w:.2f} pt under \\small; full width {I.TEXT_W * 72.27:.2f}: "
          + ("fits" if w <= I.TEXT_W * 72.27 else "TOO WIDE"))
    return 0


def selftest():
    runs = {s: {"tail": [0.1 * s] * 9 + [0.2 * s], "max": 0.5} for s in range(1, 11)}
    S = seeds_by_stat(runs)
    assert abs(S["L10"][3] - 0.33) < 1e-12 and abs(S["LAST"][3] - 0.6) < 1e-12 and S["MAX"][3] == 0.5
    a = {s: 0.2 + 0.01 * s for s in range(1, 11)}
    b = {s: 0.01 * s for s in range(1, 11)}
    c = contrast(a, b)
    assert abs(c["d"] - 20.0) < 1e-9 and abs(c["lo"] - 20.0) < 1e-9 and abs(c["hi"] - 20.0) < 1e-9
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""render_sensitivity.py -- the checkpoint split on the noise ladder (gp_reward-priors HANDOFF §14.255 item 5; built §14.258).
DESCRIPTIVE.  Never touches W&B: the committed snapshot_scoring.json (L10 per seed).

The noise ladder's primary arm selects each reward model's checkpoint on a split whose labels were flipped with the
training labels (the corrupted split).  Its sensitivity arm (n01o ... n045o; MR, PT and NMR on medium-play only;
§11.3, §14.18) repeats those models with a clean held-out selection split.  Both arms share the full-data point.
Per family, on medium-play, in points per 10% flipped (positive = falls as labels degrade), paired by seed with exact
95% intervals (the registered test's per-variant interval, eval_readout.exact_bootstrap):
    (a) the candidate protocol's slope, and (b) candidate - standard, under each arm, and clean - corrupted.
Then the family-level test of §14.5 with medium-play's units taken from the clean arm, the other datasets and the
usability check unchanged: whether (a) or (b) would reject differently.  (c) uses full data only, which both arms
share, so it cannot change; the manipulation check is not recomputed (the clean arm's accuracies are not in the
snapshot), so a verdict is compared on (a), (b) and (c).
Asserted: the primary arm's pooled (a) and (b) reproduce the registered noise reading's estimates and p-values.

    tab_app_sensitivity.tex  to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/

    python results/paper/render_sensitivity.py [--out DIR] [--no-copy]
"""

import argparse
import copy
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
V = "medium-play"
FAMS = ("MR", "PT", "NMR")
K = I.SLOPE_FACTOR["noise"]


def build(snap):
    import render_scoring as RSC
    import rq1_readout as Q
    import exp_readout as X
    conds, _ = RSC.rebuild(snap)
    c1 = RSC.as_cells([c for c in conds if c["study"] == "study1"], "L10")
    winners, gwin = snap["winners"], snap["grid_winners"]
    acc = {tuple(a["key"][:3]) + (int(a["key"][3]),): a["value"] if a["value"] is not None else a["reason"]
           for a in snap["accuracy"]}
    read = RSC.registered_read()[("study1", "noise")]
    std = copy.deepcopy(RSC._group(c1, "std_noise"))
    cand = RSC.gate_cand(copy.deepcopy(RSC._group(c1, "cand_noise")), read)
    std, cand, full = Q.assemble(std, cand, RSC._group(c1, "anchor"), RSC._group(c1, "ctrl"), winners, gwin)
    res, use, _, _ = Q.run("noise", std, cand, full, RSC._group(c1, "ctrl"), acc)
    sstd, scand = RSC._group(c1, "std_sens"), RSC._group(c1, "cand_sens")
    out = {}
    for fam in FAMS:
        assert fam in read and res[fam]["status"] == "READ", fam
        units = res[fam]["units"]
        lv = tuple(X.NOISE_LEVELS) + (Q.FULL,)
        xs = [X._x_noise(V, l) for l in lv]
        sign = Q.AXES["noise"]["sign"]
        clean = {"S_cand": [], "S_std": [], "diff": []}
        for s in Q.SEEDS:
            ys_c = [scand[(V, fam, l + "o")]["scores"][s] if l != Q.FULL else cand[(V, fam, Q.FULL)]["scores"][s] for l in lv]
            ys_s = [sstd[(V, fam, l + "o")]["scores"][s] if l != Q.FULL else std[(V, fam, Q.FULL)]["scores"][s] for l in lv]
            c, t = Q.dslope(xs, ys_c, sign), Q.dslope(xs, ys_s, sign)
            clean["S_cand"].append(c)
            clean["S_std"].append(t)
            clean["diff"].append(c - t)
        for kind in ("S_cand", "S_std", "diff"):
            for s in range(10):
                assert np.isfinite(clean[kind][s])
        usable = res[fam]["usable"]
        # the primary arm, rebuilt: must equal the registered reading
        prim = {p: Q.pooled_test({v: units[v][k] for v in usable}) for p, k in (("a", "S_cand"), ("b", "diff"))}
        for p in ("a", "b"):
            assert prim[p]["e"] == res[fam][p]["e"] and prim[p]["t"]["p"] == res[fam][p]["t"]["p"], (fam, p)
        swapped = {}
        for p, k in (("a", "S_cand"), ("b", "diff")):
            g = {v: (clean[k] if v == V else units[v][k]) for v in usable}
            swapped[p] = Q.pooled_test(g)
        import eval_readout as R
        row = {"usable_mp": V in usable, "verdict": res[fam]["verdict"], "c_rejects": res[fam]["c"]["rejects"],
               "prim": {p: res[fam][p] for p in ("a", "b")}, "swap": swapped}
        for k in ("S_cand", "diff"):
            row[k] = {"corrupted": R.exact_bootstrap(units[V][k]), "clean": R.exact_bootstrap(clean[k]),
                      "delta": R.exact_bootstrap([c - u for c, u in zip(clean[k], units[V][k])]),
                      "m_corrupted": float(np.mean(units[V][k])), "m_clean": float(np.mean(clean[k]))}
        rej = {p: swapped[p]["rejects"] for p in ("a", "b")}
        row["swap_verdict_ok"] = rej["a"] and rej["b"] and row["c_rejects"]
        row["prim_verdict_ok"] = res[fam]["a"]["rejects"] and res[fam]["b"]["rejects"] and row["c_rejects"]
        assert row["prim_verdict_ok"] == res[fam]["verdict"].startswith("SENSITIVE"), (fam, res[fam]["verdict"])
        out[fam] = row
    return out


def f1(x):
    return f"{x:+.1f}".replace("-", "$-$")


def iv(e):
    return f"{f1(K * e['mean'] if 'mean' in e else 0)}"


def cell(m, e):
    return f"{f1(K * m)} {{\\footnotesize [{f1(K * e['lower'])}, {f1(K * e['upper'])}]}}"


def pv(p):
    return I.num(p) if hasattr(I, "num") else f"{p:.3f}"


def table(C):
    rows = []
    for fam in FAMS:
        r = C[fam]
        for i, (k, lab) in enumerate((("S_cand", "(a)"), ("diff", "(b)"))):
            x = r[k]
            p = "a" if k == "S_cand" else "b"
            rows.append(f"  {fam if i == 0 else ''} & {lab} & {cell(x['m_corrupted'], x['corrupted'])} & "
                        f"{cell(x['m_clean'], x['clean'])} & {cell(x['m_clean'] - x['m_corrupted'], x['delta'])} & "
                        f"{r['prim'][p]['t']['p']:.3f} & {r['swap'][p]['t']['p']:.3f} \\\\")
    return ("\\begin{tabular}{@{}l l l l l r r@{}}\n  \\toprule\n"
            "  & & \\multicolumn{3}{c}{m-play slope {\\footnotesize [95\\%]}} & \\multicolumn{2}{c}{Pooled $p$} \\\\\n"
            "  \\cmidrule(lr){3-5} \\cmidrule(l){6-7}\n"
            "  Family & Test & Corrupted split & Clean split & Clean $-$ corrupted & Corrupted & Clean \\\\\n"
            "  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n"
            "  \\multicolumn{7}{@{}l}{\\footnotesize Points per 10\\% of labels flipped; positive: falls as labels degrade. "
            "(a): the candidate protocol's slope;} \\\\\n"
            "  \\multicolumn{7}{@{}l}{\\footnotesize (b): candidate $-$ standard. Paired by seed, exact 95\\% intervals. "
            "Pooled $p$: the family-level one-sided test,} \\\\\n"
            "  \\multicolumn{7}{@{}l}{\\footnotesize with m-play's units from the corrupted (pre-specified) or the "
            "clean selection split, the other datasets unchanged.} \\\\\n\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    a = ap.parse_args()
    snap = json.load(open(SNAPSHOT))
    C = build(snap)
    print("asserted: the primary arm's pooled (a) and (b) reproduce the registered noise reading")
    for fam in FAMS:
        r = C[fam]
        print(f"{fam}: registered verdict {r['verdict']}; m-play usable {r['usable_mp']}; (c) rejects {r['c_rejects']}")
        for k, p in (("S_cand", "a"), ("diff", "b")):
            x = r[k]
            print(f"  ({p}) m-play corrupted {K * x['m_corrupted']:+.1f} [{K * x['corrupted']['lower']:+.1f}, {K * x['corrupted']['upper']:+.1f}]"
                  f"  clean {K * x['m_clean']:+.1f} [{K * x['clean']['lower']:+.1f}, {K * x['clean']['upper']:+.1f}]"
                  f"  clean-corrupted {K * (x['m_clean'] - x['m_corrupted']):+.1f} [{K * x['delta']['lower']:+.1f}, {K * x['delta']['upper']:+.1f}]"
                  f"   pooled p {r['prim'][p]['t']['p']:.4f} -> {r['swap'][p]['t']['p']:.4f}"
                  f"  rejects {r['prim'][p]['rejects']} -> {r['swap'][p]['rejects']}")
        print(f"  verdict on (a), (b), (c): {'SENSITIVE' if r['prim_verdict_ok'] else 'NOT SENSITIVE'} -> "
              f"{'SENSITIVE' if r['swap_verdict_ok'] else 'NOT SENSITIVE'}"
              + ("   SAME" if r["prim_verdict_ok"] == r["swap_verdict_ok"] else "   DIFFERS"))
    body = table(C)
    m = snap["meta"]
    head = (f"% Generated by iqlpref results/paper/render_sensitivity.py from snapshot_scoring.json (extracted "
            f"{m['extracted_utc']}, iqlpref {m['iqlpref']['commit'][:7]}). Do not edit by hand.\n")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "tab_app_sensitivity.tex"), "w").write(head + body)
    if not a.no_copy:
        os.makedirs(COPY, exist_ok=True)
        shutil.copy2(os.path.join(a.out, "tab_app_sensitivity.tex"), os.path.join(COPY, "tab_app_sensitivity.tex"))
    w = I.tabular_width(body)
    print(f"  tab_app_sensitivity.tex: {w:.2f} pt under \\small; full width {I.TEXT_W * 72.27:.2f}: "
          + ("fits" if w <= I.TEXT_W * 72.27 else "TOO WIDE"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

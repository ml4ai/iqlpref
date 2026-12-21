#!/usr/bin/env python
"""render_ablations.py -- the other ablations, one generated table (gp_reward-priors HANDOFF §14.255 item 4; built §14.257).
DESCRIPTIVE.  Never touches W&B: the committed snapshot_scoring.json (L10 per seed).

Per family, in points, paired by seed with exact 95% bootstrap intervals, built with the readouts' own cell selection
(leveling_readout.cells_for, medium-diverse; control_readout's section G pairing, large-play):
    shift, with terminals       A2 - A1   (unshifted - shifted)
    shift, without terminals    A4 - A3
    PT-pipeline arm             R - A1    (PT's pipeline: unshifted, index 7, with terminals)
    ties, shifted, no terminals B3 - B1 on medium-diverse; ties-kept - tie-free on large-play (section G)
    ties, unshifted             B4 - B2   (medium-diverse)
    ties x shift                (B4 - B2) - (B3 - B1)
The normalization indices are listed per family, and a without-terminals index of 6 or 7 (the leak) is marked.
Asserted: every number equals the committed readouts' printed values (results/leveling_readout_latest.txt and
results/control_readout_latest.txt's section G), to their three decimals.

    tab_app_ablations.tex  to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/

    python results/paper/render_ablations.py [--out DIR] [--no-copy]
    python results/paper/render_ablations.py --selftest
"""

import argparse
import json
import os
import re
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
LEVELING = os.path.join(RESULTS, "leveling_readout_latest.txt")
CONTROL = os.path.join(RESULTS, "control_readout_latest.txt")
OUT = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY = os.path.join(HERE, "out", "icml")
FAMS = ("MR", "PT", "NMR", "ENS_MEAN")
FAM_TEX = {"MR": "MR", "PT": "PT", "NMR": "NMR", "ENS_MEAN": "Ens.\\ mean"}
ROWS = (("p1", "Shift, with terminals", "A2 - A1"), ("p2", "Shift, without terminals", "A4 - A3"),
        ("r", "PT pipeline $-$ ours", "R  - A1"), ("b3md", "Ties, shifted (m-div)", "B3 - B1"),
        ("tlp", "Ties, shifted (l-play)", None), ("b4md", "Ties, unshifted (m-div)", "B4 - B2"),
        ("inter", "Ties $\\times$ shift (m-div)", "(B4 - B2) - (B3 - B1)"))
NUM = r"([+-][0-9.]+)"


def parse_leveling(text):
    """{fam: {label: (diff, lo, hi)}} and {fam: {cell: index}} from leveling_readout's output."""
    diffs, idx, fam = {}, {}, None
    for line in text.splitlines():
        s = line.strip()
        if s in FAMS:
            fam = s
            diffs[fam], idx[fam] = {}, {}
            continue
        if fam is None:
            continue
        m = re.match(r"(A1|A2|A3|A4|R|B3|B4)\s+\S+\s+idx (\d+)", s)
        if m:
            idx[fam][m.group(1)] = int(m.group(2))
            continue
        m = re.match(r"\(B4 - B2\) - \(B3 - B1\).*?" + NUM + r"\s+95% exact bootstrap \[" + NUM + ", " + NUM + r"\]", s)
        if m:
            diffs[fam]["(B4 - B2) - (B3 - B1)"] = tuple(float(x) for x in m.groups())
            continue
        m = re.match(r"(A2 - A1|A4 - A3|R  - A1|B3 - B1|B4 - B2).*?diff " + NUM + r"\s+95% exact bootstrap \[" + NUM + ", " + NUM + r"\]", s)
        if m:
            diffs[fam][m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    return diffs, idx


def parse_ties_lp(text):
    """{fam: (diff, lo, hi, idx)} for large-play from control_readout's section G."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s+large-play\s+(MR|PT|NMR)\s+ties - tie-free, no terminals, idx (\d+).*?diff " + NUM +
                     r"\s+95% exact bootstrap \[" + NUM + ", " + NUM + r"\]", line)
        if m:
            out[m.group(1)] = (float(m.group(3)), float(m.group(4)), float(m.group(5)), int(m.group(2)))
    return out


def paired(a, b):
    import eval_readout as R
    d = [a["scores"][s] - b["scores"][s] for s in R.SEEDS]
    bs = R.exact_bootstrap(d)
    return float(np.mean(d)), bs["lower"], bs["upper"]


def compute(snap):
    import control_readout as C
    import leveling_readout as L
    import render_scoring as RSC
    conds, _ = RSC.rebuild(snap)
    c1 = RSC.as_cells([c for c in conds if c["study"] == "study1"], "L10")
    anchor, ctrl = RSC._group(c1, "anchor"), RSC._group(c1, "ctrl")
    winners, gwin = snap["winners"], snap["grid_winners"]
    out, idx = {}, {}
    for m in FAMS:
        c = L.cells_for(anchor, ctrl, gwin, winners, m)
        r = {"p1": paired(c["A2"], c["A1"]), "p2": paired(c["A4"], c["A3"]), "r": paired(c["R"], c["A1"]),
             "b3md": paired(c["B3"], c["B1"]), "b4md": paired(c["B4"], c["B2"])}
        mean, lo, hi = L.interaction(c["B1"], c["B2"], c["B3"], c["B4"])
        r["inter"] = (float(mean), lo, hi)
        if m != "ENS_MEAN":
            t = ctrl.get(("large-play", f"tiesnt_{m}"))
            base = C.at_winner(ctrl, gwin, winners, "large-play", m) if m == "MR" else ctrl.get(("large-play", f"atwin_{m}"))
            r["tlp"] = paired(t, base)
            idx[(m, "tlp")] = t["index"]
        out[m] = r
        idx[m] = {k: c[k]["index"] for k in ("A1", "A3", "R")}
    return out, idx


def check(out, idx):
    diffs, lev_idx = parse_leveling(open(LEVELING).read())
    lp = parse_ties_lp(open(CONTROL).read())
    n = 0
    for m in FAMS:
        for key, _, lab in ROWS:
            if lab is None:
                continue
            want = diffs[m][lab]
            got = out[m][key]
            assert all(abs(g - w) <= 5e-4 + 1e-9 for g, w in zip(got, want)), (m, lab, got, want)
            n += 1
        for cell in ("A1", "A3", "R"):
            assert idx[m][cell] == lev_idx[m][cell], (m, cell)
        if m in lp:
            got, want = out[m]["tlp"], lp[m][:3]
            assert all(abs(g - w) <= 5e-4 + 1e-9 for g, w in zip(got, want)), (m, "l-play ties", got, want)
            assert idx[(m, "tlp")] == lp[m][3]
            n += 1
    return n


def f1(x):
    return f"{x:+.1f}".replace("-", "$-$")


def table(out, idx):
    def cell(t):
        return f"{f1(I.points(t[0]))} {{\\footnotesize [{f1(I.points(t[1]))}, {f1(I.points(t[2]))}]}}"
    rows = []
    for key, label, _ in ROWS:
        rows.append(f"  {label} & " + " & ".join("n/a" if key not in out[m] else cell(out[m][key]) for m in FAMS) + " \\\\")
    lk = lambda k: f"{k}$^\\ast$" if k in (6, 7) else f"{k}"
    rows += ["  \\midrule",
             "  Index: with terminals & " + " & ".join(str(idx[m]["A1"]) for m in FAMS) + " \\\\",
             "  Index: without (m-div) & " + " & ".join(lk(idx[m]["A3"]) for m in FAMS) + " \\\\",
             "  Index: without (l-play) & " + " & ".join(lk(idx[(m, "tlp")]) if (m, "tlp") in idx else "n/a"
                                                                for m in FAMS) + " \\\\",
             "  Index: PT pipeline & " + " & ".join(str(idx[m]["R"]) for m in FAMS) + " \\\\"]
    return ("\\begin{tabular}{@{}l l l l l@{}}\n  \\toprule\n  Contrast & " + " & ".join(FAM_TEX[m] for m in FAMS) +
            " \\\\\n  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n"
            "  \\multicolumn{5}{@{}l}{\\footnotesize Points, medium-diverse unless marked; paired by seed, exact 95\\% "
            "intervals. Shift: unshifted $-$ shifted.} \\\\\n"
            "  \\multicolumn{5}{@{}l}{\\footnotesize Ties: kept $-$ removed, without terminals. PT pipeline $-$ ours: with terminals.} \\\\\n"
            "  \\multicolumn{5}{@{}l}{\\footnotesize $^\\ast$ a leaking index without terminals (6 or 7). The averaging "
            "ensemble has no separate ties arm on large-play.} \\\\\n\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    snap = json.load(open(SNAPSHOT))
    out, idx = compute(snap)
    n = check(out, idx)
    print(f"asserted: {n} contrasts equal the readouts' printed values (leveling_readout_latest, control section G)")
    for m in FAMS:
        print(f"  {m:9s} " + "  ".join(f"{k} {I.points(v[0]):+.1f} [{I.points(v[1]):+.1f}, {I.points(v[2]):+.1f}]"
                                        for k, v in out[m].items()) + f"   idx {idx[m]}")
    body = table(out, idx)
    m = snap["meta"]
    head = (f"% Generated by iqlpref results/paper/render_ablations.py from snapshot_scoring.json (extracted "
            f"{m['extracted_utc']}, iqlpref {m['iqlpref']['commit'][:7]}). Do not edit by hand.\n")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "tab_app_ablations.tex"), "w").write(head + body)
    if not a.no_copy:
        os.makedirs(COPY, exist_ok=True)
        shutil.copy2(os.path.join(a.out, "tab_app_ablations.tex"), os.path.join(COPY, "tab_app_ablations.tex"))
    w = I.tabular_width(body)
    print(f"  tab_app_ablations.tex: {w:.2f} pt under \\small; full width {I.TEXT_W * 72.27:.2f}: "
          + ("fits" if w <= I.TEXT_W * 72.27 else "TOO WIDE"))
    return 0


def selftest():
    d, idx = parse_leveling(open(LEVELING).read())
    assert d["MR"]["A2 - A1"] == (-0.293, -0.328, -0.264) and d["NMR"]["(B4 - B2) - (B3 - B1)"] == (0.169, 0.080, 0.261)
    assert idx["PT"]["A3"] == 6 and idx["ENS_MEAN"]["R"] == 7
    lp = parse_ties_lp(open(CONTROL).read())
    assert lp["MR"] == (-0.006, -0.035, 0.022, 6) and set(lp) == {"MR", "PT", "NMR"}
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

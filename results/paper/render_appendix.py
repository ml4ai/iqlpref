#!/usr/bin/env python
"""render_appendix.py -- ICML appendix tables A, B, C and F (gp_reward-priors HANDOFF §14.242 item 8; built §14.248).
Never touches W&B; every number comes from a committed source and is checked against it.

  A  tab_app_labels.tex     the human labels' goal information (§14.212): per dataset and pooled, the non-tie
                            pairs, the agreement of the labels with path length, straight-line and shortest-path
                            progress (exact 95% intervals), and the discordant pairs' share favouring progress with
                            its interval and two-sided p.  Source: results/label_goal_info_latest.txt (parsed).
  B  tab_app_normgrid.tex   the movement heuristic at each normalization index: without terminals, Study 1's
                            seed-0 grid (snapshot_grids.json); and the seeds 1-10 cells -- with terminals at its
                            fixed index 3, without terminals at its grid winner (snapshot_scoring.json).  Study 1
                            ran no with-terminals grid for the heuristic (its index was fixed in advance, §13.14).
  C  tab_app_normtest.tex   the normalization test (§14.104, §14.108, §14.175): per arm (N, F) and protocol, (i)
                            per family with its interval, (ii), the floor, and whether the arm passes; the
                            decision.  Rerun from snapshot_scoring.json with normtest_readout's OWN run(), whose
                            whole printed output is asserted equal to results/normtest_readout_latest.txt.
  F  tab_app_full_<study>_<ladder>.tex   every cell's mean +- SD over its seeds, per family, ladder level,
                            dataset and arm, for Study 1 (seeds 1-10) and the replication (101-110).  Four
                            tables, one per study x ladder, each on one page (no longtable).
Units: scores in points (icml_style); agreements and shares in %.  Output to the ICML figures/generated/
(uncommitted) and results/paper/out/icml/; every width measured at full width (6.75 in).

    python results/paper/render_appendix.py [--out DIR] [--no-copy]
    python results/paper/render_appendix.py --selftest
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

OUT = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY = os.path.join(HERE, "out", "icml")
SCORING = os.path.join(HERE, "snapshot_scoring.json")
GRIDS = os.path.join(HERE, "snapshot_grids.json")
LABELS = os.path.join(RESULTS, "label_goal_info_latest.txt")
NORMTEST = os.path.join(RESULTS, "normtest_readout_latest.txt")
VARIANTS = ("medium-play", "medium-diverse", "large-play", "large-diverse")
SHORT = {"medium-play": "m-play", "medium-diverse": "m-div", "large-play": "l-play", "large-diverse": "l-div"}
FAMS = ("MR", "PT", "NMR", "ENS_MEAN")
FAM_TEX = {"MR": "MR", "PT": "PT", "NMR": "NMR", "ENS_MEAN": "Ensemble mean"}
FULLW = I.TEXT_W * 72.27


def fp(p):
    if p >= 0.001:
        return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


def tabular(spec, head, rows, foot=None, ncol=None):
    out = ["\\begin{tabular}{" + spec + "}", "  \\toprule", "  " + head + " \\\\", "  \\midrule"] + rows + ["  \\bottomrule"]
    if foot:
        out += [f"  \\multicolumn{{{ncol}}}{{@{{}}l}}{{\\footnotesize {f}}} \\\\" for f in foot]
    return "\n".join(out + ["\\end{tabular}"]) + "\n"


# --------------------------------------------------------------------------
# A: the labels' goal information
# --------------------------------------------------------------------------
def parse_labels(text):
    """{dataset or "pooled": {measure: (agree, lo, hi, k, n)}, "disc": (n_disc, share, lo, hi, k, p)}."""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"=== antmaze-(\S+)-v2:", line)
        if m:
            cur = m.group(1)
            out[cur] = {}
            continue
        if line.startswith("=== POOLED"):
            cur = "pooled"
            out[cur] = {}
            continue
        if cur is None:
            continue
        m = re.search(r"\(1\) (path length|straight-line progress|shortest-path progress)\s+agreement ([0-9.]+) "
                      r"\[([0-9.]+), ([0-9.]+)\] \((\d+)/(\d+)\)", line)
        if m:
            out[cur][m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)), int(m.group(6)))
            continue
        m = re.search(r"\(2\) discordant pairs.*?: (\d+) of (\d+) non-tie; labels favouring more shortest-path progress "
                      r"([0-9.]+) \[([0-9.]+), ([0-9.]+)\] \((\d+)/\d+\), two-sided p ([0-9.e+-]+)", line)
        if m:
            out[cur]["disc"] = (int(m.group(1)), float(m.group(3)), float(m.group(4)), float(m.group(5)),
                                int(m.group(6)), float(m.group(7)))
            out[cur]["nontie"] = int(m.group(2))
    return out


def labels_table(L):
    rows = []
    for key in VARIANTS + ("pooled",):
        d = L[key.replace("-", "-")] if key != "pooled" else L["pooled"]
        cells = [f"{100 * d[m][0]:.1f} {{\\footnotesize [{100 * d[m][1]:.1f}, {100 * d[m][2]:.1f}]}}"
                 for m in ("path length", "straight-line progress", "shortest-path progress")]
        n, sh, lo, hi, k, p = d["disc"]
        if key == "pooled":
            rows.append("  \\midrule")
        rows.append(f"  {SHORT.get(key, 'Pooled')} & {d['nontie']} & " + " & ".join(cells) +
                    f" & {n} & {100 * sh:.1f} {{\\footnotesize [{100 * lo:.1f}, {100 * hi:.1f}]}} & ${fp(p)}$ \\\\")
    return tabular("@{}l r l l l r l r@{}",
                   "Dataset & Pairs & Path length & Straight line & Shortest path & Disc. & Favour progress & $p$",
                   rows, foot=["Agreement of the labels with each measure (\\%, exact 95\\% intervals); ties excluded.",
                               "Disc.: pairs whose longer path is not the one with more shortest-path progress;",
                               "the share of their labels favouring progress, with the two-sided exact binomial $p$ against one half."],
                   ncol=8)


# --------------------------------------------------------------------------
# B: the movement heuristic's normalization grid
# --------------------------------------------------------------------------
def normgrid_table(grids, scoring_cells):
    import eval_readout as R
    g = {x["dataset"]: x for x in grids if x["kind"] == "noterm_heuristic"}
    rows = ["  \\multicolumn{5}{@{}l}{\\textit{Without terminals, seed 0 (the original study's selection grid)}} \\\\"]
    for k in range(8):
        vals = []
        for v in VARIANTS:
            sc = {r["normalize_reward"]: r["score"] for r in g[v]["runs"]}
            vals.append("n/a" if sc.get(k) is None else f"{I.points(sc[k]):.1f}")
        rows.append(f"  {k}{'$^\\ast$' if k in (6, 7) else ''} & " + " & ".join(vals) + " \\\\")

    def ms(c):
        x = 100 * np.array([c["scores"][s] for s in R.SEEDS])
        return f"${x.mean():.1f} \\pm {x.std(ddof=1):.1f}$"
    rows += ["  \\midrule", "  \\multicolumn{5}{@{}l}{\\textit{Seeds 1--10}} \\\\"]
    rows.append("  With terminals, index " + str(sorted({g[v]["used_with_terminals"] for v in VARIANTS})[0]) + " & " +
                " & ".join(ms(scoring_cells[(v, "heuristic")]) for v in VARIANTS) + " \\\\")
    rows.append("  Without, at the grid winner & " + " & ".join(
        f"{ms(scoring_cells[(v, 'atwin_heuristic')])} ({scoring_cells[(v, 'atwin_heuristic')]['index']})" for v in VARIANTS) + " \\\\")
    return tabular("@{}l r r r r@{}", "Index & " + " & ".join(SHORT[v] for v in VARIANTS), rows,
                   foot=["Scores in points. $^\\ast$ leaky without terminals. The original study ran no "
                         "with-terminals grid for the heuristic:", "its index was fixed at 3 in advance. In parentheses: the grid winner's index."],
                   ncol=5)


# --------------------------------------------------------------------------
# C: the normalization test
# --------------------------------------------------------------------------
def normtest_inputs(snap):
    import render_scoring as RSC
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import normtest as NT
    sys.argv = _argv
    conds, _ = RSC.rebuild(snap)
    nt = [c for c in conds if c["study"] == "normtest"]
    cs = RSC.as_cells(nt, "L10", unit_of=lambda s: s - NT.OFFSET)
    cells, zeros = {}, {}
    for c in nt:
        cell = cs[(c["group"], c["key"])]
        if c["group"] == "normtest":
            f, v, p, idx = c["key"]
            cells[(f, v, p, int(idx))] = cell
        else:
            v, p = c["key"]
            zeros[(v, p)] = cell
    gwin = json.load(open(os.path.join(ROOT, NT.WINNERS)))
    return cells, zeros, gwin, NT


def normtest_results(cells, zeros, gwin, NT, variants):
    import normtest_readout as NR
    fams = [NT.METHOD[f] for f in NT.ANCHORS]
    res = {}
    for arm, k in NT.ARM_INDEX.items():
        for p in NT.PROTOCOLS:
            A = {(NT.METHOD[f], v): cells[(f, v, p, k)] for f in NT.ANCHORS for v in variants}
            S = {(NT.METHOD[f], v): cells[(f, v, p, gwin[NT.grid_name(v, f, p)])] for f in NT.ANCHORS for v in variants}
            Z = {v: zeros[(v, p)] for v in variants}
            res[(arm, p)] = NR.judge(A, S, Z, fams, variants)
    return res, fams


def normtest_table(res, fams, decision):
    cols = [("N", "std"), ("N", "cand"), ("F", "std"), ("F", "cand")]
    mark = lambda ok: "" if ok else "$^\\times$"
    rows = []
    for f in fams:
        cells = []
        for c in cols:
            e = res[c]["i"][f]["e"]
            cells.append(f"{I.points(e['mean']):+.1f} {{\\footnotesize [{I.points(e['lower']):+.1f}, {I.points(e['upper']):+.1f}]}}"
                         .replace("-", "$-$") + mark(res[c]["i"][f]["ok"]))
        rows.append(f"  (i) {FAM_TEX[f]} & " + " & ".join(cells) + " \\\\")
    rows.append("  \\midrule")
    rows.append("  (ii) every pair within $\\pm 10$ & " + " & ".join(
        ("yes" if res[c]["ii_ok"] else "no") + f" ({sum(x['ok'] for x in res[c]['ii'].values())}/{len(res[c]['ii'])})" for c in cols) + " \\\\")
    rows.append("  Floor: every family $>$ zero & " + " & ".join("yes" if res[c]["floor_ok"] else "no" for c in cols) + " \\\\")
    rows.append("  \\midrule")
    rows.append("  The arm & " + " & ".join(("passes, " + res[c]["how"]) if res[c]["passes"] else "\\textbf{fails}" for c in cols) + " \\\\")
    return tabular("@{}l l l l l@{}",
                   "& N, with & N, without & F, with & F, without", rows,
                   foot=["(i): each family's $S_A - S_S$ in points (exact stratified 95\\% interval); $^\\times$: its lower end is "
                         "below $-10$. N: index 0; F: index 2;",
                         "S: the original study's selection, leak-free. An arm passes a protocol on (i), or on (ii) and the floor.",
                         f"Decision: {decision}."], ncol=5)


# --------------------------------------------------------------------------
# F: full results
# --------------------------------------------------------------------------
def study_cells(snap, study):
    """{ladder: (std, cand)} at L10 for Study 1 (seeds 1-10) or the replication (units 1-10)."""
    import copy
    import render_scoring as RSC
    import repl_readout as RP
    import rq1_readout as Q
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import replication as Y
    sys.argv = _argv
    conds, _ = RSC.rebuild(snap)
    out = {}
    if study == "study1":
        c1 = RSC.as_cells([c for c in conds if c["study"] == "study1"], "L10")
        for ladder in ("sparsity", "noise"):
            std, cand = copy.deepcopy(RSC._group(c1, f"std_{ladder}")), copy.deepcopy(RSC._group(c1, f"cand_{ladder}"))
            std, cand, _ = Q.assemble(std, cand, RSC._group(c1, "anchor"), RSC._group(c1, "ctrl"),
                                      snap["winners"], snap["grid_winners"])
            out[ladder] = (std, cand)
    else:
        rp = [c for c in conds if c["study"] == "repl"]
        cs = RSC.as_cells(rp, "L10", unit_of=lambda s: s - RP.OFFSET)
        named = {c["name"]: cs[(c["group"], c["key"])] for c in rp}
        std, cand, _, _ = RP.arrange(named, Y)
        out["sparsity"] = out["noise"] = (std, cand)
    return out


def full_table(std, cand, ladder):
    import eval_readout as R
    import rq1_readout as Q
    lvls = (Q.FULL,) + (tuple(reversed(Q.X.LEVELS)) if ladder == "sparsity" else tuple(Q.X.NOISE_LEVELS))
    lab = {Q.FULL: "full"}
    lab.update({"r128": "128", "r64": "64", "r32": "32", "r16": "16"} if ladder == "sparsity" else
               {"n01": "10\\%", "n02": "20\\%", "n03": "30\\%", "n04": "40\\%", "n045": "45\\%"})

    def ms(c):
        if R.cell_ready(c):
            return "n/a"
        x = 100 * np.array([c["scores"][s] for s in R.SEEDS])
        return f"{x.mean():.1f} {{\\footnotesize $\\pm${x.std(ddof=1):.1f}}}"
    rows = []
    for f in FAMS:
        if rows:
            rows.append("  \\midrule")
        rows.append(f"  \\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{FAM_TEX[f]}}}}} \\\\")
        for lv in lvls:
            cells = [ms(cm.get((v, f, lv))) for v in VARIANTS for cm in (std, cand)]
            rows.append(f"  {lab[lv]} & " + " & ".join(cells) + " \\\\")
    head = ("& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{SHORT[v]}}}" for v in VARIANTS) + " \\\\\n  " +
            "".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(4)) + "\n  Level & " +
            " & ".join("with & without" for _ in VARIANTS))
    return tabular("@{}l " + "r r " * 4 + "@{}", head, rows,
                   foot=["Mean {\\footnotesize $\\pm$ SD} over seeds, points; with / without terminals."], ncol=9)


# --------------------------------------------------------------------------
def build():
    import eval_readout as R
    import render_scoring as RSC
    snap = json.load(open(SCORING))
    out = {}
    L = parse_labels(open(LABELS).read())
    out["tab_app_labels.tex"] = labels_table(L)
    conds, _ = RSC.rebuild(snap)
    ctrl = RSC._group(RSC.as_cells([c for c in conds if c["study"] == "study1"], "L10"), "ctrl")
    out["tab_app_normgrid.tex"] = normgrid_table(json.load(open(GRIDS))["grids"], ctrl)
    cells, zeros, gwin, NT = normtest_inputs(snap)
    import normtest_readout as NR
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import phase2_sweeps as P
    sys.argv = _argv
    lines = []
    decision = NR.run(cells, zeros, gwin, NT, P.VARIANTS, out=lines.append)
    want = open(NORMTEST).read().rstrip("\n").splitlines()
    got = "\n".join(lines).splitlines()
    assert got == want, "normtest_readout.run's output differs from normtest_readout_latest.txt"
    res, fams = normtest_results(cells, zeros, gwin, NT, P.VARIANTS)
    out["tab_app_normtest.tex"] = normtest_table(res, fams, f"{decision} passes under both protocols")
    for study in ("study1", "repl"):
        for ladder, (std, cand) in study_cells(snap, study).items():
            out[f"tab_app_full_{study}_{ladder}.tex"] = full_table(std, cand, ladder)
    return snap, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    snap, out = build()
    print("normtest: normtest_readout.run's whole output equals normtest_readout_latest.txt (asserted)")
    m = snap["meta"]
    head = (f"% Generated by iqlpref results/paper/render_appendix.py (snapshot_scoring.json extracted {m['extracted_utc']}, "
            f"iqlpref {m['iqlpref']['commit'][:7]}; label_goal_info_latest.txt; snapshot_grids.json). Do not edit by hand.\n")
    os.makedirs(a.out, exist_ok=True)
    for name, body in out.items():
        open(os.path.join(a.out, name), "w").write(head + body)
        if not a.no_copy:
            os.makedirs(COPY, exist_ok=True)
            shutil.copy2(os.path.join(a.out, name), os.path.join(COPY, name))
        w = I.tabular_width(body)
        print(f"  {name}: {w:.2f} pt under \\small; full width {FULLW:.2f}: " + ("fits" if w <= FULLW else f"TOO WIDE by {w - FULLW:.2f}"))
    return 0


def selftest():
    L = parse_labels(open(LABELS).read())
    assert set(L) == set(VARIANTS) | {"pooled"}
    lp = L["large-play"]
    assert lp["shortest-path progress"] == (0.810, 0.766, 0.849, 294, 363) and lp["nontie"] == 363
    assert lp["disc"] == (84, 0.536, 0.424, 0.645, 45, 0.586)
    assert L["pooled"]["disc"][0] == 990 and L["pooled"]["path length"][4] == 2321
    t = labels_table(L)
    assert "81.0 {\\footnotesize [76.6, 84.9]}" in t and "53.6" in t
    assert fp(0.586) == "0.59" and fp(6.03e-07) == "6.0\\times 10^{-7}"
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

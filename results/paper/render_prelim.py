#!/usr/bin/env python
"""render_prelim.py -- the proposal's four Preliminary Results floats, from the snapshot only
(handoff §14.135).  Never touches W&B: it reads results/paper/snapshot_prelim.json (written
by extract_prelim.py), rebuilds the collectors' cells, and reruns the registered reading
offline with rq1_readout's own code (assemble, run), so the verdicts table cannot drift
from the readout.

Outputs (no titles or captions baked in; the proposal keeps each float's wrapper):
    fig_prelim_mr_ladder.pdf        MR on the sparsity ladder: (a) held-out accuracy,
                                    (b) policy score with and without terminals
    tab_prelim_trivial.tex          with terminals, full data: zero, constant, task reward
                                    at index 1, MR
    tab_prelim_verdicts.tex         RQ1's registered sparsity reading, every family read
    tab_prelim_verdicts_mr_pt.tex   the same, MR and PT only (the proposal's current layout)
    tab_prelim_leak.tex             large-diverse without terminals: as run and leak-free
Tables are the tabular environment only (booktabs).  Scores and accuracies x100; slopes
per halving of the training pairs x100 (rq1_readout's degradation slope: positive = falls).
Each table also gets a comment line naming the snapshot it came from.

    python results/paper/render_prelim.py [--out DIR] [--snapshot PATH] [--no-copy]
--out defaults to ~/Research/loren/proposal/figures/generated/; a copy also goes to
results/paper/out/ unless --no-copy.  The script prints every number it renders.
"""

import argparse
import decimal
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
sys.path.insert(0, RESULTS)

import control_readout as C                                # noqa: E402
import eval_readout as R                                   # noqa: E402
import rq1_readout as Q                                    # noqa: E402

SNAPSHOT = os.path.join(HERE, "snapshot_prelim.json")
OUT = os.path.expanduser("~/Research/loren/proposal/figures/generated")
COPY = os.path.join(HERE, "out")
VARIANTS = Q.VARIANTS
LEVELS = (Q.FULL, "r128", "r64", "r32", "r16")              # left to right: full data, then fewer pairs
TICK = {Q.FULL: "full", "r128": "128", "r64": "64", "r32": "32", "r16": "16"}
TEAL, CORAL, PURPLE, GRAY = "#0F6E56", "#D85A30", "#534AB7", "#5F5E5A"   # the proposal's palette
DATASET_STYLE = dict(zip(VARIANTS, ((TEAL, "o"), (CORAL, "s"), (PURPLE, "^"), (GRAY, "D"))))
FAMILY_LABEL = {"MR": "MR", "PT": "PT", "NMR": "NMR", "ENS_MEAN": "Ensemble mean"}
LEAK_VARIANT = "large-diverse"


# --------------------------------------------------------------------------
# The snapshot
# --------------------------------------------------------------------------
def rebuild(snap):
    """{group: {key: cell}} as the collectors returned them, and A as rq1_readout reads it."""
    groups = {}
    for c in snap["cells"]:
        groups.setdefault(c["group"], {})[tuple(c["key"])] = {
            "sweep": c["sweep"], "index": c["index"], "name": c["name"], "audit": list(c["audit"]),
            "incomplete": list(c["incomplete"]), "scores": {}, "robust": {}, "max": {}, "runs": {}}
    for r in snap["runs"]:
        cell = groups[r["group"]][tuple(r["key"])]
        cell["runs"][r["seed"]] = r
        for k in ("score", "robust", "max"):
            if r[k] is not None:
                cell["scores" if k == "score" else k][r["seed"]] = r[k]
    acc = {(a["family"], a["dataset"], a["level"], a["seed"]): a["value"] if a["value"] is not None else a["reason"]
           for a in snap["accuracy"]}
    return groups, acc


def r1(x):
    """One decimal, half up, on the value with float noise removed: scores sit on a 0.001
    lattice, so a mean x100 is an exact two-decimal number, and 46.95 must not print as 46.9
    because the float is 46.9499999...  Used for every number in every output."""
    q = decimal.Decimal(repr(round(float(x), 9))).quantize(decimal.Decimal("0.1"), decimal.ROUND_HALF_UP)
    return f"{q:.1f}"


def sr1(x):
    """r1 with an explicit sign (+3.1, -0.0)."""
    t = r1(x)
    return t if t.startswith("-") else "+" + t


def stats(cell):
    """(mean, sd) x100 over seeds 1-10 of a ready cell, else None."""
    if R.cell_ready(cell):
        return None
    x = 100 * np.array([cell["scores"][s] for s in R.SEEDS])
    return float(x.mean()), float(x.std(ddof=1))


def pm(cell):
    s = stats(cell)
    return "n/a" if s is None else f"${r1(s[0])} \\pm {r1(s[1])}$"


def acc_mean(acc, fam, v, lv):
    x = [acc.get((fam, v, lv, s)) for s in R.SEEDS]
    return 100 * float(np.mean(x)) if all(isinstance(a, float) for a in x) else None


# --------------------------------------------------------------------------
# The figure
# --------------------------------------------------------------------------
def style():
    import logging

    import matplotlib
    logging.getLogger("fontTools").setLevel(logging.ERROR)    # cmr10's header dates warn when subset; harmless
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4, "lines.markersize": 4,
        "axes.grid": True, "grid.color": "#D9D9D6", "grid.linewidth": 0.5, "axes.axisbelow": True})
    return plt


def mr_ladder(std, cand, acc, gwin, path, log, arrays=None):
    """fig_prelim_mr_ladder.pdf: (a) MR's held-out accuracy per dataset; (b) its policy score
    per dataset, with terminals (coral, dashed, open) and without (teal, solid, filled).
    Means over seeds 1-10, no bands (both panels stay readable)."""
    plt = style()
    fig = plt.figure(figsize=(6.5, 4.5), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1.05, 1], hspace=0.04)
    gs = top.add_gridspec(1, 3, width_ratios=[0.19, 0.62, 0.19])
    ax = top.add_subplot(gs[0, 1])
    x = np.arange(len(LEVELS))
    for v in VARIANTS:
        col, mk = DATASET_STYLE[v]
        y = [acc_mean(acc, "MR", v, lv) for lv in LEVELS]
        log(f"  (a) {v:15s} " + "  ".join(f"{TICK[lv]} {'n/a' if a is None else r1(a)}" for lv, a in zip(LEVELS, y)))
        ln, = ax.plot(x, [np.nan if a is None else a for a in y], color=col, marker=mk, label=v)
        if arrays is not None:
            arrays[("acc", v)] = np.asarray(ln.get_ydata(), dtype=float)
    ax.set_xticks(x, [TICK[lv] for lv in LEVELS])
    ax.set_ylim(70, 97)
    ax.set_xlabel("Training pairs")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) Held-out preference accuracy")
    ax.legend(loc="lower left", frameon=False, handlelength=1.8)
    axes = bot.subplots(1, 4, sharey=True)
    for k, (axb, v) in enumerate(zip(axes, VARIANTS)):
        idx = gwin[f"mr_sweeps/sweep_antmaze_{v.replace('-', '_')}"]
        for arm, cells, col, ls, mfc, lab in (("with", std, CORAL, "--", "white", "with terminals"),
                                             ("without", cand, TEAL, "-", TEAL, "without terminals")):
            s = [stats(cells.get((v, "MR", lv))) for lv in LEVELS]
            log(f"  (b) {v:15s} {arm:7s} " + "  ".join(f"{TICK[lv]} {'n/a' if m is None else r1(m[0])}"
                                                         for lv, m in zip(LEVELS, s)))
            ln, = axb.plot(x, [np.nan if m is None else m[0] for m in s], color=col, ls=ls, marker="o", mfc=mfc,
                           mec=col, mew=1.0, label=lab)
            if arrays is not None:
                arrays[(arm, v)] = np.asarray(ln.get_ydata(), dtype=float)
        cand_idx = {cand[(v, "MR", lv)]["index"] for lv in LEVELS[1:] if (v, "MR", lv) in cand}
        if cand_idx - {idx}:
            log(f"  WARNING: {v} MR candidate cells at index {sorted(cand_idx)}, grid winner {idx}")
        axb.set_title(f"{v} (index {idx})", fontsize=8.5)
        axb.set_xticks(x, [TICK[lv] for lv in LEVELS])
        axb.set_ylim(0, 75)
        if k == 0:
            axb.set_ylabel("Score")
    axes[-1].legend(loc="upper right", frameon=False, handlelength=2.2)
    bot.suptitle("(b) Policy score (% of episodes reaching the goal)", fontsize=9)
    fig.savefig(path, metadata={"Creator": "iqlpref results/paper/render_prelim.py", "CreationDate": None})
    plt.close(fig)


# --------------------------------------------------------------------------
# The tables
# --------------------------------------------------------------------------
def header(snap):
    m = snap["meta"]
    return (f"% Generated by iqlpref results/paper/render_prelim.py from snapshot_prelim.json (extracted "
            f"{m['extracted_utc']}, iqlpref {m['iqlpref']['commit'][:7]}). Do not edit by hand.\n")


TRIVIAL_LABELS = ("Zero everywhere", "Dataset-average constant", "Task reward, $-1$ per step", "MR")


def trivial_table(anchor, ctrl, log, labels=TRIVIAL_LABELS, heads=None):
    """With terminals, full data: the trivial rewards (control_readout H), the task reward at
    index 1 and MR (the anchor, control_readout A)."""
    rows = []
    for label, get in zip(labels, (lambda v: ctrl.get((v, "trivial_zero")),
                                   lambda v: ctrl.get((v, "trivial_mean")),
                                   lambda v: task_r1(anchor, v, log),
                                   lambda v: anchor.get((f"antmaze-{v}-v2", "MR")))):
        cells = [get(v) for v in VARIANTS]
        log(f"  {label:27s} " + "  ".join(pm(c) for c in cells))
        rows.append(f"    {label} & " + " & ".join(pm(c) for c in cells) + r" \\")
    return ("\\begin{tabular}{@{}l r r r r@{}}\n  \\toprule\n  Reward & " + " & ".join(heads or VARIANTS) +
            " \\\\\n  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n\\end{tabular}\n")


def task_r1(anchor, v, log):
    """The task reward at index 1 (r - 1: -1 per step): the anchor where stage 4 chose index 1,
    else the oracle's index-1 cell (eval_readout's task_reward_r1)."""
    ds = f"antmaze-{v}-v2"
    c = anchor.get((ds, "task_reward"))
    if c is not None and c["index"] == 1:
        return c
    r1 = anchor.get((ds, "task_reward_r1"))
    log(f"  note: {v} task reward: stage 4 chose index {None if c is None else c['index']}; the table uses the "
        f"index-1 cell {None if r1 is None else r1['sweep']}")
    return r1


def leak_table(ctrl, gwin, winners, log):
    """large-diverse without terminals, full data (control_readout I): each reward at its
    selected index as run (trajectories cut at the terminals) and leak-free (cut every
    1,000 steps only)."""
    v = LEAK_VARIANT
    rows = []
    for label, orig, lf in (("Movement heuristic", ctrl.get((v, "atwin_heuristic")), ctrl.get((v, "leakfree_heuristic"))),
                            ("MR", C.at_winner(ctrl, gwin, winners, v, "MR"), ctrl.get((v, "leakfree_MR")))):
        idx = orig["index"] if orig else None
        if lf is not None and lf["index"] != idx:
            log(f"  WARNING: {label}: as-run index {idx}, leak-free index {lf['index']}")
        for c, want in ((orig, "terminals"), (lf, "length")):
            cuts = {r["cut"] for r in (c or {}).get("runs", {}).values()}
            if c is not None and cuts != {want}:
                log(f"  WARNING: {label} {c['sweep']}: trajectory cut {sorted(cuts)}, expected {want!r}")
        log(f"  {label:20s} index {idx}  as run {pm(orig)}  leak-free {pm(lf)}")
        rows.append(f"    {label} & {idx} & {pm(orig)} & {pm(lf)} \\\\")
    return ("\\begin{tabular}{@{}l c r r@{}}\n  \\toprule\n  Reward & Index & As run & Leak-free \\\\\n"
            "  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n\\end{tabular}\n")


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:#.2g}"


def fmt_test(t, stacked):
    """The pooled effect x100 with its exact stratified 95% interval and the one-sided exact
    Wilcoxon p; bold when the condition did not reject."""
    e = t["e"]
    eff = f"{sr1(100 * e['mean'])}\\ [{sr1(100 * e['lower'])}, {sr1(100 * e['upper'])}]"
    p = fmt_p(t["t"]["p"])
    if not t["rejects"]:
        eff, p = f"\\bm{{{eff}}}", f"\\bm{{{p}}}"
    if stacked:
        return f"\\begin{{tabular}}[t]{{@{{}}l@{{}}}}${eff}$\\\\ ${p}$\\end{{tabular}}"
    return f"${eff}$, ${p}$"


def verdict_text(r):
    """not sensitive / sensitive / flagged, with the failed conditions."""
    if r["verdict"].startswith("FLAGGED"):
        return "flagged (manipulation check)"
    if "a" not in r:
        return "not sensitive, no usable dataset"
    failed = [tag for tag, ok in (("(a)", r["a"]["rejects"]), ("(b)", r["b"]["rejects"]), ("(c)", r["c"]["rejects"]))
              if not ok]
    return "sensitive" if not failed else "not sensitive, " + ", ".join(failed)


VERDICT_ROWS = (("Accuracy falls (manipulation check)", lambda r: r["manip"]),
                ("(a) Score falls without terminals", lambda r: r.get("a")),
                ("(b) Falls more than with terminals", lambda r: r.get("b")),
                ("(c) Beats zero reward", lambda r: (r.get("c") or {}).get("zero")),
                ("(c) Beats constant reward", lambda r: (r.get("c") or {}).get("mean")))


def verdicts_table(res, fams, log, stacked):
    if stacked:
        # four families: the row labels wrap, ragged right, and the gaps narrow, so the table
        # fits 6.5 in at \\small.  \\raggedright redefines \\\\ inside a p column, so rows end
        # with \\tabularnewline (no array package needed)
        spec = "@{}p{2.8cm}" + "".join("@{\\hspace{5pt}}l" for _ in fams) + "@{}"
        lab, end = "\\raggedright ", " \\tabularnewline"
    else:
        spec = "@{}l " + " ".join("l" for _ in fams) + "@{}"
        lab, end = "", r" \\"
    lines = [f"\\begin{{tabular}}{{{spec}}}", "  \\toprule",
             f"  {lab}Check or condition & " + " & ".join(FAMILY_LABEL[f] for f in fams) + end, "  \\midrule"]
    for label, get in VERDICT_ROWS:
        cells = []
        for f in fams:
            t = get(res[f])
            cells.append("n/a" if t is None else fmt_test(t, stacked))
        lines.append(f"  {lab}{label} & " + " & ".join(cells) + end + ("[2pt]" if stacked else ""))
    lines += ["  \\midrule", f"  {lab}Verdict & " + " & ".join(verdict_text(res[f]) for f in fams) + end,
              "  \\bottomrule", "\\end{tabular}"]
    for label, get in VERDICT_ROWS:
        log(f"  {label:37s} " + " | ".join(
            f"{f} " + ("n/a" if get(res[f]) is None else
                       f"{sr1(100 * get(res[f])['e']['mean'])} [{sr1(100 * get(res[f])['e']['lower'])}, "
                       f"{sr1(100 * get(res[f])['e']['upper'])}] {fmt_p(get(res[f])['t']['p'])}"
                       f"{'' if get(res[f])['rejects'] else ' (FAILED)'}") for f in fams))
    log("  Verdict " + " | ".join(f"{f}: {verdict_text(res[f])}" for f in fams))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# The ICML target (handoff §14.223): the same data, at ICML sizes, Times, Type-1 fonts
# --------------------------------------------------------------------------
OUT_ICML = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY_ICML = os.path.join(HERE, "out", "icml")
H_ONECOL, H_FULL = 3.0, 2.6                                 # in
SHORT = {"medium-play": "m-play", "medium-diverse": "m-div", "large-play": "l-play", "large-diverse": "l-div"}
TRIVIAL_ONECOL = ("Zero", "Constant", "Task ($-1$/step)", "MR")
SCORING_SNAPSHOT = os.path.join(HERE, "snapshot_scoring.json")


def ladder_series(std, cand, acc, v):
    """What every MR-ladder figure plots for one dataset: accuracy, and the score with and without
    terminals, over LEVELS (means over the ten seeds or units; None where a cell is not ready)."""
    def score(cells, lv):
        m = stats(cells.get((v, "MR", lv)))
        return None if m is None else m[0]
    return {"acc": [acc_mean(acc, "MR", v, lv) for lv in LEVELS],
            "with": [score(std, lv) for lv in LEVELS], "without": [score(cand, lv) for lv in LEVELS]}


def _y(vals):
    return [np.nan if a is None else a for a in vals]


def acc_ylim(series):
    """The accuracy panel's range: the proposal's 70-97, lowered in steps of 5 only if a point
    falls below 70 (the replication's large-diverse at 16 pairs does), so no point is clipped."""
    lo = min([a for v in series for a in series[v]["acc"] if a is not None] + [70.0])
    return (70.0 if lo >= 70 else 5.0 * math.floor((lo - 1) / 5.0)), 97.0


def icml_onecol(series, index, path, png, arrays):
    """Layout (A), one column: (a) accuracy, (b) score with terminals, (c) score without; the
    datasets are lines (one color, marker and line style each), the no-terminals index in the legend."""
    import icml_style as I
    plt = I.style()
    fig = plt.figure(figsize=(I.COL_W, H_ONECOL), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    axa = fig.add_subplot(gs[0, :])
    axb = fig.add_subplot(gs[1, 0])
    axc = fig.add_subplot(gs[1, 1], sharey=axb)
    x = np.arange(len(LEVELS))
    handles = []
    for v in VARIANTS:
        col, mk, ls = I.DATASET_STYLE[v]
        kw = dict(color=col, marker=mk, ls=ls, mec=col, mfc=col)
        ln, = axa.plot(x, _y(series[v]["acc"]), **kw)
        arrays[("acc", v)] = np.asarray(ln.get_ydata(), dtype=float)
        for ax, arm in ((axb, "with"), (axc, "without")):
            ln2, = ax.plot(x, _y(series[v][arm]), **kw)
            arrays[(arm, v)] = np.asarray(ln2.get_ydata(), dtype=float)
        ln.set_label(f"{v} ({index[v]})")
        handles.append(ln)
    for ax in (axa, axb, axc):
        ax.set_xticks(x, [TICK[lv] for lv in LEVELS])
        ax.yaxis.set_major_formatter(I.num())
        ax.set_xlabel("Training pairs")
    axa.set_ylim(*acc_ylim(series))
    axa.set_ylabel(r"Accuracy (\%)")
    axa.set_title("(a) Held-out preference accuracy", loc="left")
    axb.set_ylim(0, 75)
    axb.set_ylabel(r"Score (\%)")
    axb.set_title("(b) With terminals", loc="left")
    axc.set_title("(c) Without terminals", loc="left")
    axc.tick_params(labelleft=False)
    fig.legend(handles=handles, loc="outside lower center", ncol=2, handlelength=2.4, columnspacing=1.2)
    I.save(fig, path, png, creator="iqlpref results/paper/render_prelim.py --target icml")
    plt.close(fig)


def icml_full(series, index, path, png, arrays):
    """Layout (B), full width: the proposal's layout in one row -- (a) accuracy, then one panel per
    dataset with the score with terminals (coral, dashed, open) and without (teal, solid, filled)."""
    import icml_style as I
    plt = I.style()
    fig = plt.figure(figsize=(I.TEXT_W, H_FULL), layout="constrained")
    gs = fig.add_gridspec(1, 5, width_ratios=[1.12, 1, 1, 1, 1])
    axa = fig.add_subplot(gs[0, 0])
    axes = [fig.add_subplot(gs[0, 1])]
    axes += [fig.add_subplot(gs[0, k], sharey=axes[0]) for k in (2, 3, 4)]
    x = np.arange(len(LEVELS))
    dhandles, thandles = [], []
    for v in VARIANTS:
        col, mk, ls = I.DATASET_STYLE[v]
        ln, = axa.plot(x, _y(series[v]["acc"]), color=col, marker=mk, ls=ls, mec=col, mfc=col, label=v)
        arrays[("acc", v)] = np.asarray(ln.get_ydata(), dtype=float)
        dhandles.append(ln)
    for k, (ax, v) in enumerate(zip(axes, VARIANTS)):
        for arm, col, ls, mfc, lab in (("with", I.WITH_COLOR, "--", "white", "with terminals"),
                                       ("without", I.WITHOUT_COLOR, "-", I.WITHOUT_COLOR, "without terminals")):
            ln, = ax.plot(x, _y(series[v][arm]), color=col, ls=ls, marker="o", mfc=mfc, mec=col, mew=0.8, label=lab)
            arrays[(arm, v)] = np.asarray(ln.get_ydata(), dtype=float)
            if k == 0:
                thandles.append(ln)
        ax.set_title(f"({'bcde'[k]}) {v} ({index[v]})", loc="left")
        ax.set_ylim(0, 75)
        if k:
            ax.tick_params(labelleft=False)
    for ax in [axa] + axes:
        ax.set_xticks(x, [TICK[lv] for lv in LEVELS])
        ax.yaxis.set_major_formatter(I.num())
        ax.set_xlabel("Training pairs")
    axa.set_ylim(*acc_ylim(series))
    axa.set_ylabel(r"Held-out accuracy (\%)")
    axa.set_title("(a)", loc="left")
    axes[0].set_ylabel(r"Score (\%)")
    fig.legend(handles=dhandles + thandles, loc="outside lower center", ncol=6, handlelength=2.4, columnspacing=1.4)
    I.save(fig, path, png, creator="iqlpref results/paper/render_prelim.py --target icml")
    plt.close(fig)


def repl_inputs(path, log):
    """MR on the replication's sparsity ladder, from the scoring snapshot (extract_scoring.py):
    (std, cand, accuracy by unit, index) or None.  L10 there is the mean of evaluations 191-200, the
    registered score; MR's replication sparsity reading is made (§14.201), and the gate is checked."""
    if not os.path.exists(path):
        log(f"  (C) skipped: {os.path.relpath(path)} not found (it comes with the §14.221 re-extraction)")
        return None
    import render_scoring as RSC
    import repl_readout as RP
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import replication as Y
    sys.argv = _argv
    snap = json.load(open(path))
    if "MR" not in RSC.registered_read()[("repl", "sparsity")]:
        log("  (C) skipped: MR's replication sparsity reading is not recorded as made")
        return None
    conds, _ = RSC.rebuild(snap)
    rp = [c for c in conds if c["study"] == "repl"]
    cells = RSC.as_cells(rp, "L10", unit_of=lambda s: s - RP.OFFSET)
    named = {c["name"]: cells[(c["group"], c["key"])] for c in rp}
    std, cand, _, _ = RP.arrange(named, Y)
    acc = RP.rekey_accuracy({tuple(a["key"][:3]) + (int(a["key"][3]),): a["value"] if a["value"] is not None
                             else a["reason"] for a in snap["accuracy_repl"]})
    index = {v: (cand.get((v, "MR", Q.FULL)) or {}).get("index") for v in VARIANTS}
    return std, cand, acc, index, snap["meta"]


def trivial_leak_onecol(anchor, ctrl, gwin, winners, log):
    """Table 1 for ICML (§14.242 item 3): one tabular, two panels.  (a) the trivial-reward contrast
    with terminals, the SD on a second row per reward in \\footnotesize (§14.224's option 2, chosen
    2026-12-20); (b) the leak control, large-diverse without terminals.  The same cells and numbers
    as tab_prelim_trivial and tab_prelim_leak."""
    def ms(c):
        m = stats(c)
        return None if m is None else m
    rows = ["  \\multicolumn{5}{@{}l}{(a) With terminals, full data} \\\\",
            "  \\cmidrule(r){1-5}",
            "  Reward & " + " & ".join(SHORT[v] for v in VARIANTS) + " \\\\", "  \\midrule"]
    for label, get in zip(TRIVIAL_ONECOL, (lambda v: ctrl.get((v, "trivial_zero")),
                                           lambda v: ctrl.get((v, "trivial_mean")),
                                           lambda v: task_r1(anchor, v, lambda s: None),
                                           lambda v: anchor.get((f"antmaze-{v}-v2", "MR")))):
        cs = [ms(get(v)) for v in VARIANTS]
        rows.append(f"  {label} & " + " & ".join("n/a" if c is None else f"${r1(c[0])}$" for c in cs) + " \\\\")
        rows.append("  & " + " & ".join("" if c is None else f"{{\\footnotesize ($\\pm${r1(c[1])})}}" for c in cs) + " \\\\")
        log(f"  (a) {label:18s} " + "  ".join("n/a" if c is None else f"{r1(c[0])} ± {r1(c[1])}" for c in cs))
    v = LEAK_VARIANT
    rows += ["  \\midrule", f"  \\multicolumn{{5}}{{@{{}}l}}{{(b) The leak control: {SHORT[v]}, without terminals, full data}} \\\\",
             "  \\cmidrule(r){1-5}", "  Reward & Index & As run & Leak-free & \\\\", "  \\midrule"]
    for label, orig, lf in (("Motion", ctrl.get((v, "atwin_heuristic")), ctrl.get((v, "leakfree_heuristic"))),
                            ("MR", C.at_winner(ctrl, gwin, winners, v, "MR"), ctrl.get((v, "leakfree_MR")))):
        idx = orig["index"] if orig else None
        rows.append(f"  {label} & {idx} & {pm(orig)} & {pm(lf)} & \\\\")
        log(f"  (b) {label:8s} index {idx}  as run {pm(orig)}  leak-free {pm(lf)}")
    return ("\\begin{tabular}{@{}l r r r r@{}}\n  \\toprule\n" + "\n".join(rows) + "\n  \\bottomrule\n\\end{tabular}\n")


def render_icml(snap, std, cand, acc, gwin, anchor, ctrl, winners, out_dir, copy_dir, scoring, log):
    """Every ICML output; returns {name: info} for the report."""
    import icml_style as I
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(copy_dir, exist_ok=True)
    info, arrays = {}, {}
    index = {v: gwin[f"mr_sweeps/sweep_antmaze_{v.replace('-', '_')}"] for v in VARIANTS}
    series = {v: ladder_series(std, cand, acc, v) for v in VARIANTS}
    figs = [("fig_mr_ladder_onecol.pdf", icml_onecol, series, index),
            ("fig_mr_ladder_full.pdf", icml_full, series, index)]
    rin = repl_inputs(scoring, log) if scoring else None
    if rin is not None:
        rstd, rcand, racc, rindex, rmeta = rin
        log(f"  (C) from {os.path.relpath(scoring)} (extracted {rmeta['extracted_utc']})")
        figs.append(("fig_mr_ladder_repl_full.pdf", icml_full,
                     {v: ladder_series(rstd, rcand, racc, v) for v in VARIANTS}, rindex))
    for name, fn, ser, idx in figs:
        arrays[name] = {}
        pdf = os.path.join(out_dir, name)
        fn(ser, idx, pdf, os.path.join(copy_dir, name.replace(".pdf", ".png")), arrays[name])
        fonts = I.pdf_fonts(pdf)
        info[name] = {"size": I.pdf_size(pdf), "fonts": fonts, "fonts_ok": I.fonts_ok(fonts)}
        for v in VARIANTS:
            log(f"  {name:28s} {v:15s} " + "  ".join(
                f"{k} " + " ".join("n/a" if a is None else r1(a) for a in ser[v][k]) for k in ("acc", "with", "without")))
    tables = {"tab_trivial_onecol.tex": trivial_table(anchor, ctrl, lambda s: None, labels=TRIVIAL_ONECOL,
                                                      heads=tuple(SHORT[v] for v in VARIANTS)),
              "tab_leak_onecol.tex": leak_table(ctrl, gwin, winners, lambda s: None),
              "tab_trivial_leak_onecol.tex": trivial_leak_onecol(anchor, ctrl, gwin, winners, log)}
    for name, body in tables.items():
        with open(os.path.join(out_dir, name), "w") as f:
            f.write(header(snap) + body)
        w = I.tabular_width(body)
        info[name] = {"width_pt": w, "fits": w <= I.COL_PT, "over_pt": max(0.0, w - I.COL_PT)}
    for name in info:
        shutil.copy2(os.path.join(out_dir, name), os.path.join(copy_dir, name))
    return info, arrays


def report_icml(info, log):
    for name, x in info.items():
        if "size" in x:
            w, h = x["size"]
            log(f"  {name}: {w:.2f} x {h:.2f} in; fonts {'ALL Type 1, embedded' if x['fonts_ok'] else 'NOT OK'}")
            for f in x["fonts"]:
                log(f"      {f[0]:40s} {f[1]:8s} {f[2]}")
        else:
            log(f"  {name}: {x['width_pt']:.2f} pt wide under \\small (column {234.88} pt): "
                + ("fits" if x["fits"] else f"TOO WIDE by {x['over_pt']:.2f} pt"))


def same_drawing(pdf_a, pdf_b):
    """True if two PDFs are byte-identical, or draw the same thing.  matplotlib's constrained layout
    sometimes lands a subfigure's background rectangle on -0 instead of 0 (seen in about one run in
    six, with or without this target's changes), which changes the compressed bytes but nothing drawn;
    so the decompressed drawing commands are compared with -0 read as 0, and the fonts must match."""
    import re

    from pypdf import PdfReader
    a, b = open(pdf_a, "rb").read(), open(pdf_b, "rb").read()
    if a == b:
        return True
    import icml_style as I

    def ops(p):
        return [re.sub(rb"(?<![0-9.])-0(?![0-9.])", b"0", pg.get_contents().get_data()) for pg in PdfReader(p).pages]
    return ops(pdf_a) == ops(pdf_b) and I.pdf_fonts(pdf_a) == I.pdf_fonts(pdf_b)


def selftest(snapshot=SNAPSHOT):
    """Both targets from the frozen snapshot: the proposal reproduces its committed files byte for byte;
    every ICML figure plots exactly the proposal's arrays; fonts Type 1 and embedded; sizes exact."""
    import tempfile

    import icml_style as I
    snap = json.load(open(snapshot))
    groups, acc = rebuild(snap)
    winners, gwin = snap["winners"], snap["grid_winners"]
    std, cand, full = Q.assemble(groups["standard"], groups["candidate"], groups["anchor"], groups["ctrl"],
                                 winners, gwin)
    with tempfile.TemporaryDirectory() as d:
        prop = {}
        mr_ladder(std, cand, acc, gwin, os.path.join(d, "fig_prelim_mr_ladder.pdf"), lambda s: None, arrays=prop)
        committed = os.path.join(OUT, "fig_prelim_mr_ladder.pdf")
        if os.path.exists(committed):
            assert same_drawing(committed, os.path.join(d, "fig_prelim_mr_ladder.pdf")), "the proposal figure changed"
        info, arrays = render_icml(snap, std, cand, acc, gwin, groups["anchor"], groups["ctrl"], winners,
                                   os.path.join(d, "icml"), os.path.join(d, "copy"), None, lambda s: None)
        for name in ("fig_mr_ladder_onecol.pdf", "fig_mr_ladder_full.pdf"):
            a = arrays[name]
            assert set(a) == set(prop), (name, set(prop) ^ set(a))
            for k in prop:
                assert np.array_equal(a[k], prop[k], equal_nan=True), (name, k, a[k], prop[k])
            assert info[name]["fonts_ok"], (name, info[name]["fonts"])
            w, h = info[name]["size"]
            want = (I.COL_W, H_ONECOL) if "onecol" in name else (I.TEXT_W, H_FULL)
            assert abs(w - want[0]) < 1e-3 and abs(h - want[1]) < 1e-3, (name, w, h)
            assert os.path.exists(os.path.join(d, "copy", name.replace(".pdf", ".png")))
        t = open(os.path.join(d, "icml", "tab_trivial_onecol.tex")).read()
        assert t.startswith("% Generated by") and "m-play & m-div & l-play & l-div" in t and "Task ($-1$/step)" in t
        prop_t = trivial_table(groups["anchor"], groups["ctrl"], lambda s: None)
        assert [r.split("&", 1)[1] for r in prop_t.splitlines() if "\\pm" in r] == \
            [r.split("&", 1)[1] for r in t.splitlines() if "\\pm" in r], "the one-column table's numbers differ"
        assert info["tab_leak_onecol.tex"]["width_pt"] > 0
        # the merged Table 1 (§14.242 item 3): the same means and SDs as the two tables, and it fits
        import re
        m = open(os.path.join(d, "icml", "tab_trivial_leak_onecol.tex")).read()
        nums = lambda txt: re.findall(r"[0-9]+\.[0-9]", txt)
        want = [x for r in prop_t.splitlines() if "\\pm" in r for x in nums(r.split("&", 1)[1])]
        got_a = m.split("(b) The leak control")[0]
        mean_rows = [r for r in got_a.splitlines() if r.strip().startswith(TRIVIAL_ONECOL)]
        sd_rows = [r for r in got_a.splitlines() if "footnotesize" in r]
        got = [x for mr, sr in zip(mean_rows, sd_rows) for pair in zip(nums(mr), nums(sr)) for x in pair]
        assert got == want, (got, want)
        leak = leak_table(groups["ctrl"], gwin, winners, lambda s: None)
        assert nums(m.split("(b) The leak control")[1]) == [x for r in leak.splitlines() if "\\pm" in r
                                                             for x in nums(r.split("&", 2)[2])]
        assert info["tab_trivial_leak_onecol.tex"]["fits"]
    print("selftest OK")
    return 0


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=SNAPSHOT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true", help="do not also write results/paper/out/")
    ap.add_argument("--target", choices=("proposal", "icml"), default="proposal",
                    help="icml (handoff §14.223): the ICML floats, at ICML sizes, Times, Type-1 fonts")
    ap.add_argument("--scoring-snapshot", default=SCORING_SNAPSHOT,
                    help="icml: the §14.221 snapshot, for layout (C) (MR on the replication's sparsity ladder)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.snapshot)
    if a.target == "icml" and a.out == OUT:
        a.out = OUT_ICML
    snap = json.load(open(a.snapshot))
    m = snap["meta"]
    print(f"snapshot {os.path.relpath(a.snapshot)}: extracted {m['extracted_utc']} from {m['wandb']}, "
          f"iqlpref {m['iqlpref']['commit'][:7]}{' (dirty)' if m['iqlpref']['dirty'] else ''}")
    groups, acc = rebuild(snap)
    winners, gwin = snap["winners"], snap["grid_winners"]
    std, cand, full = Q.assemble(groups["standard"], groups["candidate"], groups["anchor"], groups["ctrl"],
                                 winners, gwin)
    res, use, uwhy, _ = Q.run(m["axis"], std, cand, full, groups["ctrl"], acc)
    if uwhy:
        raise SystemExit("usability check not read: " + "; ".join(uwhy))
    if a.target == "icml":
        print(f"\nICML target -> {a.out}" + ("" if a.no_copy else f" (copy and PNG previews in {os.path.relpath(COPY_ICML)})"))
        copy_dir = COPY_ICML if not a.no_copy else os.path.join(a.out, "_previews")
        info, _ = render_icml(snap, std, cand, acc, gwin, groups["anchor"], groups["ctrl"], winners, a.out,
                              copy_dir, a.scoring_snapshot, print)
        report_icml(info, print)
        return 0
    read = [f for f in Q.FAMILIES if (res.get(f) or {}).get("status") == "READ"]
    os.makedirs(a.out, exist_ok=True)
    out = {}

    def log(s):
        print(s)

    print("\nfig_prelim_mr_ladder.pdf")
    mr_ladder(std, cand, acc, gwin, os.path.join(a.out, "fig_prelim_mr_ladder.pdf"), log)
    print("\ntab_prelim_trivial.tex")
    out["tab_prelim_trivial.tex"] = trivial_table(groups["anchor"], groups["ctrl"], log)
    print(f"\ntab_prelim_verdicts.tex  (families read: {', '.join(read)})")
    out["tab_prelim_verdicts.tex"] = verdicts_table(res, read, log, stacked=len(read) > 2)
    out["tab_prelim_verdicts_mr_pt.tex"] = verdicts_table(res, [f for f in ("MR", "PT") if f in read],
                                                          lambda s: None, stacked=False)
    print(f"\ntab_prelim_leak.tex  ({LEAK_VARIANT})")
    out["tab_prelim_leak.tex"] = leak_table(groups["ctrl"], gwin, winners, log)
    for name, body in out.items():
        with open(os.path.join(a.out, name), "w") as f:
            f.write(header(snap) + body)
    names = ["fig_prelim_mr_ladder.pdf"] + list(out)
    if not a.no_copy and os.path.abspath(a.out) != os.path.abspath(COPY):
        os.makedirs(COPY, exist_ok=True)
        for n in names:
            shutil.copy2(os.path.join(a.out, n), os.path.join(COPY, n))
    print(f"\nwrote {', '.join(names)} to {a.out}" + ("" if a.no_copy else f" (copy in {os.path.relpath(COPY)})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

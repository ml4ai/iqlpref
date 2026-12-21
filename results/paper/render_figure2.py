#!/usr/bin/env python
"""render_figure2.py -- ICML Figure 2, the replication (gp_reward-priors HANDOFF §14.242 item 5; built §14.246).
Never touches W&B: the committed snapshot_scoring.json only (its L10 per seed is the registered score).

Eight panels, two rows (sparsity, label noise) x four columns (MR, PT, NMR, averaging MR ensemble).  Each
panel: the score along the ladder, full data first, WITH terminals (coral, dashed, open markers) and WITHOUT
(teal, solid, filled), pooled over the replication's usable datasets (medium-play, medium-diverse, large-play:
3 x 10 seeds = 30 units).  The band around each line is the exact stratified 95% bootstrap interval of the
pooled mean (exp_readout.stratified_exact, seeds resampled within dataset -- §14.5's interval).  Grey lines:
the trivial references at full data, pooled the same way -- the zero and the mean-constant reward WITHOUT
terminals (the replication ran its references without terminals only).  A shared y-axis per row, a shared
legend underneath, no title inside the graphic (ICML).

    fig_replication_full.pdf            the figure (6.75 in wide)
    fig_replication_full_datasets.pdf   the same with each usable dataset's line, thin, behind the pooled ones
to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/ (with PNG previews).

    python results/paper/render_figure2.py [--snapshot PATH] [--out DIR] [--no-copy]
    python results/paper/render_figure2.py --selftest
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
FAM_TEX = {"MR": "MR", "PT": "PT", "NMR": "NMR", "ENS_MEAN": "Averaging MR ensemble"}
HEIGHT = 3.2                                               # in
LADDER = {"sparsity": (("full", "r128", "r64", "r32", "r16"), ("full", "128", "64", "32", "16"), "Training pairs"),
          "noise": (("full", "n01", "n02", "n03", "n04", "n045"), ("0", "10", "20", "30", "40", "45"),
                    r"Labels flipped (\%)")}


def cells(snap):
    """std, cand {(variant, METHOD, level)}, ctrl {(variant, kind)}, usable [variant] -- the replication's
    cells as repl_readout arranges them, scored by L10 (units 1-10)."""
    import render_scoring as RSC
    import repl_readout as RP
    import rq1_readout as Q
    _argv, sys.argv = sys.argv, [sys.argv[0]]
    import replication as Y
    sys.argv = _argv
    conds, _ = RSC.rebuild(snap)
    rp = [c for c in conds if c["study"] == "repl"]
    cs = RSC.as_cells(rp, "L10", unit_of=lambda s: s - RP.OFFSET)
    named = {c["name"]: cs[(c["group"], c["key"])] for c in rp}
    std, cand, full, ctrl = RP.arrange(named, Y)
    task = {v: full.get((v, "task_reward")) for v in Q.VARIANTS}
    zero = {v: ctrl.get((v, "trivial_zero_noterm")) for v in Q.VARIANTS}
    use, why = Q.usability(task, zero)
    if use is None:
        raise SystemExit("usability not read: " + "; ".join(why))
    return std, cand, ctrl, [v for v in Q.VARIANTS if use[v]["usable"]]


def pooled(cellmap, keys):
    """(mean, lower, upper) x100 of the pooled mean over the given cells (each 10 seeds), exact stratified."""
    import eval_readout as R
    import exp_readout as X
    groups = []
    for k in keys:
        c = cellmap.get(k)
        if R.cell_ready(c):
            return None
        groups.append([c["scores"][s] for s in R.SEEDS])
    units = [u for g in groups for u in g]
    delta, _ = X.unit_delta(units, X.SCORE_LATTICE)
    e = X.stratified_exact(groups, delta)
    return I.points(e["mean"]), I.points(e["lower"]), I.points(e["upper"])


def series(std, cand, ctrl, usable):
    """{(ladder, fam, arm): [(mean, lo, hi) per level]}, {(ladder, fam, arm, variant): [mean per level]},
    {ref: (mean, lo, hi)} -- everything the figure plots."""
    out, per = {}, {}
    for ladder, (lvls, _, _) in LADDER.items():
        import rq1_readout as Q
        key = [Q.FULL if lv == "full" else lv for lv in lvls]
        for fam in FAMS:
            for arm, cm in (("with", std), ("without", cand)):
                out[(ladder, fam, arm)] = [pooled(cm, [(v, fam, lv) for v in usable]) for lv in key]
                for v in usable:
                    per[(ladder, fam, arm, v)] = [I.points(np.mean([cm[(v, fam, lv)]["scores"][s] for s in range(1, 11)]))
                                                  for lv in key]
    refs = {"zero": pooled(ctrl, [(v, "trivial_zero_noterm") for v in usable]),
            "constant": pooled(ctrl, [(v, "trivial_mean_noterm") for v in usable])}
    return out, per, refs


def draw(S, per, refs, path, png, with_datasets=False):
    plt = I.style()
    fig, axes = plt.subplots(2, 4, figsize=(I.TEXT_W, HEIGHT), sharey="row", layout="constrained")
    plotted = {}
    for r, ladder in enumerate(LADDER):
        lvls, ticks, xlabel = LADDER[ladder]
        x = np.arange(len(lvls))
        for c, fam in enumerate(FAMS):
            ax = axes[r, c]
            for arm, col, ls, mfc, lab in (("with", I.WITH_COLOR, "--", "white", "with terminals"),
                                           ("without", I.WITHOUT_COLOR, "-", I.WITHOUT_COLOR, "without terminals")):
                s = S[(ladder, fam, arm)]
                m = np.array([np.nan if p is None else p[0] for p in s])
                lo = np.array([np.nan if p is None else p[1] for p in s])
                hi = np.array([np.nan if p is None else p[2] for p in s])
                if with_datasets:
                    for k, val in per.items():
                        if k[:3] == (ladder, fam, arm):
                            ax.plot(x, val, color=col, lw=0.4, alpha=0.45, ls=ls, zorder=1)
                ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0, zorder=2)
                ln, = ax.plot(x, m, color=col, ls=ls, marker="o", mfc=mfc, mec=col, mew=0.8, label=lab, zorder=3)
                plotted[(ladder, fam, arm)] = np.asarray(ln.get_ydata(), dtype=float)
            for ref, ls in (("zero", ":"), ("constant", "-.")):
                if refs[ref] is not None:
                    ax.axhline(refs[ref][0], color="#5F5E5A", lw=0.7, ls=ls, zorder=1,
                               label=f"{ref} reward, without terminals")
            ax.set_xticks(x, ticks)
            ax.yaxis.set_major_formatter(I.num())
            ax.set_xlabel(xlabel)
            if r == 0:
                ax.set_title(f"({'abcd'[c]}) {FAM_TEX[fam]}", loc="left")
            else:
                ax.set_title(f"({'efgh'[c]})", loc="left")
            if c == 0:
                ax.set_ylabel(r"Score (\%)")
            ax.set_ylim(bottom=-2.5)                      # the references sit near 0: keep them off the axis line
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, handlelength=2.4, columnspacing=1.4)
    I.save(fig, path, png, creator="iqlpref results/paper/render_figure2.py")
    plt.close(fig)
    return plotted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=SNAPSHOT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.snapshot)
    snap = json.load(open(a.snapshot))
    std, cand, ctrl, usable = cells(snap)
    S, per, refs = series(std, cand, ctrl, usable)
    os.makedirs(a.out, exist_ok=True)
    copy = COPY if not a.no_copy else a.out
    os.makedirs(copy, exist_ok=True)
    print(f"usable datasets: {', '.join(usable)}; references (without terminals, full data): "
          + ", ".join(f"{k} {v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]" for k, v in refs.items()))
    for ladder in LADDER:
        for fam in FAMS:
            for arm in ("with", "without"):
                print(f"  {ladder:8s} {fam:9s} {arm:8s} " + "  ".join(
                    "n/a" if p is None else f"{p[0]:.1f} [{p[1]:.1f}, {p[2]:.1f}]" for p in S[(ladder, fam, arm)]))
    for name, wd in (("fig_replication_full.pdf", False), ("fig_replication_full_datasets.pdf", True)):
        pdf = os.path.join(a.out, name)
        draw(S, per, refs, pdf, os.path.join(copy, name.replace(".pdf", ".png")), with_datasets=wd)
        f = I.pdf_fonts(pdf)
        w, h = I.pdf_size(pdf)
        print(f"  {name}: {w:.2f} x {h:.2f} in; fonts {'ALL Type 1, embedded' if I.fonts_ok(f) else 'NOT OK'}: "
              + ", ".join(sorted({x[0] for x in f})))
        if not a.no_copy:
            shutil.copy2(pdf, os.path.join(copy, name))
    return 0


def selftest(snapshot=SNAPSHOT):
    import tempfile
    snap = json.load(open(snapshot))
    std, cand, ctrl, usable = cells(snap)
    S, per, refs = series(std, cand, ctrl, usable)
    # the plotted pooled means equal the cells' own means, recomputed from the snapshot's runs directly
    runs = {}
    for r in snap["runs"]:
        runs.setdefault(r["sweep"], {})[r["seed"]] = 100 * float(np.mean(r["tail"]))
    for ladder, (lvls, _, _) in LADDER.items():
        import rq1_readout as Q
        for fam in FAMS:
            for arm, cm in (("with", std), ("without", cand)):
                for i, lv in enumerate(lvls):
                    vals = [runs[cm[(v, fam, Q.FULL if lv == "full" else lv)]["sweep"]][s]
                            for v in usable for s in range(101, 111)]
                    assert abs(S[(ladder, fam, arm)][i][0] - np.mean(vals)) < 1e-9, (ladder, fam, arm, lv)
                    assert S[(ladder, fam, arm)][i][1] <= S[(ladder, fam, arm)][i][0] <= S[(ladder, fam, arm)][i][2]
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "f.pdf")
        plotted = draw(S, per, refs, pdf, None)
        for k, s in S.items():
            assert np.allclose(plotted[k], [p[0] for p in s]), k
        assert I.fonts_ok(I.pdf_fonts(pdf))
        w, h = I.pdf_size(pdf)
        assert abs(w - I.TEXT_W) < 1e-3 and abs(h - HEIGHT) < 1e-3
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

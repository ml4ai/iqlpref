#!/usr/bin/env python
"""render_overview.py -- Figure 1 panel (a) of the ICML paper (gp_reward-priors HANDOFF §14.282; built §14.283).
DESCRIPTIVE.  Never touches W&B.

Left: the movement heuristic's policy score WITHOUT terminals at each normalization index 0-7, one line per dataset,
from the original study's seed-0 selection grid (snapshot_grids.json, §14.245) -- the same values as
tab_app_normgrid.tex's without-terminals block, number for number.  Indices 6 and 7, which read the terminals, are
shaded.  Right, on the same scale: the fixed-length-cut control on large-diverse (Table 1(b), §14.86): the
heuristic and MR as run against cut every 1,000 steps only, seeds 1-10 means (render_leak_stats.compute, which
asserts §14.86's numbers).  No caption or title in the PDF.

Asserted: the grid values equal the rendered tab_app_normgrid.tex entries; the cut-control values equal
render_leak_stats' L10 rows; every plotted point equals its value.  Prints each dataset's range at indices 0-5 and
6-7, for the caption.

    fig_overview_a.pdf  to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/

    python results/paper/render_overview.py [--target icml] [--out DIR] [--no-copy]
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

GRIDS = os.path.join(HERE, "snapshot_grids.json")
SCORING = os.path.join(HERE, "snapshot_scoring.json")
NORMGRID_TEX = os.path.join(HERE, "out", "icml", "tab_app_normgrid.tex")
OUT = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY = os.path.join(HERE, "out", "icml")
VARIANTS = ("medium-play", "medium-diverse", "large-play", "large-diverse")
SHORT = {"medium-play": "m-play", "medium-diverse": "m-div", "large-play": "l-play", "large-diverse": "l-div"}
HEIGHT = 1.65


def grid_points(grids):
    """{dataset: [score at index 0..7, points]} from the heuristic's seed-0 no-terminals grid."""
    g = {x["dataset"]: x for x in grids if x["kind"] == "noterm_heuristic"}
    out = {}
    for v in VARIANTS:
        sc = {r["normalize_reward"]: r["score"] for r in g[v]["runs"]}
        assert sorted(sc) == list(range(8)) and all(s is not None for s in sc.values()), (v, sc)
        out[v] = [I.points(sc[k]) for k in range(8)]
    return out


def normgrid_table_values(path=NORMGRID_TEX):
    """{dataset: [8 values]} from the rendered appendix table's without-terminals block."""
    rows = {}
    for line in open(path):
        m = re.match(r"\s*([0-7])(?:\$\^\\ast\$)? & ([0-9.]+) & ([0-9.]+) & ([0-9.]+) & ([0-9.]+) \\\\", line)
        if m:
            rows[int(m.group(1))] = [float(x) for x in m.groups()[1:]]
    assert sorted(rows) == list(range(8)), rows
    return {v: [rows[k][i] for k in range(8)] for i, v in enumerate(VARIANTS)}


def cut_control(snap):
    """{"Motion": (as run, cut), "MR": (as run, cut)} in points, seeds 1-10 means at L10 (Table 1(b))."""
    import render_leak_stats as L
    C = L.compute(snap)
    return {lab: (C["leak"][lab]["L10"]["a"], C["leak"][lab]["L10"]["b"]) for lab in ("Motion", "MR")}


def draw(G, cut, path):
    plt = I.style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(I.COL_W, HEIGHT), sharey=True, layout="constrained",
                                 gridspec_kw={"width_ratios": [2.5, 1]})
    x = np.arange(8)
    ax.axvspan(5.5, 7.5, color="#E8E6E0", lw=0, zorder=0)
    ax.text(6.5, 54, "reads the\nterminals", ha="center", va="top", fontsize=6.5, color="#444441")
    plotted = {}
    for v in VARIANTS:
        col, mk, ls = I.DATASET_STYLE[v]
        ln, = ax.plot(x, G[v], color=col, marker=mk, ls=ls, mfc=col, mec=col, ms=2.8, label=SHORT[v], zorder=3)
        plotted[v] = np.asarray(ln.get_ydata(), dtype=float)
    ax.set_xticks(x, [str(k) for k in x])
    ax.set_xlim(-0.4, 7.5)
    ax.set_ylim(-2.5, 55)
    ax.yaxis.set_major_formatter(I.num())
    ax.set_xlabel("Normalization index")
    ax.set_ylabel(r"Score (\%)")
    ax.legend(loc="upper left", ncol=2, handlelength=2.0, columnspacing=0.9, borderaxespad=0.3, labelspacing=0.25)
    for i, lab in enumerate(("Motion", "MR")):
        a, b = cut[lab]
        bx.plot([i, i], [a, b], color="#888780", lw=0.7, zorder=1)
        p1, = bx.plot([i], [a], "o", color=I.WITHOUT_COLOR, ms=3.4, zorder=3, label="as run" if i == 0 else None)
        p2, = bx.plot([i], [b], "o", mfc="white", mec=I.WITHOUT_COLOR, mew=0.8, ms=3.4, zorder=3,
                      label="cut at 1{,}000" if i == 0 else None)
        plotted[(lab, "as run")] = float(p1.get_ydata()[0])
        plotted[(lab, "cut")] = float(p2.get_ydata()[0])
    bx.set_xticks([0, 1], ["Motion", "MR"])
    bx.set_xlim(-0.6, 1.6)
    bx.set_xlabel("l-div")
    bx.tick_params(axis="y", labelleft=False)
    bx.legend(loc="upper center", handlelength=1.0, borderaxespad=0.3, labelspacing=0.25, handletextpad=0.4)
    I.save(fig, path, creator="iqlpref results/paper/render_overview.py")
    plt.close(fig)
    return plotted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=("icml",), default="icml")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    a = ap.parse_args()
    G = grid_points(json.load(open(GRIDS))["grids"])
    T = normgrid_table_values()
    for v in VARIANTS:
        assert all(abs(round(g, 1) - t) < 1e-9 for g, t in zip(G[v], T[v])), (v, G[v], T[v])
    cut = cut_control(json.load(open(SCORING)))
    os.makedirs(a.out, exist_ok=True)
    pdf = os.path.join(a.out, "fig_overview_a.pdf")
    P = draw(G, cut, pdf)
    for v in VARIANTS:
        assert np.allclose(P[v], G[v]), v
    for lab in cut:
        assert abs(P[(lab, "as run")] - cut[lab][0]) < 1e-9 and abs(P[(lab, "cut")] - cut[lab][1]) < 1e-9, lab
    print("asserted: the grid equals tab_app_normgrid.tex; the cut control equals render_leak_stats (Table 1(b)); "
          "every plotted point equals its value")
    print("ranges (points), seed-0 grid without terminals:")
    for v in VARIANTS:
        lo5, hi5 = min(G[v][:6]), max(G[v][:6])
        lo7, hi7 = min(G[v][6:]), max(G[v][6:])
        print(f"  {v:15s} indices 0-5: {lo5:.1f} to {hi5:.1f}   indices 6-7: {lo7:.1f} to {hi7:.1f}")
    print(f"  all datasets    indices 0-5: at most {max(max(G[v][:6]) for v in VARIANTS):.1f}   indices 6-7: "
          f"{min(min(G[v][6:]) for v in VARIANTS):.1f} to {max(max(G[v][6:]) for v in VARIANTS):.1f}")
    for lab, (r, c) in cut.items():
        print(f"  cut control, l-div, {lab:6s} as run {r:.1f}  cut at 1,000 {c:.1f}")
    fonts = I.pdf_fonts(pdf)
    w, h = I.pdf_size(pdf)
    print(f"  fig_overview_a.pdf: {w:.2f} x {h:.2f} in; fonts {sorted(fonts)}; Type 1 only: {I.fonts_ok(fonts)}")
    assert I.fonts_ok(fonts)
    if not a.no_copy:
        os.makedirs(COPY, exist_ok=True)
        shutil.copy2(pdf, os.path.join(COPY, "fig_overview_a.pdf"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

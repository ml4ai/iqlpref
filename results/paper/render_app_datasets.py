#!/usr/bin/env python
"""render_app_datasets.py -- the dataset statistics, appendix A (gp_reward-priors HANDOFF §14.255 item 1; built §14.259).
DESCRIPTIVE.  Never touches W&B.

Sources:
  exp/dataset_stats.json      the box's results/dataset_stats.py (raw D4RL arrays and qlearning_dataset; box-generated,
                              untracked).  Lines before the JSON (gym's own prints) are skipped.
  gp_reward-priors/data/antmaze/<v>/   the preference files: *_pref.hdf5 (1,000 pairs, ties as [0.5, 0.5]),
                              *_pref_nt.hdf5 (tie-free), eval/seed_<s>/*_pref_{train,val,test}_<s>.hdf5 (seeds 1-10;
                              the replication's seeds 101-110 have only their validation split on the Mac).
Asserted: the non-tie counts against tab_app_labels and each _pref_nt file (512 / 712 / 363 / 734); the terminal
shares against §14.82's test 1 (0.98 / 0.20 / 1.25 / 0.62 %); the terminal counts against exp/goal_check.txt; the
one-step shares against exp/leak_measure.txt (0.94 / 0.18 / 1.16 / 0.55 %); rewards = terminals on every dataset;
every terminal-cut one-step segment is a terminal; the split sizes identical over seeds 1-10, and the validation
size identical over 101-110.

    tab_app_datasets.tex  to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/

    python results/paper/render_app_datasets.py [--out DIR] [--no-copy]
"""

import argparse
import json
import os
import re
import shutil
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.path.dirname(RESULTS)
sys.path.insert(0, HERE)

import icml_style as I                                     # noqa: E402

STATS = os.path.join(ROOT, "exp", "dataset_stats.json")
DATA = os.path.join(ROOT, "gp_reward-priors", "data", "antmaze")
LABELS = os.path.join(HERE, "out", "icml", "tab_app_labels.tex")
GOAL_CHECK = os.path.join(ROOT, "exp", "goal_check.txt")
LEAK = os.path.join(ROOT, "exp", "leak_measure.txt")
OUT = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY = os.path.join(HERE, "out", "icml")
VARIANTS = ("medium-play", "medium-diverse", "large-play", "large-diverse")
SHORT = {"medium-play": "m-play", "medium-diverse": "m-div", "large-play": "l-play", "large-diverse": "l-div"}
TERM_SHARE = {"medium-play": 0.98, "medium-diverse": 0.20, "large-play": 1.25, "large-diverse": 0.62}   # §14.82, %
ONE_STEP = {"medium-play": 0.94, "medium-diverse": 0.18, "large-play": 1.16, "large-diverse": 0.55}     # leak_measure, %
NONTIE = {"medium-play": 512, "medium-diverse": 712, "large-play": 363, "large-diverse": 734}


def load_stats(path=STATS):
    text = open(path).read()
    return json.loads(text[text.index("{"):])


def prefs(v):
    d = os.path.join(DATA, f"antmaze-{v}-v2")
    L = h5py.File(os.path.join(d, f"antmaze-{v}-v2_pref.hdf5"))["labels"][:]
    ties = int(np.sum((L[:, 0] == 0.5) & (L[:, 1] == 0.5)))
    assert set(map(tuple, L.tolist())) <= {(0.0, 1.0), (1.0, 0.0), (0.5, 0.5)}
    nt = h5py.File(os.path.join(d, f"antmaze-{v}-v2_pref_nt.hdf5"))["labels"].shape[0]
    sizes = {tuple(h5py.File(os.path.join(d, "eval", f"seed_{s}", f"antmaze-{v}-v2_pref_{k}_{s}.hdf5"))["labels"].shape[0]
                   for k in ("train", "val", "test")) for s in range(1, 11)}
    vals = {h5py.File(os.path.join(d, "eval", f"seed_{s}", f"antmaze-{v}-v2_pref_val_{s}.hdf5"))["labels"].shape[0]
            for s in range(101, 111)}
    assert len(sizes) == 1, (v, sizes)
    assert len(vals) == 1, (v, vals)
    (tr, va, te), = sizes
    assert vals == {va}, (v, vals, va)
    assert tr + va + te == nt, (v, tr, va, te, nt)
    return {"pairs": int(L.shape[0]), "ties": ties, "nontie": int(L.shape[0]) - ties, "nt_file": nt,
            "split": (tr, va, te)}


def labels_table():
    out = {}
    for line in open(LABELS):
        m = re.match(r"\s*(m-play|m-div|l-play|l-div) & (\d+) &", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def goal_check_terminals():
    out = {}
    for line in open(GOAL_CHECK):
        m = re.match(r"=== antmaze-(\S+)-v2: (\d+) transitions, (\d+) rewarded, (\d+) terminals", line)
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(4)))
    return out


def leak_one_step():
    out, cur = {}, None
    for line in open(LEAK):
        m = re.match(r"=== antmaze-(\S+)-v2:", line)
        if m:
            cur = m.group(1)
        m = re.search(r"length-1 segments: ([0-9.]+)% of transitions", line)
        if m and cur and cur not in out:
            out[cur] = float(m.group(1))
    return out


def compute():
    S = load_stats()
    lab, gc, ls = labels_table(), goal_check_terminals(), leak_one_step()
    out = {}
    for v in VARIANTS:
        s, p = S[v], prefs(v)
        assert s["rewards_equal_terminals"], v
        assert p["nontie"] == NONTIE[v] == p["nt_file"] == lab[SHORT[v]], (v, p, lab)
        assert round(100 * s["terminal_share"], 2) == TERM_SHARE[v], (v, s["terminal_share"])
        assert gc[v] == (s["rows"], s["terminals"]), (v, gc[v])
        assert round(100 * s["split_one_step_share_of_transitions"], 2) == ONE_STEP[v] == ls[v], (v, s, ls[v])
        assert s["split_one_step"] == s["split_one_step_terminal"], v
        out[v] = {**s, **p}
    return out


def n(x):
    return f"{x:,}".replace(",", "{,}")


def table(C):
    def row(label, f):
        return f"  {label} & " + " & ".join(f(C[v]) for v in VARIANTS) + " \\\\"
    rows = [row("Transitions (logged)", lambda c: n(c["rows"])),
            row("Transitions (IQL)", lambda c: n(c["ql_transitions"])),
            row("Logged episodes", lambda c: n(c["episodes"])),
            row("Timeouts", lambda c: n(c["timeouts"])),
            row("Terminals", lambda c: f"{n(c['terminals'])} ({100 * c['terminal_share']:.2f}\\%)"),
            row("Terminals (IQL)", lambda c: n(c["ql_terminals"])),
            row("Runs of terminals", lambda c: n(c["terminal_runs"]["count"])),
            row("\\quad mean length", lambda c: f"{c['terminal_runs']['mean']:.1f}"),
            row("\\quad maximum length", lambda c: n(c["terminal_runs"]["max"])),
            row("One-step segments", lambda c: f"{n(c['split_one_step'])} ({100 * c['split_one_step_share_of_transitions']:.2f}\\%)"),
            "  \\midrule",
            row("Preference pairs", lambda c: n(c["pairs"])),
            row("\\quad ties", lambda c: n(c["ties"])),
            row("\\quad non-tie", lambda c: n(c["nontie"])),
            row("Train / val.\\ / test", lambda c: " / ".join(str(x) for x in c["split"]))]
    return ("\\begin{tabular}{@{}l r r r r@{}}\n  \\toprule\n  & " + " & ".join(SHORT[v] for v in VARIANTS) +
            " \\\\\n  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n"
            "  \\multicolumn{5}{@{}l}{\\footnotesize Terminals mark exactly the rewarded (goal) steps. IQL: after "
            "\\texttt{qlearning\\_dataset}, which drops each timeout step.} \\\\\n"
            "  \\multicolumn{5}{@{}l}{\\footnotesize One-step segments: of the segments cut at terminals and every "
            "1{,}000 steps (all terminals), share of IQL transitions.} \\\\\n"
            "  \\multicolumn{5}{@{}l}{\\footnotesize Splits: tie-free, per evaluation seed; identical for every seed.} \\\\\n"
            "\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    a = ap.parse_args()
    C = compute()
    print("asserted: non-tie counts (tab_app_labels, _pref_nt), terminal shares (§14.82), terminal counts (goal_check), "
          "one-step shares (leak_measure), rewards = terminals, one-step segments all terminals, splits constant over seeds")
    for v in VARIANTS:
        c = C[v]
        print(f"  {v:15s} rows {c['rows']} ql {c['ql_transitions']} episodes {c['episodes']} timeouts {c['timeouts']} "
              f"terminals {c['terminals']} ({100 * c['terminal_share']:.2f}%) ql {c['ql_terminals']}  runs {c['terminal_runs']}  "
              f"one-step {c['split_one_step']}  pairs {c['pairs']} ties {c['ties']} non-tie {c['nontie']} split {c['split']}")
    body = table(C)
    head = ("% Generated by iqlpref results/paper/render_app_datasets.py from exp/dataset_stats.json (box, "
            "results/dataset_stats.py) and the preference files. Do not edit by hand.\n")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "tab_app_datasets.tex"), "w").write(head + body)
    if not a.no_copy:
        os.makedirs(COPY, exist_ok=True)
        shutil.copy2(os.path.join(a.out, "tab_app_datasets.tex"), os.path.join(COPY, "tab_app_datasets.tex"))
    w = I.tabular_width(body)
    print(f"  tab_app_datasets.tex: {w:.2f} pt under \\small; full width {I.TEXT_W * 72.27:.2f}: "
          + ("fits" if w <= I.TEXT_W * 72.27 else "TOO WIDE") + f"; column {I.COL_W * 72.27 if hasattr(I, 'COL_W') else 234.88:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

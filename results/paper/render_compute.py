#!/usr/bin/env python
"""render_compute.py -- the compute table, appendix D (gp_reward-priors HANDOFF §14.255 item 3; §14.261-§14.262).
DESCRIPTIVE.  Never touches W&B: results/paper/snapshot_compute.json (results/compute_listing.py extract; a
lightweight listing, no run config or summary), aggregated by compute_listing.aggregate.

Rows group compute_listing's categories under the paper's labels.  Runs listed (all states), run-hours (wall clock,
createdAt to heartbeatAt) and GPU-hours ESTIMATED as each run's share of min(N(t), 6).  The 2x2 row is projected to its
3,520 runs; the last row is the total with that projection.  "Other" holds the arms and runs outside this paper (the
held BNN and ensemble-CVaR arms, Study 2's alignment selection, ad hoc and unmatched runs; the BNN reward models).
Asserted: the rows partition the listing (every category in exactly one row; the row sums equal the listing's totals),
and the totals equal §14.261's (15,480 runs; 69,549 run-h; 15,068 GPU-h; the 2x2 projected at 21,936 and 2,803).

    tab_app_compute.tex  to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/

    python results/paper/render_compute.py [--out DIR] [--no-copy]
"""

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, RESULTS)

import icml_style as I                                     # noqa: E402
import compute_listing as C                                # noqa: E402

OUT = os.path.expanduser("~/Research/loren/icml2027/figures/generated")
COPY = os.path.join(HERE, "out", "icml")
IQL_ROWS = (("Original: evaluation (ladders, anchors)", ("original",)),
            ("Original: controls and ablations", ("original_controls",)),
            ("Original: selection grids", ("selection_seed0",)),
            ("Replication", ("replication",)),
            ("Replication: normalization test", ("normtest",)),
            ("2 $\\times$ 2 (projected)", ("2x2",)),
            ("Other", ("held", "addsel", "no_sweep", "unmatched")))
RM_ROWS = (("Selection trials (MR, PT, NMR)", tuple((p, "selection sweeps") for p in ("MR-training", "PT-training", "NMR-training"))),
           ("Trained models (MR, PT, NMR)", tuple((p, "trained outside sweeps") for p in ("MR-training", "PT-training", "NMR-training"))),
           ("Other", (("BNN-training", "selection sweeps"), ("BNN-training", "trained outside sweeps"))))
PUBLISHED = {"runs": 15480, "h": 69549, "gpu_h": 15068, "h_2x2": 21936, "gpu_2x2": 2803}   # §14.261


def compute(snap):
    agg, _, _ = C.aggregate(snap)
    used = [("IQL", c) for _, cs in IQL_ROWS for c in cs] + [k for _, ks in RM_ROWS for k in ks]
    assert len(used) == len(set(used)), "a category in two rows"
    assert set(agg) <= set(used), ("categories in no row", set(agg) - set(used))
    h2, g2 = C.project_2x2(agg)
    rows = []
    for section, spec, key in (("IQL", IQL_ROWS, lambda c: ("IQL", c)), ("RM", RM_ROWS, lambda k: k)):
        for label, cs in spec:
            ks = [key(c) for c in cs]
            r = {"label": label, "runs": sum(agg[k]["all"] for k in ks if k in agg),
                 "h": sum(agg[k]["h"] for k in ks if k in agg), "gpu_h": sum(agg[k]["gpu_h"] for k in ks if k in agg)}
            if cs == ("2x2",):
                r.update(listed=dict(r), runs=C.N_2X2, h=h2, gpu_h=g2)
            rows.append((section, r))
    tot = {k: sum(a[k] for a in agg.values()) for k in ("all", "h", "gpu_h")}
    listed = {k: sum(r.get("listed", r)[k] for _, r in rows) for k in ("runs", "h", "gpu_h")}
    assert listed["runs"] == tot["all"] and abs(listed["h"] - tot["h"]) < 1e-6 and abs(listed["gpu_h"] - tot["gpu_h"]) < 1e-6
    assert (tot["all"], round(tot["h"]), round(tot["gpu_h"]), round(h2), round(g2)) == tuple(PUBLISHED.values()), (tot, h2, g2)
    proj = {k: sum(r[k] for _, r in rows) for k in ("runs", "h", "gpu_h")}
    return rows, tot, proj


def n(x):
    return f"{round(x):,}".replace(",", "{,}")


def table(rows, tot, proj, meta):
    out = ["  \\multicolumn{4}{@{}l}{\\textit{IQL runs}} \\\\"]
    prev = "IQL"
    for sec, r in rows:
        if sec != prev:
            out += ["  \\midrule", "  \\multicolumn{4}{@{}l}{\\textit{Reward models}} \\\\"]
            prev = sec
        out.append(f"  \\quad {r['label']} & {n(r['runs'])} & {n(r['h'])} & {n(r['gpu_h'])} \\\\")
    two = next(r for _, r in rows if "listed" in r)["listed"]
    out += ["  \\midrule",
            f"  Logged to date & {n(tot['all'])} & {n(tot['h'])} & {n(tot['gpu_h'])} \\\\",
            f"  With the 2 $\\times$ 2 completed & {n(proj['runs'])} & {n(proj['h'])} & {n(proj['gpu_h'])} \\\\"]
    date = meta["extracted_utc"][:10]
    return ("\\begin{tabular}{@{}l r r r@{}}\n  \\toprule\n  & Runs & Run-hours & GPU-hours (est.) \\\\\n  \\midrule\n"
            + "\n".join(out) + "\n  \\bottomrule\n"
            f"  \\multicolumn{{4}}{{@{{}}l}}{{\\footnotesize One machine, six NVIDIA RTX A6000 GPUs. Runs logged to {date}; "
            f"the 2 $\\times$ 2 had {n(two['runs'])} runs,}} \\\\\n"
            "  \\multicolumn{4}{@{}l}{\\footnotesize projected to 3{,}520 at its finished runs' mean. Run-hours: wall clock. "
            "GPU-hours: each run's} \\\\\n"
            "  \\multicolumn{4}{@{}l}{\\footnotesize share of the busy GPUs, as several runs share one. Selection includes "
            "retired rounds.} \\\\\n"
            "  \\multicolumn{4}{@{}l}{\\footnotesize Other: arms and diagnostics outside this paper, and ad hoc runs.} \\\\\n"
            "\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    a = ap.parse_args()
    snap = json.load(open(C.SNAP))
    rows, tot, proj = compute(snap)
    print("asserted: the rows partition the listing; totals equal §14.261")
    for sec, r in rows:
        print(f"  {sec:3s} {r['label']:42s} {r['runs']:7d} {r['h']:9.0f} {r['gpu_h']:8.0f}")
    print(f"  logged {tot['all']} {tot['h']:.0f} {tot['gpu_h']:.0f};  with the 2x2 completed {proj['runs']} {proj['h']:.0f} {proj['gpu_h']:.0f}")
    body = table(rows, tot, proj, snap["meta"])
    head = (f"% Generated by iqlpref results/paper/render_compute.py from snapshot_compute.json (extracted "
            f"{snap['meta']['extracted_utc']}). Do not edit by hand.\n")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "tab_app_compute.tex"), "w").write(head + body)
    if not a.no_copy:
        os.makedirs(COPY, exist_ok=True)
        shutil.copy2(os.path.join(a.out, "tab_app_compute.tex"), os.path.join(COPY, "tab_app_compute.tex"))
    w = I.tabular_width(body)
    print(f"  tab_app_compute.tex: {w:.2f} pt under \\small; column 234.88, full width {I.TEXT_W * 72.27:.2f}: "
          + ("fits full width" if w <= I.TEXT_W * 72.27 else "TOO WIDE"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

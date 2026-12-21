#!/usr/bin/env python
"""render_verdicts.py -- ICML Table 3, the pre-specified verdicts, in three variants (gp_reward-priors HANDOFF §14.242
item 4; built §14.245).  Never touches W&B.

It reruns the four registered readings -- Study 1 sparsity and noise (§14.101 and before; §14.116, §14.127,
§14.134, §14.143), the replication's sparsity (§14.201) and noise (§14.226) -- from the committed
snapshot_scoring.json with rq1_readout's own code (render_scoring.raw_readings; L10, the registered score; the
family-level rule, §14.106), and ASSERTS that every verdict and every (a)/(b) estimate and p-value equals the
committed readout outputs (results/rq1_readout_latest.txt, rq1_readout_noise_latest.txt,
repl_rq1_readout_latest.txt, repl_rq1n_readout_latest.txt).  A table cannot drift from the registered reading.

Units (icml_style): slopes in points per halving of the training pairs (sparsity) and points per 10% of labels
flipped (noise); (c)'s differences in points.  A failing condition is bolded from the verdict logic (it did not
reject), as tab_prelim_verdicts does.

    tab_verdicts_full.tex      full width: per block the verdict, (a) and (b) with p          (body, 6.75 in)
    tab_verdicts_onecol.tex    one column: the verdict and the failing condition(s) only       (body, 3.25 in)
    tab_verdicts_appendix.tex  full width: every check and condition with its interval and p   (appendix)
to ~/Research/loren/icml2027/figures/generated/ (uncommitted) and results/paper/out/icml/; widths measured.

    python results/paper/render_verdicts.py [--snapshot PATH] [--out DIR] [--no-copy]
    python results/paper/render_verdicts.py --selftest
"""

import argparse
import json
import os
import re
import shutil
import sys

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
FAM_SHORT = {"MR": "MR", "PT": "PT", "NMR": "NMR", "ENS_MEAN": "Ens.\\ mean"}
BLOCKS = (("study1", "sparsity", "Original, sparsity", "rq1_readout_latest.txt"),
          ("study1", "noise", "Original, label noise", "rq1_readout_noise_latest.txt"),
          ("repl", "sparsity", "Replication, sparsity", "repl_rq1_readout_latest.txt"),
          ("repl", "noise", "Replication, label noise", "repl_rq1n_readout_latest.txt"))
PART_LINE = {"manip": "manipulation check", "a": "(a) candidate slope", "b": "(b) candidate - standard",
             "c_zero": "(c) family - zero", "c_mean": "family - mean-constant"}


# --------------------------------------------------------------------------
# the registered readouts' own text (for the assertion)
# --------------------------------------------------------------------------
def parse_readout(text):
    """{fam: {"verdict": str, part: (mean_str, p_str)}} from an rq1_readout / repl_readout rq1 output."""
    out, fam = {}, None
    for line in text.splitlines():
        s = line.strip()
        if s == "RQ1 ON THIS LADDER":
            break
        if s in FAMS:
            fam = s
            out[fam] = {}
            continue
        if fam is None:
            continue
        if s.startswith("VERDICT:"):
            out[fam]["verdict"] = s[len("VERDICT:"):].strip()
            continue
        for part, key in PART_LINE.items():
            if s.startswith(key):
                m = re.search(r"pooled ([+-][0-9.]+) \[[^\]]+\]\s+p = ([0-9.e+-]+)", s)
                if m:
                    out[fam][part] = (m.group(1), m.group(2))
    return out


def tests_of(r):
    """{part: pooled_test dict} for one family's reading."""
    t = {"manip": r["manip"], "a": r.get("a"), "b": r.get("b")}
    c = r.get("c") or {}
    t["c_zero"], t["c_mean"] = c.get("zero"), c.get("mean")
    return t


def assert_matches(res, parsed, where):
    for fam in FAMS:
        r, want = res[fam], parsed[fam]
        assert r["status"] == "READ", (where, fam, r.get("why"))
        assert r["verdict"] == want["verdict"], (where, fam, r["verdict"], want["verdict"])
        for part, t in tests_of(r).items():
            if part not in want or t is None:
                continue
            mean, p = want[part]
            assert f"{t['e']['mean']:+.4f}" == mean, (where, fam, part, t["e"]["mean"], mean)
            assert f"{t['t']['p']:.4g}" == p, (where, fam, part, t["t"]["p"], p)


# --------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------
def fmt_p(p):
    if p >= 0.001:
        return f"{p:.2g}" if p < 0.01 else f"{p:.2f}" if p >= 0.1 else f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


def sv(x, places=1):
    return f"{x:+.{places}f}".replace("-", "$-$") if x < 0 else f"{x:+.{places}f}"


def scale(part, ladder):
    return (lambda x: I.points(x)) if part.startswith("c_") else (lambda x: I.slope_points(x, ladder))


def failing(r):
    """The conditions that did not reject, in order, and whether the manipulation check failed."""
    if not r["manip"]["rejects"]:
        return ["manipulation check"]
    if "a" not in r:
        return ["no usable dataset"]
    return [tag for tag, t in (("(a)", r["a"]), ("(b)", r["b"]), ("(c)", (r.get("c") or {}).get("zero")))
            if t is not None and not t["rejects"]] + \
           (["(c)"] if r.get("c") and not r["c"]["mean"]["rejects"] and r["c"]["zero"]["rejects"] else [])


def verdict_cell(r, bold=True):
    f = failing(r)
    if not f:
        return "sensitive"
    tags = ", ".join(f"\\textbf{{{x}}}" if bold else x for x in f)
    return f"not sensitive: {tags}"


def est_cell(t, part, ladder, with_p=True, interval=False):
    k = scale(part, ladder)
    e = t["e"]
    s = sv(k(e["mean"]))
    if interval:
        s += f" {{\\footnotesize [{sv(k(e['lower']))}, {sv(k(e['upper']))}]}}"
    if with_p:
        s += f", $p = {fmt_p(t['t']['p'])}$"
    return f"{{\\boldmath\\bfseries {s}}}" if not t["rejects"] else s      # \\boldmath: the p in math is bold too


# --------------------------------------------------------------------------
# the three tables
# --------------------------------------------------------------------------
def ladder_word(res):
    import rq1_readout as Q
    v = Q.ladder_verdict({f: r["verdict"] for f, r in res.items()}, res).strip().split(":")[0].split(" on this")[0]
    return v.lower()


def full_table(R, use, log):
    head = "  & " + " & ".join(FAM_TEX[f] for f in FAMS) + " \\\\"
    rows = ["\\begin{tabular}{@{}l l l l l@{}}", "  \\toprule", head, "  \\midrule"]
    for i, (study, ladder, title, _) in enumerate(BLOCKS):
        res = R[(study, ladder)]
        dag = "$^\\dagger$" if study == "repl" else ""
        unit = "points per halving" if ladder == "sparsity" else "points per 10\\% flipped"
        if i:
            rows.append("  \\midrule")
        rows.append(f"  \\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{title}}}{dag} (Hypothesis: {ladder_word(res)}; slopes in {unit})}} \\\\")
        rows.append("  Verdict & " + " & ".join(verdict_cell(res[f]) for f in FAMS) + " \\\\")
        rows.append("  (a) without terminals & " + " & ".join(est_cell(res[f]["a"], "a", ladder) for f in FAMS) + " \\\\")
        rows.append("  (b) without $-$ with & " + " & ".join(est_cell(res[f]["b"], "b", ladder) for f in FAMS) + " \\\\")
        log(f"  {title:26s} " + " | ".join(f"{f}: {failing(res[f]) or 'sensitive'} (a) {I.slope_points(res[f]['a']['e']['mean'], ladder):+.2f} "
                                          f"p {res[f]['a']['t']['p']:.3g} (b) {I.slope_points(res[f]['b']['e']['mean'], ladder):+.2f} "
                                          f"p {res[f]['b']['t']['p']:.3g}" for f in FAMS))
    excl = ", ".join(v for v, u in use.items() if not u["usable"])
    rows += ["  \\bottomrule",
             f"  \\multicolumn{{5}}{{@{{}}l}}{{\\footnotesize $^\\dagger$ {excl} excluded by the usability check (task reward $-$ zero, without terminals).}} \\\\",
             "\\end{tabular}"]
    return "\n".join(rows) + "\n"


def onecol_table(R, use):
    head = "  & " + " & ".join(FAM_SHORT[f] for f in FAMS) + " \\\\"
    rows = ["\\begin{tabular}{@{}l c c c c@{}}", "  \\toprule", head, "  \\midrule"]
    short = {"Original, sparsity": "O sparsity", "Original, label noise": "O noise",
             "Replication, sparsity": "R sparsity", "Replication, label noise": "R noise"}
    for study, ladder, title, _ in BLOCKS:
        res = R[(study, ladder)]
        cells = []
        for f in FAMS:
            fl = failing(res[f])
            cells.append("S" if not fl else ", ".join(f"\\textbf{{{x}}}" for x in fl))
        rows.append(f"  {short[title]}{'$^\\dagger$' if study == 'repl' else ''} & " + " & ".join(cells) + " \\\\")
    excl = ", ".join(v for v, u in use.items() if not u["usable"])
    rows += ["  \\bottomrule",
             f"  \\multicolumn{{5}}{{@{{}}l}}{{\\footnotesize O: the original study; R: the replication. S: sensitive.}} \\\\",
             f"  \\multicolumn{{5}}{{@{{}}l}}{{\\footnotesize Bold: the failing condition. $^\\dagger$ {excl} excluded.}} \\\\",
             "\\end{tabular}"]
    return "\n".join(rows) + "\n"


def appendix_table(R, use):
    parts = (("manip", "Accuracy falls"), ("a", "(a) Without terminals"), ("b", "(b) Without $-$ with"),
             ("c_zero", "(c) $-$ zero"), ("c_mean", "(c) $-$ constant"))
    rows = ["\\begin{tabular}{@{}l l l l l l@{}}", "  \\toprule",
            "  Family & " + " & ".join(lab for _, lab in parts) + " \\\\", "  \\midrule"]
    for i, (study, ladder, title, _) in enumerate(BLOCKS):
        res = R[(study, ladder)]
        if i:
            rows.append("  \\midrule")
        rows.append(f"  \\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{title}}}{'$^\\dagger$' if study == 'repl' else ''} "
                    f"({verdict_word(res)})}} \\\\")
        for f in FAMS:
            t = tests_of(res[f])
            ests = [("n/a" if t[p] is None else est_cell(t[p], p, ladder, with_p=False, interval=True)) for p, _ in parts]
            ps = [("" if t[p] is None else f"{{\\footnotesize $p = {fmt_p(t[p]['t']['p'])}$}}") for p, _ in parts]
            rows.append(f"  {FAM_TEX[f]} & " + " & ".join(ests) + " \\\\")
            fl = failing(res[f])
            rows.append(f"  {{\\footnotesize {'sensitive' if not fl else 'fails ' + ', '.join(fl)}}} & " + " & ".join(ps) + " \\\\")
    excl = ", ".join(v for v, u in use.items() if not u["usable"])
    rows += ["  \\bottomrule",
             f"  \\multicolumn{{6}}{{@{{}}l}}{{\\footnotesize Slopes: points per halving (sparsity), per 10\\% flipped (noise); "
             f"accuracy points for the check.}} \\\\",
             f"  \\multicolumn{{6}}{{@{{}}l}}{{\\footnotesize (c) in points. Bold: did not reject. "
             f"$^\\dagger$ {excl} excluded by usability.}} \\\\",
             "\\end{tabular}"]
    return "\n".join(rows) + "\n"


def verdict_word(res):
    return "Hypothesis: " + ladder_word(res)


def header(snap):
    m = snap["meta"]
    return (f"% Generated by iqlpref results/paper/render_verdicts.py from snapshot_scoring.json (extracted "
            f"{m['extracted_utc']}, iqlpref {m['iqlpref']['commit'][:7]}); verdicts asserted against the registered "
            f"readouts. Do not edit by hand.\n")


def build(snap):
    import render_scoring as RSC
    conds, _ = RSC.rebuild(snap)
    raw = RSC.raw_readings(snap, conds, RSC.registered_read(), "L10")
    R, use_repl = {}, None
    for study, ladder, _, path in BLOCKS:
        res, use = raw[(study, ladder)]
        assert_matches(res, parse_readout(open(os.path.join(RESULTS, path)).read()), f"{study} {ladder}")
        R[(study, ladder)] = res
        if study == "repl":
            use_repl = use
    return R, use_repl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=SNAPSHOT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    snap = json.load(open(a.snapshot))
    R, use = build(snap)
    print("every verdict, (a)/(b)/(c)/check estimate and p equals the registered readouts (asserted)")
    out = {"tab_verdicts_full.tex": full_table(R, use, print), "tab_verdicts_onecol.tex": onecol_table(R, use),
           "tab_verdicts_appendix.tex": appendix_table(R, use)}
    os.makedirs(a.out, exist_ok=True)
    for name, body in out.items():
        open(os.path.join(a.out, name), "w").write(header(snap) + body)
        if not a.no_copy:
            os.makedirs(COPY, exist_ok=True)
            shutil.copy2(os.path.join(a.out, name), os.path.join(COPY, name))
        w = I.tabular_width(body)
        lim = I.COL_PT if "onecol" in name else I.TEXT_W * 72.27
        print(f"  {name}: {w:.2f} pt under \\small; limit {lim:.2f} pt: " + ("fits" if w <= lim else f"TOO WIDE by {w - lim:.2f} pt"))
    return 0


def selftest():
    txt = """MR
  manipulation check, slope of A (all 4 variants): pooled +0.0311 [+0.0264, +0.0359]   p = 9.095e-13 (W+ 820)   REJECTS
  (a) candidate slope of S           pooled +0.0212 [+0.0135, +0.0286]   p = 0.03109 (W+ 549)   does NOT reject
  (b) candidate - standard slope     pooled +0.0275 [+0.0190, +0.0361]   p = 7.02e-05 (W+ 681)   REJECTS
  (c) family - zero                  pooled +0.3234 [+0.3036, +0.3430]   p = 9.095e-13 (W+ 820)   REJECTS
      family - mean-constant         pooled +0.3255 [+0.3081, +0.3426]   p = 9.095e-13 (W+ 820)   REJECTS
  VERDICT: NOT SENSITIVE ((a) the candidate protocol does not respond)
RQ1 ON THIS LADDER
  MR stuff (a) candidate slope of S pooled +9.9999 [+0, +0] p = 0.5
"""
    p = parse_readout(txt)
    assert p["MR"]["verdict"].startswith("NOT SENSITIVE ((a)") and p["MR"]["a"] == ("+0.0212", "0.03109")
    assert p["MR"]["b"] == ("+0.0275", "7.02e-05") and p["MR"]["c_mean"] == ("+0.3255", "9.095e-13")

    def t(m, lo, hi, pv, rej):
        return {"e": {"mean": m, "lower": lo, "upper": hi}, "t": {"p": pv}, "rejects": rej}
    r = {"status": "READ", "verdict": "NOT SENSITIVE ((a) the candidate protocol does not respond)",
         "manip": t(0.0311, 0.0264, 0.0359, 9.095e-13, True), "a": t(0.0212, 0.0135, 0.0286, 0.03109, False),
         "b": t(0.0275, 0.019, 0.0361, 7.02e-05, True),
         "c": {"zero": t(0.3234, 0.3036, 0.343, 9.095e-13, True), "mean": t(0.3255, 0.3081, 0.3426, 9.095e-13, True)}}
    assert failing(r) == ["(a)"] and verdict_cell(r) == "not sensitive: \\textbf{(a)}"
    assert est_cell(r["a"], "a", "sparsity") == "{\\boldmath\\bfseries +2.1, $p = 0.031$}"
    assert est_cell(r["b"], "b", "noise").startswith("+0.3, $p = 7.0\\times 10^{-5}$")
    assert est_cell(r["c"]["zero"], "c_zero", "sparsity", with_p=False, interval=True) == "+32.3 {\\footnotesize [+30.4, +34.3]}"
    res = {f: dict(r) for f in FAMS}
    parsed = {f: p["MR"] for f in FAMS}
    assert_matches(res, parsed, "test")
    bad = dict(r, verdict="SENSITIVE")
    try:
        assert_matches(dict(res, PT=bad), parsed, "test")
        raise AssertionError("a changed verdict was not caught")
    except AssertionError as e:
        assert "not caught" not in str(e)
    assert fmt_p(0.03109) == "0.031" and fmt_p(0.255) == "0.26" and fmt_p(0.0007) == "7.0\\times 10^{-4}"
    print("selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

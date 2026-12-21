#!/usr/bin/env python
"""icml_style.py -- the ICML 2027 render settings, shared by every ICML float (gp_reward-priors HANDOFF §14.223).

ICML's rules: embedded Type-1 fonts only, no title inside a graphic, floats at their final size
(one column 3.25 in, full width 6.75 in), and type that stays legible on the page.  The paper's body
is Times (icml2027.sty loads `times`) with Computer Modern math, so figures are set by LaTeX with
the same preamble: matplotlib's usetex path writes DVI fonts, which the PDF backend embeds as Type 1.

    style()                 matplotlib configured: usetex, Times + CM math, 7/8 pt type, 0.9 pt lines
    num()                   a tick formatter that prints numbers as TEXT (Times), not math (CM)
    save(fig, pdf, png)     the PDF (no creation date, so the bytes are stable) and a 300-dpi PNG preview
    pdf_fonts(pdf)          [(name, subtype, embedded-as)] for every font in the file
    pdf_size(pdf)           (width, height) in inches
    tabular_width(body)     the natural width, in pt, of a tabular set in 10-pt Times under \\small
                            (9 pt in icml2027.sty), measured by LaTeX with the paper's own style file
Reuse it for Table 4, Figure 2 and the appendix tables.

    python results/paper/icml_style.py --selftest
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

COL_W = 3.25                                               # in: one ICML column
TEXT_W = 6.75                                              # in: the full text width
COL_PT = 234.88                                            # pt: one column, as \columnwidth
STYLE_DIR = os.path.expanduser("~/Research/loren/icml2027")
PREAMBLE = r"\usepackage[T1]{fontenc}\usepackage{times}"
# One color, marker and line style per dataset, the same in every ICML figure.  Lightness steps
# keep the lines apart in grayscale (luminance 0.13 / 0.35 / 0.53 / 0.71); the line styles keep
# them apart even without color.
DATASET_STYLE = {"medium-play": ("#222222", "o", "-"), "medium-diverse": ("#534AB7", "s", "--"),
                 "large-play": ("#B8860B", "^", ":"), "large-diverse": ("#9EB9D4", "D", "-.")}
WITH_COLOR, WITHOUT_COLOR = "#D85A30", "#0F6E56"           # the proposal's coral (with) and teal (without)


# Units in every ICML float (§14.242, confirmed §14.243 against rq1_readout's x definitions):
#   scores        D4RL fractions in [0, 1] -> points on 0-100:                        x 100
#   sparsity      slope per unit log2(pairs), i.e. per halving -> points per halving:  x 100
#   noise         slope per unit flip fraction -> points per 10% of labels flipped:    x 100 x 0.1 = x 10
SLOPE_FACTOR = {"sparsity": 100.0, "noise": 10.0}
SLOPE_UNIT = {"sparsity": "points per halving of the training pairs", "noise": "points per 10\\% of labels flipped"}


def points(x):
    """A score (or score difference) in D4RL points."""
    return 100.0 * x


def slope_points(x, ladder):
    """A degradation slope (rq1_readout.dslope) in the paper's units for its ladder."""
    return SLOPE_FACTOR[ladder] * x


def luminance(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b


def style():
    import logging

    import matplotlib
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(matplotlib.rcParamsDefault)
    plt.rcParams.update({
        "text.usetex": True, "text.latex.preamble": PREAMBLE, "font.family": "serif",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "lines.linewidth": 0.9, "lines.markersize": 3.2, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": "#D9D9D6", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "axes.titlepad": 3.0, "axes.labelpad": 2.0, "pdf.compression": 6})
    return plt


def num():
    """Tick labels as text, so they set in Times like the paper's numbers (usetex would make them math)."""
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: f"{v:g}")


def save(fig, pdf, png=None, creator="iqlpref results/paper"):
    fig.savefig(pdf, metadata={"Creator": creator, "CreationDate": None})
    if png:
        fig.savefig(png, dpi=300)


def _font_objects(res, seen):
    """Every font dictionary reachable from a resources dictionary (form XObjects included)."""
    if res is None:
        return
    res = res.get_object()
    fonts = res.get("/Font")
    if fonts is not None:
        for _, ref in fonts.get_object().items():
            f = ref.get_object()
            if id(f) not in seen:
                seen.add(id(f))
                yield f
    xo = res.get("/XObject")
    if xo is not None:
        for _, ref in xo.get_object().items():
            x = ref.get_object()
            if x.get("/Subtype") == "/Form":
                yield from _font_objects(x.get("/Resources"), seen)


def pdf_fonts(path):
    """[(base name, subtype, embedding)] for every font in the PDF.  embedding: FontFile (Type 1),
    FontFile2 (TrueType), FontFile3 (CFF / OpenType) or "NOT EMBEDDED"; Type 3 fonts carry glyph
    procedures and no file ("Type3 procedures")."""
    from pypdf import PdfReader
    out, seen = [], set()
    for page in PdfReader(path).pages:
        for f in _font_objects(page.get("/Resources"), seen):
            sub = str(f.get("/Subtype"))
            name = str(f.get("/BaseFont", "(none)"))
            desc = f.get("/FontDescriptor")
            if sub == "/Type0":
                d = f["/DescendantFonts"][0].get_object()
                sub = f"/Type0 ({d.get('/Subtype')})"
                desc = d.get("/FontDescriptor")
            if sub == "/Type3":
                emb = "Type3 procedures"
            elif desc is None:
                emb = "NOT EMBEDDED"
            else:
                desc = desc.get_object()
                emb = next((k[1:] for k in ("/FontFile", "/FontFile2", "/FontFile3") if k in desc), "NOT EMBEDDED")
            out.append((name, sub[1:] if sub.startswith("/") else sub, emb))
    return sorted(set(out))


def fonts_ok(fonts):
    """True iff every font is Type 1 with an embedded Type-1 program (FontFile, or FontFile3/Type1C)."""
    return bool(fonts) and all(sub == "Type1" and emb in ("FontFile", "FontFile3") for _, sub, emb in fonts)


def pdf_size(path):
    from pypdf import PdfReader
    box = PdfReader(path).pages[0].mediabox
    return float(box.width) / 72.0, float(box.height) / 72.0


def tabular_width(body, style_dir=STYLE_DIR, size=r"\small"):
    """The tabular's width in pt, set as the paper sets it: article, T1, booktabs, icml2027.sty
    (Times, 10 pt), under \\small."""
    if not shutil.which("pdflatex"):
        raise RuntimeError("pdflatex not found")
    doc = (r"\documentclass{article}\usepackage[T1]{fontenc}\usepackage{booktabs}\usepackage{icml2027}"
           r"\begin{document}" + size + r"\newsavebox\tb\sbox\tb{" + body + r"}"
           r"\typeout{TABWIDTH=\the\wd\tb}\end{document}")
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "w.tex"), "w").write(doc)
        env = dict(os.environ, TEXINPUTS=f"{style_dir}{os.pathsep}")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "w.tex"], cwd=d, env=env,
                           capture_output=True, text=True)
        m = re.search(r"TABWIDTH=([0-9.]+)pt", r.stdout)
        if not m:
            raise RuntimeError("could not measure the tabular:\n" + r.stdout[-1500:])
        return float(m.group(1))


def selftest():
    assert abs(points(0.523) - 52.3) < 1e-9 and abs(slope_points(0.0212, "sparsity") - 2.12) < 1e-9 and abs(slope_points(0.6804, "noise") - 6.804) < 1e-9
    lum = [luminance(c) for c, _, _ in DATASET_STYLE.values()]
    assert all(b - a >= 0.15 for a, b in zip(lum, lum[1:])), lum            # grayscale steps
    assert len({m for _, m, _ in DATASET_STYLE.values()}) == 4 and len({s for _, _, s in DATASET_STYLE.values()}) == 4
    w = tabular_width(r"\begin{tabular}{l}\rule{100pt}{1pt}\end{tabular}")
    assert abs(w - (100 + 2 * 6)) < 0.01, w                                    # 100pt + 2 \tabcolsep (6pt)
    plt = style()
    with tempfile.TemporaryDirectory() as d:
        fig, ax = plt.subplots(figsize=(COL_W, 1.5))
        ax.plot([1, 2, 3], [1, 4, 9], label=r"a line, $\alpha$")
        ax.yaxis.set_major_formatter(num())
        ax.set_xlabel(r"Training pairs (\%)")
        ax.legend()
        p = os.path.join(d, "t.pdf")
        save(fig, p)
        plt.close(fig)
        f = pdf_fonts(p)
        assert fonts_ok(f), f
        assert any("Nimbus" in n or "Times" in n or "utm" in n.lower() for n, _, _ in f), f   # the text is Times
        w, h = pdf_size(p)
        assert abs(w - COL_W) < 1e-3 and abs(h - 1.5) < 1e-3, (w, h)
        save_png = os.path.join(d, "t2.pdf")
        fig, ax = plt.subplots(figsize=(1, 1))
        save(fig, save_png)
        plt.close(fig)
        assert open(p, "rb").read()[:5] == b"%PDF-"
    print("selftest OK")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())

# -*- coding: utf-8 -*-
"""
Build the Information Fusion-style Word manuscript from manuscript_working.md.

- Native, editable Word equations (LaTeX -> MathML -> OMML via Office XSL)
- Three-line scientific tables
- Inline figures (PNG, 300 DPI) with captions
- Times New Roman body, Arial headings, A4 page
"""
import re
import sys
from pathlib import Path

import latex2mathml.converter
from lxml import etree
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIG_DIR = ROOT / "figures"
MD_PATH = ROOT / "manuscript_working.md"
OUT_PATH = ROOT / "ARGF_InformationFusion_Manuscript.docx"

# Candidate locations of the Office MathML->OMML stylesheet. The path can be
# overridden with --xsl or the MML2OMML_XSL environment variable. Parsing is
# deferred so this module imports even when Office is not installed.
_XSL_CANDIDATES = [
    r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL",
    r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL",
    r"C:\Program Files\Microsoft Office\Office16\MML2OMML.XSL",
    r"C:\Program Files\Microsoft Office\Office15\MML2OMML.XSL",
]
_XSLT = None


def get_xslt(xsl_path=None):
    global _XSLT
    if _XSLT is not None and xsl_path is None:
        return _XSLT
    import os
    chosen = xsl_path if xsl_path is not None else os.environ.get("MML2OMML_XSL")
    if chosen is None:
        for cand in _XSL_CANDIDATES:
            if Path(cand).exists():
                chosen = cand
                break
    if chosen is None or not Path(chosen).exists():
        raise FileNotFoundError(
            "MML2OMML.XSL not found. Install Microsoft Office or pass the "
            "stylesheet location with --xsl (or set MML2OMML_XSL).")
    _XSLT = etree.XSLT(etree.parse(chosen))
    return _XSLT

# ---------------------------------------------------------------- colors
BLACK = RGBColor(0x00, 0x00, 0x00)
NAVY = RGBColor(0x1F, 0x38, 0x64)
GREY = RGBColor(0x59, 0x59, 0x59)
BODY_FONT = "Times New Roman"
HEAD_FONT = "Arial"
MONO_FONT = "Consolas"

# ---------------------------------------------------------------- equations
# display equations: (unique substring in the source line, LaTeX)
DISPLAY_EQ = [
    ("f0(h0)", r"z_0(c)=f_0(h_0)"),
    ("sigmoid( q_m", r"g_m(c)=\sigma\!\left(q_m\!\left(I(h_0,h_m)\right)+b_m(c)\right)"),
    ("a_m = A(x_m)", r"a_m=A(x_m)"),
    ("g\u0303_m(c) = g_m", r"\tilde{g}_m(c)=g_m(c)\,a_m"),
    ("\u03a3_m s_m", r"z(c)=z_0(c)+\sum_m s_m\,\tilde{g}_m(c)\,r_m(c)"),
    ("L_main", r"\mathcal{L}=\mathcal{L}_{\mathrm{main}}+\sum_k\lambda_k\mathcal{L}_{\mathrm{aux},k}+\lambda_g\mathcal{L}_{\mathrm{gate}}"),
    ("r\u0303_1(c)", r"\tilde{r}_1(c)=s_1\,g_1(c)\,r_1(c),\quad \text{with }s_1=0.5"),
    ("\u03a3_{j,b}", r"n=\sum_{j,b}\mathrm{presence}(x_2)_{j,b}"),
    ("1{n > 0}", r"a_2=\mathbb{1}(n>0)\,\left(1-e^{-n/k}\right)"),
    ("r\u0303_2(c)", r"\tilde{r}_2(c)=s_2\,\tilde{g}_2(c)\left(r_{2,\mathrm{evidence}}(c)+r_{2,\mathrm{interaction}}(c)\right),\quad \text{with }s_2=0.1"),
]

# inline replacements applied to normal paragraph text: (old, new with $...$)
INLINE_SUBS = [
    ("I(h0, hm) = [h0, hm, h0 \u2299 hm, |h0 \u2212 hm|]",
     "$I(h_0,h_m)=[h_0,h_m,h_0\\odot h_m,|h_0-h_m|]$"),
    ("g\u0303_2(c) = g_2(c) \u00b7 a_2",
     "$\\tilde{g}_2(c)=g_2(c)\\,a_2$"),
    ("z(c) = z0(c) + r\u0303_1(c) + r\u0303_2(c)",
     "$z(c)=z_0(c)+\\tilde{r}_1(c)+\\tilde{r}_2(c)$"),
]

# figure insertion points: (anchor substring in source line, png, caption)
FIGURE_POINTS = [
    ("### 3.1 General formulation", "Fig1_framework.png",
     "Figure 1. ARGF framework: an anchor encoder forms the prediction base, and each auxiliary modality enters through a learned gate multiplied by a deterministic availability anchor."),
    ("cluster-bootstrap intervals and BH-FDR", "Fig2_e1_internal.png",
     "Figure 2. Internal test Macro AUPR across the seven fusion strategies; the full ARGF model is highlighted."),
    ("### 4.4 E3: external independent validation", "Fig7_scale_sensitivity.png",
     "Figure 3. Sensitivity of Macro AUPR to the fixed residual scales: the structure scale is nearly flat, whereas enlarging the RBP scale degrades performance strongly."),
    ("### 4.5 E4: generalisation", "Fig4_internal_external.png",
     "Figure 4. Internal versus frozen external Macro AUPR by fusion strategy; all strategies lose performance under distribution shift."),
    ("E4a Sensor subsetting", "Fig3_sensor_subset.png",
     "Figure 5. Macro AUPR and mean RBP gate as the number of available RBP sensors is reduced from 30 to zero; the gate closes exactly while performance degrades gracefully."),
    ("Table 5. E4 generalisation summary", "Fig5_regions.png",
     "Figure 6. The CDS-trained model evaluated on six held-out genomic regions: Macro AUPR and the RBP gate, which is lowest on sparse intergenic sites."),
    ("### 4.7 E5: robustness", "Fig6_perclass.png",
     "Figure 7. Per-class one-vs-rest AUC, AUPR and MCC on the internal test set (m6Am omitted: no test positives)."),
]


# ---------------------------------------------------------------- OMML
def latex_to_omml(tex):
    mathml = latex2mathml.converter.convert(tex)
    dom = etree.fromstring(mathml)
    root = get_xslt()(dom).getroot()
    return root


# ---------------------------------------------------------------- low-level
def set_run_font(run, font=BODY_FONT, size=11, bold=False, italic=False, color=BLACK):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), font)
    rfonts.set(qn("w:hAnsi"), font)
    rfonts.set(qn("w:cs"), font)


_TOKEN_RE = re.compile(r"(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*]+\*)")


def add_inline(paragraph, text, size=11):
    """Parse inline **bold**, *italic*, and $formula$ into a paragraph."""
    for token in _TOKEN_RE.split(text):
        if not token:
            continue
        if token.startswith("$") and token.endswith("$"):
            omml = latex_to_omml(token[1:-1])
            paragraph._p.append(omml)
        elif token.startswith("**") and token.endswith("**"):
            r = paragraph.add_run(token[2:-2])
            set_run_font(r, size=size, bold=True)
        elif token.startswith("*") and token.endswith("*"):
            r = paragraph.add_run(token[1:-1])
            set_run_font(r, size=size, italic=True)
        else:
            r = paragraph.add_run(token)
            set_run_font(r, size=size)


def shade_paragraph(paragraph, fill="F2F2F2"):
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def keep_with_next(paragraph):
    ppr = paragraph._p.get_or_add_pPr()
    kn = OxmlElement("w:keepNext")
    ppr.append(kn)


# ---------------------------------------------------------------- headings
def add_heading(doc, level, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(6 if level == 1 else 4)
    keep_with_next(p)
    sizes = {1: 14, 2: 12, 3: 11}
    r = p.add_run(text)
    set_run_font(r, font=HEAD_FONT, size=sizes.get(level, 11), bold=True, color=BLACK)
    return p


def add_title(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    set_run_font(r, font=HEAD_FONT, size=17, bold=True, color=BLACK)
    return p


# ---------------------------------------------------------------- tables
def _set_cell_border(cell, **kwargs):
    tcpr = cell._tc.get_or_add_tcPr()
    borders = tcpr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcpr.append(borders)
    for edge in ("top", "bottom", "left", "right"):
        spec = kwargs.get(edge)
        tag = "w:" + edge
        el = borders.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            borders.append(el)
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(spec))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")


def _no_split(row):
    trpr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    trpr.append(cant)


def _header_repeat(row):
    trpr = row._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    trpr.append(th)


def build_table(doc, rows):
    header = [c.strip() for c in rows[0].strip("|").split("|")]
    data = []
    for r in rows[2:]:
        cells = [c.strip() for c in r.strip("|").split("|")]
        # pad/truncate to header width
        if len(cells) < len(header):
            cells += [""] * (len(header) - len(cells))
        data.append(cells[:len(header)])

    table = doc.add_table(rows=1 + len(data), cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    # header
    hdr = table.rows[0]
    _header_repeat(hdr)
    _no_split(hdr)
    for j, txt in enumerate(header):
        cell = hdr.cells[j]
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cell.paragraphs[0].add_run(txt)
        set_run_font(r, font=HEAD_FONT, size=9, bold=True)
        _set_cell_border(cell, top=12, bottom=6, left=None, right=None)

    # body
    for i, rowvals in enumerate(data, start=1):
        _no_split(table.rows[i])
        for j, txt in enumerate(rowvals):
            cell = table.rows[i].cells[j]
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(1)
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == len(header) - 1 else WD_ALIGN_PARAGRAPH.CENTER
            r = para.add_run(txt)
            set_run_font(r, size=9)
            is_last = (i == len(data))
            _set_cell_border(
                cell,
                top=12 if is_last else None,
                bottom=None,
                left=None,
                right=None,
            )
    return table


# ---------------------------------------------------------------- figures
def insert_figure(doc, png, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run()
    run.add_picture(str(FIG_DIR / png), width=Cm(15.5))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    add_inline(cap, caption, size=9.5)


# ---------------------------------------------------------------- code block
def add_code_block(doc, code_lines):
    p = doc.add_paragraph()
    shade_paragraph(p, "F4F4F4")
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    first = True
    for line in code_lines:
        if not first:
            p.add_run().add_break()
        first = False
        r = p.add_run(line if line else " ")
        set_run_font(r, font=MONO_FONT, size=8.5, color=GREY)


# ---------------------------------------------------------------- page setup
def configure_document(doc):
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(11)
    normal.font.color.rgb = BLACK
    pf = normal.paragraph_format
    pf.line_spacing = 1.15
    pf.space_after = Pt(6)


# ---------------------------------------------------------------- main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsl", default=None,
                    help="path to MML2OMML.XSL (overrides MML2OMML_XSL)")
    args = ap.parse_args()
    get_xslt(args.xsl)  # resolve early with a clear error if missing

    lines = MD_PATH.read_text(encoding="utf-8").split("\n")
    doc = Document()
    configure_document(doc)

    i = 0
    n = len(lines)
    title_done = False
    while i < n:
        raw = lines[i]
        s = raw.strip()

        # figure check (before rendering the anchor line)
        for idx, (anchor, png, cap) in enumerate(FIGURE_POINTS):
            if anchor in s:
                insert_figure(doc, png, cap)
                FIGURE_POINTS.pop(idx)
                break

        if s == "":
            i += 1
            continue

        # code fence
        if s.startswith("```"):
            block = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            add_code_block(doc, block)
            i += 1
            continue

        # table
        if s.startswith("|"):
            block = []
            while i < n and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            build_table(doc, block)
            continue

        # headings
        if s.startswith("#"):
            m = len(s) - len(s.lstrip("#"))
            txt = s[m:].strip()
            if m == 1 and not title_done:
                add_title(doc, txt)
                title_done = True
                # author placeholder
                ap = doc.add_paragraph()
                ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ar = ap.add_run("[Author names and affiliations to be completed]")
                set_run_font(ar, font=HEAD_FONT, size=10.5, italic=True, color=GREY)
            else:
                add_heading(doc, min(m - 1, 3) if m > 1 else 1, txt)
            i += 1
            continue

        # display equation
        matched_eq = None
        for sub, tex in DISPLAY_EQ:
            if sub in s:
                matched_eq = tex
                break
        if matched_eq is not None:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p._p.append(latex_to_omml(matched_eq))
            i += 1
            continue

        # table caption
        if re.match(r"^Table \d", s):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            keep_with_next(p)
            for old, new in INLINE_SUBS:
                s = s.replace(old, new)
            add_inline(p, s, size=10)
            i += 1
            continue

        # normal paragraph
        for old, new in INLINE_SUBS:
            s = s.replace(old, new)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_inline(p, s, size=11)
        i += 1

    doc.save(str(OUT_PATH))
    print("SAVED", OUT_PATH)


if __name__ == "__main__":
    main()

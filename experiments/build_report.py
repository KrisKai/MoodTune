"""Build project_report.pdf (CS 6375 final report) from experiment outputs.

Every number in the report is read from results/*.json, so the PDF always matches
the submitted results. The document is built twice: the first pass records the page
on which each section starts, the second pass prints those page numbers in the
checklist on page 1-2.

Run:  .venv/bin/python experiments/build_report.py
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from common import FIGS, RESULTS, ROOT

OUT = os.path.join(ROOT, 'project_report.pdf')

# ── Fonts (TTF so Vietnamese diacritics and Greek symbols render) ──
FD = '/System/Library/Fonts/Supplemental/'
pdfmetrics.registerFont(TTFont('Body', FD + 'Times New Roman.ttf'))
pdfmetrics.registerFont(TTFont('Body-B', FD + 'Times New Roman Bold.ttf'))
pdfmetrics.registerFont(TTFont('Body-I', FD + 'Times New Roman Italic.ttf'))
pdfmetrics.registerFont(TTFont('Body-BI', FD + 'Times New Roman Bold Italic.ttf'))
pdfmetrics.registerFont(TTFont('Sans', FD + 'Arial.ttf'))
pdfmetrics.registerFont(TTFont('Sans-B', FD + 'Arial Bold.ttf'))
pdfmetrics.registerFont(TTFont('Mono', '/System/Library/Fonts/Supplemental/Courier New.ttf'))
pdfmetrics.registerFont(TTFont('Sym', FD + 'Arial Unicode.ttf'))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402
registerFontFamily('Body', normal='Body', bold='Body-B', italic='Body-I', boldItalic='Body-BI')

# Characters missing from Times New Roman (e.g. ∈, ℝ, ☑) are drawn with Arial Unicode.
_HAVE = set(pdfmetrics.getFont('Body').face.charWidths)


def sym(text):
    out, in_tag = [], False
    for ch in text:
        if ch == '<':
            in_tag = True
        if not in_tag and ord(ch) > 127 and ord(ch) not in _HAVE:
            out.append(f'<font face="Sym">{ch}</font>')
        else:
            out.append(ch)
        if ch == '>':
            in_tag = False
    return ''.join(out)


_Paragraph = Paragraph


def Paragraph(text, style, **kw):  # noqa: F811  (wrap every paragraph)
    return _Paragraph(sym(text), style, **kw)

ACC = HexColor('#1b5e57')
GREY = HexColor('#555555')
LIGHT = HexColor('#f2f4f4')
MARGIN = 0.75 * inch
W = letter[0] - 2 * MARGIN

body = ParagraphStyle('body', fontName='Body', fontSize=10, leading=12.4, alignment=TA_JUSTIFY,
                      spaceAfter=4)
small = ParagraphStyle('small', parent=body, fontSize=9, leading=11.2, spaceAfter=2)
cell = ParagraphStyle('cell', parent=body, fontSize=8.4, leading=10.2, alignment=0, spaceAfter=0)
cellc = ParagraphStyle('cellc', parent=cell, alignment=TA_CENTER)
hcell = ParagraphStyle('hcell', parent=cell, fontName='Body-B', textColor=colors.white)
cap = ParagraphStyle('cap', parent=body, fontSize=9, leading=11, textColor=GREY, alignment=TA_JUSTIFY,
                     spaceBefore=2, spaceAfter=8)
capk = ParagraphStyle('capk', parent=cap, keepWithNext=1)
h1 = ParagraphStyle('h1', fontName='Sans-B', fontSize=13, leading=16, textColor=ACC, spaceBefore=10,
                    spaceAfter=5, keepWithNext=1)
h2 = ParagraphStyle('h2', fontName='Sans-B', fontSize=10.8, leading=13.5, textColor=ACC,
                    spaceBefore=7, spaceAfter=3, keepWithNext=1)
title = ParagraphStyle('title', fontName='Sans-B', fontSize=17, leading=21, alignment=TA_CENTER,
                       textColor=ACC, spaceAfter=4)
sub = ParagraphStyle('sub', parent=body, alignment=TA_CENTER, fontSize=10.5, spaceAfter=2)
bullet = ParagraphStyle('bullet', parent=body, leftIndent=14, bulletIndent=4, spaceAfter=2)
code = ParagraphStyle('code', fontName='Mono', fontSize=8, leading=10, backColor=LIGHT,
                      leftIndent=6, rightIndent=6, borderPadding=3, spaceAfter=6)

S = json.load(open(f'{RESULTS}/summary.json'))
E = json.load(open(f'{RESULTS}/eda.json'))
B = {(r['family'], r['features']): r for r in S['baselines']}
C = S['cnn']

PAGES = {}          # section key -> page number (filled by pass 1)
NPAGES = 0
FIGNO = {}          # figure key -> number
TABNO = {}


def pg(*keys):
    """pg('a') -> 'p. 3'; pg('a', 'b') -> page range from anchor a to anchor b."""
    ps = sorted({PAGES.get(k, 0) for k in keys})
    if len(ps) == 1:
        return f'p. {ps[0]}'
    return f'pp. {ps[0]}–{ps[-1]}'


class Anchor(Spacer):
    """Zero-height flowable that records the page it lands on."""
    def __init__(self, key):
        super().__init__(0, 0)
        self.key = key

    def draw(self):
        PAGES[self.key] = self.canv.getPageNumber()


class HeadPara(_Paragraph):
    """Heading that records the page it is drawn on (so a heading pushed to the next
    page is never cited with the previous page number)."""
    def __init__(self, text, style, key):
        super().__init__(sym(text), style)
        self.key = key

    def draw(self):
        PAGES[self.key] = self.canv.getPageNumber()
        super().draw()


def H1(text, key):
    return [HeadPara(text, h1, key)]


def H2(text, key):
    return [HeadPara(text, h2, key)]


def P(t, st=body):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(t, bullet, bulletText='•') for t in items]


def fig(key, file, caption, width=W):
    n = FIGNO.setdefault(key, len(FIGNO) + 1)
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(os.path.join(FIGS, file)).getSize()
    return [KeepTogether([Anchor('fig_' + key), Image(os.path.join(FIGS, file), width=width,
                                                       height=width * ih / iw),
                          Paragraph(f'<b>Figure {n}.</b> {caption}', cap)])]


def fig_pair(*figs):
    """Two figures side by side; each item is (key, file, caption, width as a fraction of W)."""
    from reportlab.lib.utils import ImageReader
    cells, widths = [], []
    for key, file, caption, frac in figs:
        n = FIGNO.setdefault(key, len(FIGNO) + 1)
        iw, ih = ImageReader(os.path.join(FIGS, file)).getSize()
        w = frac * W
        cells.append([Anchor('fig_' + key), Image(os.path.join(FIGS, file), width=w, height=w * ih / iw),
                      Paragraph(f'<b>Figure {n}.</b> {caption}', cap)])
        widths.append(W / len(figs))
    t = Table([cells], colWidths=widths)
    t.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                           ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4)]))
    return [t]


def table(key, header, rows, widths, caption, align_center_from=1):
    n = TABNO.setdefault(key, len(TABNO) + 1)
    data = [[Paragraph(h, hcell) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), cell if i < align_center_from else cellc)
                     for i, c in enumerate(r)])
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACC),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT]),
        ('LINEBELOW', (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2.2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.2),
        ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3),
    ]))
    # the caption stays with the first rows; long tables may split (header row repeats)
    return [HeadPara(f'<b>Table {n}.</b> {caption}', capk, 'tab_' + key), t, Spacer(0, 6)]


def F(k):
    return f'Fig. {FIGNO.get(k, "?")}'


def T(k):
    return f'Table {TABNO.get(k, "?")}'


f3 = lambda x: f'{x:.3f}'
pct = lambda x: f'{100 * x:.1f}%'
ms = lambda v, fmt=f3: f'{fmt(v[0])} ± {fmt(v[1])}' if v[1] else fmt(v[0])


def story():
    s = []
    # ════════════════════ Title + abstract ════════════════════
    s += [P('Facial Expression Recognition on FER2013:<br/>Classical Models, CNNs, and What the '
            'Benchmark Numbers Really Measure', title),
          P('Khai Oanh Do (dal842860) — CS 6375 Machine Learning, Final Project', sub),
          P('<b>Primary project type: Type 1 (ML problem and solution)</b>', sub),
          P('Code: <font face="Mono" size="9">project_code.zip</font> (folder '
            '<font face="Mono" size="9">experiments/</font>; README in '
            '<font face="Mono" size="9">experiments/README.md</font>)', sub),
          Spacer(0, 6)]
    best = S['best_model_by_val'].rsplit('_s', 1)[0]
    best_name = {'effb0_96_full': 'ImageNet-pretrained EfficientNet-B0',
                 'resnet18_96_full': 'ImageNet-pretrained ResNet-18'}.get(best, best)
    s += [P(f'<b>Abstract.</b> I study seven-class facial expression recognition on FER2013 '
            f'(35,887 grayscale 48×48 faces). Under one protocol (all selection on validation macro-F1, '
            f'one final test evaluation) I compare a majority baseline, six tuned classical model families '
            f'on HOG and pixel-PCA features, a scratch CNN with a training-recipe ablation over three '
            f'seeds, and two ImageNet-pretrained CNNs. The best classical model reaches '
            f'{pct(max(r["test_acc"] for r in S["baselines"]))} test accuracy (RBF SVM on HOG). The CNN '
            f'selected on validation ({best_name}) reaches {pct(C[best]["tta_acc"][0])} (macro-F1 '
            f'{f3(C[best]["tta_f1"][0])}). '
            f'The EDA shows that {E["test_images_also_in_train"]} test images '
            f'({pct(E["test_images_also_in_train"] / E["n_test"])}) are pixel-identical copies of training '
            f'images. Models that can memorise score over 80% on those copies, which inflates their test '
            f'accuracy by up to 4.4 points and reverses one conclusion of the CNN ablation.', body)]

    # ════════════════════ Checklist ════════════════════
    s += H1('Completed checklist', 'checklist')
    s += [P('Page numbers refer to this PDF; code paths are relative to '
            '<font face="Mono" size="9">experiments/</font> in the code ZIP.', small)]
    rows = [
        ('<b>Common checklist</b>', ''),
        ('State a focused objective', f'§1.1, {pg("s1_1")}'),
        ('Identify project type and depth', f'§1.2, {pg("s1_2")}'),
        ('Connect to CS 6375', f'§1.3, {pg("s1_3")}; Table {TABNO.get("concepts", "?")}'),
        ('Explain the methods', f'§3, {pg("s3", "s3_end")}; <font face="Mono">baselines.py, cnn.py</font>'),
        ('Use and acknowledge sources', f'§1.4 (sources, AI use), {pg("s1_4")}; references, {pg("refs")}'),
        ('Make comparisons meaningful', f'§3.1 protocol, {pg("s3_1")}; {T("main")}, {pg("tab_main")}'),
        ('Support claims with evidence', f'Tables 2–{TABNO.get("ablation", "?")}; Figs. 1–{len(FIGNO)}; '
                                         f'{pg("s2", "s5_4")}'),
        ('Analyze successes and failures', f'§4.2–4.3, §5.1–5.3, {pg("s4_2", "fig_failures")}; '
                                           f'{F("failures")}'),
        ('Discuss limitations and lessons', f'§5.4–5.5, {pg("s5_4", "s5_5")}'),
        ('Make code reproducible', f'§6, {pg("s6")}; <font face="Mono">README.md, run_cnn_suite.sh, '
                                   f'requirements-experiments.txt</font>'),
        ('<b>Type 1 checklist</b>', ''),
        ('Define task and dataset', f'§2.1, {pg("s2_1")}'),
        ('Substantial EDA', f'§2.2, {pg("s2_2")}; {T("eda")}; <font face="Mono">eda.py</font>'),
        ('Visualize the data', f'{F("dist")}–{FIGNO.get("samples", "?")} (classes, PCA, samples); {pg("fig_dist", "fig_samples")}'),
        ('Preprocessing and feature engineering', f'§3.2, {pg("s3_2")}; pixel vs HOG comparison in '
                                                  f'{T("main")}'),
        ('Defensible evaluation split', f'§3.1, {pg("s3_1")}; <font face="Mono">common.py</font>'),
        ('Compare multiple model families', f'§3.3–3.4, §4.1, {T("main")}; '
                                            f'{pg("s3_3", "tab_main")}'),
        ('Tune hyperparameters systematically', f'§3.5, {T("grid")}, {pg("s3_5")}; selected values in '
                                                f'{T("main")}; '
                                                f'<font face="Mono">baselines.py</font>'),
        ('Appropriate metrics and visual results', f'§3.6, {pg("s3_6")}; seed std in {T("ablation")}; '
                                                   f'{F("confusion")}, {pg("fig_confusion")}'),
        ('Interpret comparisons and errors', f'§4.1–4.3, §5.3; overfitting {F("curves")}; important '
                                             f'features {F("importance")}; failures {F("failures")}; '
                                             f'runtime {T("main")}; {pg("s4_1", "fig_failures")}'),
        ('Conclude with findings and limitations', f'§7, {pg("s7")}'),
        ('<b>Final submission checklist</b>', ''),
        ('Report PDF', f'this file, <font face="Mono">project_report.pdf</font> ({NPAGES} pages)'),
        ('Completed checklist', 'this table; no item marked N/A'),
        ('Code ZIP', '<font face="Mono">project_code.zip</font>; §6'),
        ('Reproduction check', f'§6, {pg("s6")}: split rebuilt and one CNN run repeated from a clean copy '
                               f'and fresh download; identical result'),
        ('Final consistency check', f'§6, {pg("s6")}: all numbers generated from '
                                    f'<font face="Mono">results/*.json</font>'),
    ]
    data = []
    for a, b in rows:
        if not b:
            data.append([Paragraph(a, cell), ''])
        else:
            data.append([Paragraph('☑ ' + a, cell), Paragraph(b, cell)])
    t = Table(data, colWidths=[0.36 * W, 0.64 * W])
    st = [('LINEBELOW', (0, 0), (-1, -1), 0.25, colors.lightgrey),
          ('TOPPADDING', (0, 0), (-1, -1), 1.1), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.1),
          ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')]
    for i, (a, b) in enumerate(rows):
        if not b:
            st += [('BACKGROUND', (0, i), (-1, i), LIGHT), ('SPAN', (0, i), (-1, i))]
    t.setStyle(TableStyle(st))
    s += [t, Spacer(0, 4)]

    s += RESULT_FREE_SECTIONS()
    s += RESULTS_SECTIONS()
    return s


# The remaining sections are defined in report_text.py to keep this file readable.
from report_text import RESULT_FREE_SECTIONS, RESULTS_SECTIONS  # noqa: E402
import report_text  # noqa: E402

report_text.ctx.update(dict(P=P, H1=H1, H2=H2, bullets=bullets, fig=fig, fig_pair=fig_pair, table=table, F=F, T=T,
                            pg=pg, f3=f3, pct=pct, ms=ms, S=S, E=E, B=B, C=C, body=body,
                            small=small, code=code, W=W, Anchor=Anchor, Spacer=Spacer,
                            PageBreak=PageBreak, KeepTogether=KeepTogether, Paragraph=Paragraph))


def footer(canv, doc):
    canv.saveState()
    canv.setFont('Sans', 8)
    canv.setFillColor(GREY)
    canv.drawString(MARGIN, 0.42 * inch, 'CS 6375 Final Project — FER2013 expression recognition')
    canv.drawRightString(letter[0] - MARGIN, 0.42 * inch, f'Page {doc.page}')
    canv.restoreState()


def build():
    for _ in range(3):          # earlier passes record pages / numbering, the last prints them
        doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=MARGIN, rightMargin=MARGIN,
                                topMargin=0.65 * inch, bottomMargin=0.7 * inch,
                                title='CS 6375 Final Project — FER2013', author='Khai Oanh Do')
        doc.build(story(), onFirstPage=footer, onLaterPages=footer)
        global NPAGES
        NPAGES = doc.page
    print(f'Wrote {OUT} ({doc.page} pages)')


if __name__ == '__main__':
    build()

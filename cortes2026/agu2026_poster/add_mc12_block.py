#!/usr/bin/env python3
"""Add the "McCleskey (2012) model, tested and extended" block to the rev2 poster.

Requested by the PI 2026-12-01: "[the deviation plots] should go into the poster
... The poster should explain the mcclesky 2012 model and show preliminary
results from the new representation led by urbanska (the project in
../conductivity-jpl." This script edits 2026AGU_Vance_Electrical_rev2.pptx IN
PLACE (it does not rebuild the deck, so the PI's hand-arranged layout is
untouched); build_poster_rev2.py does NOT know about this block, and its
.build-md5 guard continues to refuse full rebuilds.

Placement: the empty top-right rectangle of the hand-arranged rev2 layout
(x 33.4-43.6 in, y 7.4-19.6 in, verified shape-intersection-free on
2026-12-01), under the right-column heading (TextBox 94). Shapes are named
"Rev3 ..." so they are easy to find/move in PowerPoint, and this script is
idempotent: existing Rev3 shapes are deleted and re-added.

Content and provenance:
  * fig_1bar_mc12dev.png - percent deviation of the consolidated 1-bar
    benchtop data from the McCleskey et al. (2012) model; built by
    benchtop_1bar.py (see its docstring for the full data pedigree).
  * fig_urbanska_ionic_surfaces.png - the seven deconvolved per-ion molal
    conductivity surfaces lambda_i(T, sqrt(I_eff)) of the preliminary
    next-generation representation led by A. Urbanska (JPL student project,
    mentors S. Vance and J. Weber). Rendered from
    ../conductivity-jpl/external/Conductivity-Model/ionic_surfaces.pdf
    (committed there 2026-11-17; model v8, results of late Sept 2026).
    The quoted cold-NaCl numbers (spline RMSE 2.0% vs MC12 13.2% below 5 C,
    n=16) are Table tab:mc12-supcrt of that project's report
    (external/Conductivity-Model/MC12 Comparison.tex); the report itself
    cautions they are in-sample for the spline model. Status "in prep.";
    no public release/DOI yet (JPL release approval pending).

Refuses to run while a PowerPoint lock file (~$...) for the deck exists.
"""
import copy
import os
import sys

from pptx import Presentation
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DECK = os.path.join(REPO, '2026AGU_Vance_Electrical_rev2.pptx')
LOCK = os.path.join(REPO, '~$2026AGU_Vance_Electrical_rev2.pptx')
FIG_DEV = os.path.join(HERE, 'fig_1bar_mc12dev.png')
FIG_URB = os.path.join(HERE, 'fig_urbanska_ionic_surfaces.png')
URB_PDF = os.path.join(os.path.dirname(REPO), 'conductivity-jpl', 'external',
                       'Conductivity-Model', 'ionic_surfaces.pdf')

# Geometry (inches). The deviation png is 2341x1495 (aspect 1.566); the
# Urbanska png is 3197x1732 (aspect 1.846). Heights below preserve aspect.
HEAD_GEOM = (33.45, 7.42, 10.10, 0.60)
FIGD_GEOM = (33.45, 8.08, 9.70)            # height 6.19 from aspect
TXT_GEOM = (33.45, 14.42, 10.10, 2.20)
URBTXT_GEOM = (33.45, 16.72, 3.70, 2.90)   # ends y 19.62, above TextBox 105 (19.72)
URBPIC_GEOM = (37.35, 16.72, 6.25)         # height 3.39 from aspect

HEAD_TEXT = 'The McCleskey et al. (2012) model — and what comes next'
TXT_PARAS = [
    ('MC12 (McCleskey et al. 2012, GCA 77): σ = Σ mᵢ λᵢ over free charged ions, '
     'λᵢ quadratic in T with a √I/(1+B√I) factor; fit at 1 bar, 5–95 °C, '
     'effective (speciated) I ≤ 0.7 mol/kg. Applied to speciated compositions — '
     'neutral pairs (MgSO4°) carry no current. WATEQ4F here for MgSO4, NH4Cl, '
     'Na2CO3; NaCl and KCl stay fully dissociated.'),
    ('Above: our consolidated benchtop data vs MC12 — within a few % in '
     'range; up to +22% (NaCl, −10 °C) and tens of % for sulfates '
     'beyond its validity.'),
]
URB_TEXT = [
    ('Toward a next-generation model (preliminary): per-ion Walden-product '
     'spline surfaces λᵢ(T, √I_eff), anchored to MC12 at infinite '
     'dilution, with explicit speciation.'),
    ('NaCl below 5 °C: RMSE 2.0% vs 13.2% for MC12.'),
    ('Led by A. Urbanska (JPL, with S. Vance & J. Weber), in prep.'),
]


def render_urbanska_png():
    """(Re)create the committed PNG from the conductivity-jpl PDF when present."""
    if not os.path.exists(URB_PDF):
        if os.path.exists(FIG_URB):
            print('conductivity-jpl PDF absent; using committed', FIG_URB)
            return
        sys.exit(f'neither {URB_PDF} nor {FIG_URB} exists')
    import fitz
    doc = fitz.open(URB_PDF)
    doc[0].get_pixmap(dpi=200).save(FIG_URB)   # 3197 px wide = 500+ ppi at 6.25 in
    print('rendered', FIG_URB)


def main():
    if os.path.exists(LOCK):
        sys.exit(f'{LOCK} exists: the deck is open in PowerPoint; close it first.')
    render_urbanska_png()
    prs = Presentation(DECK)
    slide = prs.slides[0]
    for sh in [s for s in slide.shapes if s.name.startswith('Rev3 ')]:
        sh._element.getparent().remove(sh._element)
        print('removed existing', sh.name)

    def textbox(name, geom, paras, size, bold_first=False, head=False):
        box = slide.shapes.add_textbox(*(Inches(v) for v in geom))
        box.name = name
        tf = box.text_frame
        tf.word_wrap = True
        for i, text in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.bold = head or (bold_first and i == 0)
            if i > 0:
                p.space_before = Pt(6)
        return box

    textbox('Rev3 heading MC12', HEAD_GEOM, [HEAD_TEXT], 32, head=True)
    pic = slide.shapes.add_picture(FIG_DEV, Inches(FIGD_GEOM[0]), Inches(FIGD_GEOM[1]),
                                   width=Inches(FIGD_GEOM[2]))
    pic.name = 'Rev3 Fig D MC12 deviation'
    textbox('Rev3 MC12 model box', TXT_GEOM, TXT_PARAS, 20)
    textbox('Rev3 Urbanska caption', URBTXT_GEOM, URB_TEXT, 18)
    upic = slide.shapes.add_picture(FIG_URB, Inches(URBPIC_GEOM[0]), Inches(URBPIC_GEOM[1]),
                                    width=Inches(URBPIC_GEOM[2]))
    upic.name = 'Rev3 Urbanska ionic surfaces'
    prs.save(DECK)
    print('saved', DECK)
    # verify
    prs2 = Presentation(DECK)
    names = [s.name for s in prs2.slides[0].shapes if s.name.startswith('Rev3 ')]
    print('Rev3 shapes now in deck:', sorted(names))
    assert len(names) == 5, names


if __name__ == '__main__':
    main()

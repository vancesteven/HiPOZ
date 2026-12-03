#!/usr/bin/env python3
"""
Standalone literature figure: Fisher (1962) conductivity pressure ratios, 25 C.

One panel of kappa_P/kappa_1atm vs P (to 2000 atm = 202.65 MPa) from Fisher
(1962), J. Phys. Chem. 66, 1607-1611, all through
sigma_P_sources.fisher_1962_salt_ratio / fisher_1962_kcl (ratio-only; see
those docstrings for the quantity definitions and the corrections Fisher
already applied):

  * MgSO4 at his five concentrations (0.0005-0.02 mol/L), a single-hue
    sequential ramp, light -> dark with concentration: the ratio rises to
    ~1.10-1.21 at 2000 atm, growing with concentration -- the signature of
    pressure shifting the MgSO4 ion-pair equilibrium toward free ions
    (Delta-V0 = -7.3 +/- 0.4 cm^3/mol, his Table VI).
  * KCl 0.02 mol/kg (1:1; via the existing fisher_1962_kcl loader, whose
    absolute anchor is irrelevant here -- only the ratio is drawn) and K2SO4
    0.02206 / MgCl2 0.02007 mol/kg (unsymmetrical) as contrast: they rise only
    ~7-10%, essentially the water compression (rho_r reaches 1.076 at 2000
    atm) plus small mobility terms, with no ion-pair contribution.

Concentration units: Fisher publishes mol/L; the figure labels say mol/kg.
At these dilutions (<= 0.022 mol/L) molality = c/rho_w within < 0.1%
(sigma_P_sources.dilute_molality), far below the label precision, so the
as-published digits are kept and only the unit changes. The transcription
CSVs in literature/ stay as published (mol/L).

Series are identified by direct end labels (no legend); one annotation states
the ion-pair reading. This is a separate script, not part of
plot_nacl_sigma_P.build_figure, because (a) it is a literature-only figure
with no pipeline dependency on the step CSVs, and (b) it is written with
text.usetex = False and svg.fonttype = 'none' so the SVG keeps editable
<text> elements (the supplement figure's usetex text becomes paths in SVG),
matching the poster figures' convention.

Usage:  python cortes2026/plot_sulfate_sigma_P_lit.py          (seconds; no fitting)
Writes: nacl_sigma_P/sulfate_sigma_P_literature.{png,pdf,svg}
        (png 300 dpi, pdf fonttype 42, svg fonttype 'none')
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.chdir(REPO)
import sigma_P_sources as src  # noqa: E402
from plot_nacl_sigma_P import label_ends, INK, GREY, PAPER  # noqa: E402

OUT = os.path.join(HERE, 'nacl_sigma_P')
STEM = 'sulfate_sigma_P_literature'
# MgSO4 concentrations as printed (mol/L), dilute -> concentrated, with a
# single-hue sequential blue ramp (light -> dark with concentration; identity
# is carried by the direct labels, order by the ramp).
MGSO4_SERIES = [(0.0005, '#8ab4e0'), (0.001001, '#5f95cd'), (0.002, '#3d76b4'),
                (0.01001, '#225796'), (0.02, '#0e3a72')]
DEG = r'$^\circ$C'


def _style():
    """Poster-figure conventions: no usetex (so svg.fonttype='none' keeps
    <text> elements), STIX serif via mathtext, TrueType fonts in the PDF."""
    plt.rcParams.update({
        'text.usetex': False, 'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
        'font.size': 11, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'axes.edgecolor': '#52514e', 'axes.labelcolor': INK,
        'xtick.color': '#52514e', 'ytick.color': '#52514e',
    })


def build_figure():
    """The figure; series end at 2000 atm, labels sit to the right."""
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    items = []
    for c, col in MGSO4_SERIES:
        d = src.fisher_1962_mgso4_ratio(c)
        ax.plot(d.P_MPa, d.ratio, '-', color=col, lw=1.6, marker='o', ms=4.5,
                mec=PAPER, mew=0.6, zorder=3)
        items.append((d.P_MPa.iloc[-1], d.ratio.iloc[-1],
                      f'MgSO$_4$ {c:g} mol/kg', col))
    kcl = src.with_ratio(src.fisher_1962_kcl(0.02))
    ax.plot(kcl.P_MPa, kcl.ratio, '--', color=INK, lw=1.2, marker='^', ms=5,
            mec=PAPER, mew=0.5, zorder=3)
    items.append((kcl.P_MPa.iloc[-1], kcl.ratio.iloc[-1], 'KCl 0.02 mol/kg', INK, '--'))
    k2 = src.fisher_1962_salt_ratio('K2SO4', 0.02206)
    ax.plot(k2.P_MPa, k2.ratio, '-.', color=GREY, lw=1.2, marker='s', ms=4.5,
            mec=PAPER, mew=0.5, zorder=3)
    items.append((k2.P_MPa.iloc[-1], k2.ratio.iloc[-1],
                  'K$_2$SO$_4$ 0.02206 mol/kg', GREY, '-.'))
    mg = src.fisher_1962_salt_ratio('MgCl2', 0.02007)
    ax.plot(mg.P_MPa, mg.ratio, ':', color=GREY, lw=1.4, marker='D', ms=4,
            mec=PAPER, mew=0.5, zorder=3)
    items.append((mg.P_MPa.iloc[-1], mg.ratio.iloc[-1],
                  'MgCl$_2$ 0.02007 mol/kg', GREY, ':'))
    ax.set_xlim(-6, 286)
    ax.set_ylim(0.985, 1.235)
    ax.set_xticks(np.arange(0, 201, 50))
    label_ends(ax, items, 214, gap=0.0125)
    ax.annotate('Pressure shifts the MgSO$_4$ ion-pair equilibrium toward\n'
                r'free ions: $\Delta V^\circ = -7.3 \pm 0.4$ cm$^3$/mol'
                ' (Fisher 1962).\nThe 1:1 and unsymmetrical salts rise only with the\n'
                'compression of the water.',
                xy=(0.035, 0.96), xycoords='axes fraction', va='top', ha='left',
                fontsize=8.6, color=INK,
                bbox=dict(boxstyle='square,pad=0.45', fc=PAPER, ec='#d8d7d3', lw=0.7))
    ax.set_xlabel('Pressure (MPa)')
    ax.set_ylabel(r'$\kappa_P\,/\,\kappa_{\mathrm{1\,atm}}$')
    ax.set_title(f'Fisher (1962): conductivity pressure ratios at 25 {DEG}',
                 fontsize=11.5)
    ax.grid(True, color='#e4e3df', lw=0.6)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.012, 'Fisher published mol/L; labels converted to mol/kg '
             '(difference < 0.1% at these dilutions).',
             ha='center', va='bottom', fontsize=8, color='#555555')
    fig.subplots_adjust(left=0.1, right=0.975, top=0.93, bottom=0.155)
    return fig


def save_figures(out_dir=OUT):
    """Write <out_dir>/sulfate_sigma_P_literature.{png,pdf,svg}."""
    os.makedirs(out_dir, exist_ok=True)
    _style()
    fig = build_figure()
    fig.savefig(os.path.join(out_dir, STEM + '.png'), dpi=300)
    fig.savefig(os.path.join(out_dir, STEM + '.pdf'))
    fig.savefig(os.path.join(out_dir, STEM + '.svg'))
    plt.close(fig)


if __name__ == '__main__':
    save_figures()
    print(f'-> {os.path.join(OUT, STEM)}.png/.pdf/.svg')

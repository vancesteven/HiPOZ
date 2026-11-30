#!/usr/bin/env python3
"""
AGU 2026 poster: consolidated 1-bar conductivity vs concentration figures.

Two figures, each built at the EXACT print size of the poster slot it fills
(read from 2026AGU_Vance_Electrical_rev2.pptx with python-pptx), so every font
size in points is the size on the poster:

  fig_1bar_nacl.{png,pdf}   -> 'Picture 111'  NaCl, three benchtop datasets:
      - Mahboub et al. (2026): 6 molalities x 7 temperatures (-10..25 C),
        mean of 3 replicates per point, error bars = replicate range,
        a line per temperature, filled circles.
      - Cortes (2025): 20 C, 4 molalities x 6 replicates, all 24 raw points,
        open squares (replicates 1-3 and 4-6 are two sessions; not averaged).
      - Garrity (2026): probe readings 2026-02-05, 5 molalities x 3 readings,
        all 15 raw points, open triangles. Probe temperature compensation was
        probably ON (garrity/LABNOTES.md), so plotted as ~25 C.
      - McCleskey et al. (2012) model curves at 5, 20, 25 C; solid to
        m = 0.7 mol/kg (validated ionic strength), dashed above.
  fig_1bar_mgso4.{png,pdf}  -> 'Picture 110'  MgSO4, Mahboub only (no model:
      MgSO4 associates, so total-molality MC12 would overestimate sigma).

Also writes benchtop_1bar_consolidated.csv (the per-(dataset, molality, T)
aggregates used for the lines, plus the individual Cortes/Garrity points).

Style comes from make_poster_figures.py (setup(), FS_* constants, line/marker
weights). Its tcolor() clamps below 0 C, so the temperature colormap here is a
LOCAL extension over -10..36 C: the same anchors (identical colours for
T >= 0 C, cold = dark blue -> warm = red) with one darker-navy anchor
prepended at -10 C.

Run:  python cortes2026/agu2026_poster/benchtop_1bar.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import make_poster_figures as mp                      # noqa: E402
from make_poster_figures import (                     # noqa: E402
    FS_AXLAB, FS_TICK, FS_TITLE, FS_LABEL, FS_NOTE, LW, MS, MEW, ELW, PAPER,
    setup, deg, place_labels)
from sigmaElectricMcCleskey2012 import elecCondMcCleskey2012  # noqa: E402

PPTX = os.path.join(REPO, '2026AGU_Vance_Electrical_rev2.pptx')
SLOTS = {'MgSO4': 'Picture 110', 'NaCl': 'Picture 111'}
# Fallback print sizes (inches), measured from the pptx 2026-11-30; the script
# re-reads them from the pptx when it is present.
SLOT_SIZE_FALLBACK = {'MgSO4': (7.806, 4.986), 'NaCl': (8.366, 5.138)}

MC12_VALID_M = 0.7   # mol/kg: validated effective ionic strength (1:1 salt)

# Local temperature colormap, -10..36 C. Same anchors as make_poster_figures
# T_ANCHORS for T >= 0 (piecewise-linear in T, so colours at 0..36 C are
# identical to mp.tcolor), plus a darker navy at -10 C for the subzero runs.
T_ANCHORS_EXT = [(-10.0, '#060d3a')] + [(float(t), c) for t, c in mp.T_ANCHORS]
_TLO, _THI = T_ANCHORS_EXT[0][0], T_ANCHORS_EXT[-1][0]
CMAP_EXT = LinearSegmentedColormap.from_list(
    'temp_ext', [((t - _TLO) / (_THI - _TLO), c) for t, c in T_ANCHORS_EXT])


def tcolor(T):
    """Temperature colour over -10..36 C; matches mp.tcolor for 0..36 C."""
    return CMAP_EXT((min(max(T, _TLO), _THI) - _TLO) / (_THI - _TLO))


# ---------------------------------------------------------------- pptx slots
def slot_sizes_in(pptx_path=PPTX):
    """{solute: (width_in, height_in)} of the two poster picture slots."""
    try:
        from pptx import Presentation
        prs = Presentation(pptx_path)
    except Exception:
        return dict(SLOT_SIZE_FALLBACK)
    out = dict(SLOT_SIZE_FALLBACK)
    names = {v: k for k, v in SLOTS.items()}
    for shape in prs.slides[0].shapes:
        if shape.name in names:
            out[names[shape.name]] = (shape.width / 914400.0, shape.height / 914400.0)
    return out


# ---------------------------------------------------------------- data
def load_mahboub():
    """Raw Mahboub benchtop rows for NaCl and MgSO4 (3 replicates per point)."""
    d = pd.read_csv(os.path.join(REPO, 'mahboub2026', 'Mahboub2026BenchtopData.csv'),
                    comment='#')
    return d[d.compound.isin(['NaCl', 'MgSO4'])].copy()


def load_cortes():
    """All 24 raw Cortes NaCl points at 20 C (two sessions: replicates 1-3, 4-6)."""
    d = pd.read_csv(os.path.join(REPO, 'cortes2026', 'Cortes2026BenchtopData.csv'),
                    comment='#')
    d = d[(d.compound == 'NaCl') & (d.temperature_C == 20)]
    return d[['compound', 'concentration_molal', 'temperature_C',
              'conductivity_Sm', 'replicate']].reset_index(drop=True)


def garrity_to_Sm(value, units):
    """Probe reading -> S/m. mS/cm / 10 -> S/m; uS/cm / 10000 -> S/m."""
    u = str(units).strip().replace('µ', 'u')
    if u == 'mS/cm':
        return value / 10.0
    if u == 'uS/cm':
        return value / 10000.0
    raise ValueError(f'unknown reading_units {units!r}')


def load_garrity():
    """Garrity pure-NaCl probe readings (2026-02-05), converted to S/m.

    Probe temperature compensation was probably ON (garrity/LABNOTES.md p.4
    note), so these are treated as ~25 C values. Her Gamry fits are excluded
    (unresolved cell constant)."""
    d = pd.read_csv(os.path.join(REPO, 'cortes2026', 'garrity',
                                 'garrity_probe_readings.csv'), comment='#')
    d = d[(d.solute == 'NaCl') & (d.date == '2026-02-05')].copy()
    d['concentration_molal'] = d.concentration.astype(float)
    d['conductivity_Sm'] = [garrity_to_Sm(v, u)
                            for v, u in zip(d.value, d.reading_units)]
    d['temperature_C'] = 25.0   # probe-compensated reading
    return d[['concentration_molal', 'temperature_C', 'conductivity_Sm',
              'reading']].reset_index(drop=True)


def consolidate():
    """Long table of all plotted points.

    Mahboub rows are per-(solute, molality, T) aggregates (mean of replicates,
    min/max = replicate range); Cortes and Garrity rows are individual
    readings with n_readings = 1."""
    rows = []
    mah = load_mahboub()
    for (comp, m, T), g in mah.groupby(['compound', 'concentration_molal',
                                        'temperature_C']):
        s = g.conductivity_Sm
        rows.append(('Mahboub2026', comp, m, float(T), s.mean(), len(s),
                     s.min(), s.max()))
    for _, r in load_cortes().iterrows():
        rows.append(('Cortes2025', 'NaCl', r.concentration_molal,
                     float(r.temperature_C), r.conductivity_Sm, 1,
                     r.conductivity_Sm, r.conductivity_Sm))
    for _, r in load_garrity().iterrows():
        rows.append(('Garrity2026', 'NaCl', r.concentration_molal,
                     float(r.temperature_C), r.conductivity_Sm, 1,
                     r.conductivity_Sm, r.conductivity_Sm))
    return pd.DataFrame(rows, columns=['dataset', 'solute', 'molality', 'T_C',
                                       'sigma_Sm', 'n_readings', 'sigma_min',
                                       'sigma_max'])


# ---------------------------------------------------------------- model
def mc12_nacl(T_C_list, m):
    """McCleskey et al. (2012) sigma(m) for NaCl (fully dissociated), S/m.

    Returns array (nT, nM). Exact for NaCl per the module docstring (WATEQ4F
    leaves it dissociated), so no speciation/Reaktoro is needed."""
    ions = {'Na_p1': {'mols': np.asarray(m, float)},
            'Cl_m1': {'mols': np.asarray(m, float)}}
    return elecCondMcCleskey2012(np.asarray(T_C_list, float), ions)['sigma_Sm']


# ---------------------------------------------------------------- figures
def _mahboub_lines(ax, agg, solute, label_nd=0):
    """Mahboub isotherms: line + filled circles + replicate-range error bars.
    Returns place_labels items (end-of-line temperature labels)."""
    sub = agg[(agg.dataset == 'Mahboub2026') & (agg.solute == solute)]
    items = []
    for T in sorted(sub.T_C.unique()):
        g = sub[sub.T_C == T].sort_values('molality')
        col = tcolor(T)
        ax.plot(g.molality, g.sigma_Sm, '-', color=col, lw=LW, zorder=2.5,
                solid_capstyle='round')
        ax.errorbar(g.molality, g.sigma_Sm,
                    yerr=[g.sigma_Sm - g.sigma_min, g.sigma_max - g.sigma_Sm],
                    fmt='o', ms=MS - 1.5, mew=1.6, color=col, mfc=col, mec=PAPER,
                    capsize=0, elinewidth=ELW, zorder=3)
        items.append((g.molality.iloc[-1], g.sigma_Sm.iloc[-1], deg(T, label_nd), col))
    return items


def fig_nacl(agg, size_in):
    fig, ax = plt.subplots(figsize=size_in)

    # McCleskey et al. (2012) model, under the data: solid in the validated
    # range (m <= 0.7 mol/kg), dashed beyond (extrapolated).
    m_grid = np.linspace(0.02, 2.7, 269)
    Ts_mod = [5.0, 20.0, 25.0]
    sig = mc12_nacl(Ts_mod, m_grid)
    v = m_grid <= MC12_VALID_M
    for i, T in enumerate(Ts_mod):
        col = tcolor(T)
        ax.plot(m_grid[v], sig[i][v], '-', color=col, lw=1.6, alpha=0.75, zorder=1.5)
        ax.plot(m_grid[~v], sig[i][~v], '--', color=col, lw=1.6, alpha=0.75,
                zorder=1.5, dashes=(5, 3))

    items = _mahboub_lines(ax, agg, 'NaCl')

    co = agg[agg.dataset == 'Cortes2025']
    ax.plot(co.molality, co.sigma_Sm, 's', ms=MS - 1.5, mfc='none',
            mec=tcolor(20), mew=MEW, zorder=3.4)
    ga = agg[agg.dataset == 'Garrity2026']
    ax.plot(ga.molality, ga.sigma_Sm, '^', ms=MS - 0.5, mfc='none',
            mec=tcolor(25), mew=MEW, zorder=3.4)

    ax.set_xlim(0, 2.7)
    # Cap y at just above the data so the extrapolated model curves (which
    # overshoot at high m) run off the frame instead of squashing the data.
    ytop = 1.08 * max(agg[agg.solute == 'NaCl'].sigma_max.max(),
                      co.sigma_Sm.max(), ga.sigma_Sm.max())
    ax.set_ylim(0, ytop)
    ax.set_yticks(np.arange(0, ytop + 0.01, 5))
    ax.set_xlabel('NaCl molality (mol/kg)')
    ax.set_ylabel(r'Conductivity $\sigma$ (S/m)')
    ax.grid(True, color='#dcdcdc', lw=1.2)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.105, right=0.865, top=0.965, bottom=0.16)
    place_labels(ax, items, fs=FS_LABEL - 2)

    grey = '#444444'
    handles = [
        Line2D([], [], ls='-', lw=LW, color=grey, marker='o', ms=MS - 1.5,
               mfc=grey, mec=PAPER, mew=1.6, label='Mahboub et al. (2026)'),
        Line2D([], [], ls='none', marker='s', ms=MS - 1.5, mfc='none',
               mec=grey, mew=MEW, label='Cortes (2025), 20°C'),
        Line2D([], [], ls='none', marker='^', ms=MS - 0.5, mfc='none',
               mec=grey, mew=MEW, label='Garrity (2026), ≈25°C'),
        Line2D([], [], ls='--', lw=1.6, color=grey, dashes=(5, 3),
               label='McCleskey et al. (2012) model\n(dashed: beyond validity)'),
    ]
    ax.legend(handles=handles, loc='upper left', fontsize=FS_NOTE - 2,
              frameon=False, borderaxespad=0.4, handlelength=2.2,
              labelspacing=0.45)
    return fig


def fig_mgso4(agg, size_in):
    fig, ax = plt.subplots(figsize=size_in)
    items = _mahboub_lines(ax, agg, 'MgSO4')
    ax.set_xlim(0, 1.8)
    ax.set_ylim(0, None)
    ax.set_xlabel(r'MgSO$_4$ molality (mol/kg)')
    ax.set_ylabel(r'Conductivity $\sigma$ (S/m)')
    ax.grid(True, color='#dcdcdc', lw=1.2)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.115, right=0.86, top=0.96, bottom=0.17)
    place_labels(ax, items, fs=FS_LABEL - 2)
    grey = '#444444'
    handles = [Line2D([], [], ls='-', lw=LW, color=grey, marker='o',
                      ms=MS - 1.5, mfc=grey, mec=PAPER, mew=1.6,
                      label='Mahboub et al. (2026)')]
    ax.legend(handles=handles, loc='upper left', fontsize=FS_NOTE - 2,
              frameon=False, borderaxespad=0.4)
    return fig


def save(fig, name):
    for ext in ('png', 'pdf'):
        path = os.path.join(HERE, f'{name}.{ext}')
        fig.savefig(path, dpi=300)
        print('wrote', path)


def main():
    setup()
    sizes = slot_sizes_in()
    agg = consolidate()
    agg.to_csv(os.path.join(HERE, 'benchtop_1bar_consolidated.csv'), index=False)
    print('wrote', os.path.join(HERE, 'benchtop_1bar_consolidated.csv'),
          f'({len(agg)} rows)')
    save(fig_nacl(agg, sizes['NaCl']), 'fig_1bar_nacl')
    save(fig_mgso4(agg, sizes['MgSO4']), 'fig_1bar_mgso4')


if __name__ == '__main__':
    main()

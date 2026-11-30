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
  fig_1bar_others.{png,pdf} -> 'Picture 110'  (replaces fig_1bar_mgso4 on the
      poster; the MgSO4 files stay on disk). Two subpanels, shared y:
      - 'Other single salts': sigma vs molality for MgSO4, NH4Cl, Na2CO3
        (Mahboub, 25 and -10 C) and KCl (Cortes, 20 and 5 C). Solute = colour,
        warm = filled + solid, cold = open + dashed.
      - 'Mixtures': sigma vs TOTAL dissolved-salt molality for the Cortes
        NaCl:MgSO4 ratios (20 C), the Garrity 1.5 NaCl + x MgSO4 probe series
        (room-temperature page only; her 5/10 C pages are excluded because
        the probe temperature-compensation status is unresolved there), and
        the Mahboub 1:1:1 NaCl:MgSO4:Na2CO3 mixture (25 and -10 C).
        The lab's family plots (plot_mixture_families.py) use first-component
        molality on x, but that is degenerate for the Garrity series (NaCl
        fixed at 1.5), so this panel uses total molality for every series;
        both are in the CSV (molality = source first-/per-component value,
        molality_total = sum over components).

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
SLOTS = {'MgSO4': 'Picture 110', 'NaCl': 'Picture 111', 'Others': 'Picture 110'}
# Fallback print sizes (inches), measured from the pptx 2026-11-30; the script
# re-reads them from the pptx when it is present.
SLOT_SIZE_FALLBACK = {'MgSO4': (7.806, 4.986), 'NaCl': (8.366, 5.138),
                      'Others': (7.806, 4.986)}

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
    by_name = {shape.name: (shape.width / 914400.0, shape.height / 914400.0)
               for shape in prs.slides[0].shapes}
    for key, shape_name in SLOTS.items():
        if shape_name in by_name:
            out[key] = by_name[shape_name]
    return out


# ---------------------------------------------------------------- data
# Mixture labels in the consolidated table (the 'solute' column holds the
# system). The Mahboub mixture is 1:1:1 by molality, so 'molality' is the
# per-component value and molality_total = 3x. The Garrity series fixes NaCl
# at 1.5 mol/kg and scans x = MgSO4 molality; 'molality' is the NaCl 1.5
# (first component, the lab's family-plot convention) and
# molality_total = 1.5 + x.
MAHBOUB_MIX = 'NaCl:MgSO4:Na2CO3_1:1:1'
GARRITY_MIX = 'NaCl:MgSO4_1.5:x'


def load_mahboub():
    """Raw Mahboub benchtop rows for the single salts (3 replicates/point).

    sigma == 0 rows are frozen samples (the CSV notes 'Frozen (below eutectic
    point)' for 0.0249 mol/kg MgSO4 at -10 C), not liquid conductivities, and
    are dropped."""
    d = pd.read_csv(os.path.join(REPO, 'mahboub2026', 'Mahboub2026BenchtopData.csv'),
                    comment='#')
    d = d[d.conductivity_Sm > 0]
    return d[d.compound.isin(['NaCl', 'MgSO4', 'NH4Cl', 'Na2CO3'])].copy()


def load_mahboub_mixture():
    """Raw Mahboub 1:1:1 NaCl:MgSO4:Na2CO3 rows ('Mixture' in the CSV;
    concentration_molal is the PER-COMPONENT molality)."""
    d = pd.read_csv(os.path.join(REPO, 'mahboub2026', 'Mahboub2026BenchtopData.csv'),
                    comment='#')
    return d[d.compound == 'Mixture'].copy()


def load_cortes_kcl():
    """Cortes KCl single-salt rows (one reading per molality and T)."""
    d = pd.read_csv(os.path.join(REPO, 'cortes2026', 'Cortes2026BenchtopData.csv'),
                    comment='#')
    d = d[d.compound == 'KCl']
    return d[['compound', 'concentration_molal', 'temperature_C',
              'conductivity_Sm', 'replicate']].reset_index(drop=True)


def mix_total_factor(ratio):
    """'a:b' -> molality_total / first-component molality = 1 + b/a."""
    a, b = (float(x) for x in ratio.split(':'))
    return 1.0 + b / a


def load_cortes_mixtures():
    """Cortes NaCl:MgSO4 ratio mixtures (one reading per condition).

    concentration_molal is the FIRST-component (NaCl) molality, as in
    plot_mixture_families.py; molality_total adds the MgSO4 share."""
    d = pd.read_csv(os.path.join(REPO, 'cortes2026', 'Cortes2026BenchtopData.csv'),
                    comment='#')
    d = d[d.compound.str.startswith('NaCl:MgSO4', na=False)].copy()
    d['ratio'] = d.compound.str.split('_').str[1]
    d['molality_total'] = [m * mix_total_factor(r)
                           for m, r in zip(d.concentration_molal, d.ratio)]
    return d[['compound', 'concentration_molal', 'molality_total',
              'temperature_C', 'conductivity_Sm']].reset_index(drop=True)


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


def load_garrity_mixture():
    """Garrity 1.5 NaCl + x MgSO4 probe series, ROOM-TEMPERATURE page only.

    Page 3 (2026-02-26, 'RT'); the 5 C and 10 C pages (pp. 5-6) are excluded
    entirely: the probe temperature-compensation status is unresolved and the
    correction would be large at those temperatures. The page-3 '1:2' and
    '2:1' rows are ratio mixtures, not part of the 1.5 + x series. As for the
    p.1 NaCl readings, compensation was probably ON, so treated as ~25 C."""
    d = pd.read_csv(os.path.join(REPO, 'cortes2026', 'garrity',
                                 'garrity_probe_readings.csv'), comment='#')
    d = d[(d.solute == 'NaCl:MgSO4') & (d.page == 3)
          & d.concentration.str.startswith('1.5:')].copy()
    d['m_MgSO4'] = d.concentration.str.split(':').str[1].astype(float)
    d['conductivity_Sm'] = [garrity_to_Sm(v, u)
                            for v, u in zip(d.value, d.reading_units)]
    d['temperature_C'] = 25.0   # probe-compensated reading
    return d[['m_MgSO4', 'temperature_C', 'conductivity_Sm',
              'reading']].reset_index(drop=True)


def consolidate():
    """Long table of all plotted points.

    Mahboub and Garrity-mixture rows are per-(solute, molality, T) aggregates
    (mean of replicates, min/max = replicate range); Cortes and Garrity-NaCl
    rows are individual readings with n_readings = 1. The 'solute' column
    holds the mixture system label for mixtures; 'molality' keeps the source
    convention (single-salt, first-component or per-component molality) and
    'molality_total' sums over components (equal to 'molality' for single
    salts)."""
    rows = []

    def add(dataset, solute, m, T, sigma, n, lo, hi, m_total=None):
        rows.append((dataset, solute, m, float(T), sigma, n, lo, hi,
                     m if m_total is None else m_total))

    mah = load_mahboub()
    for (comp, m, T), g in mah.groupby(['compound', 'concentration_molal',
                                        'temperature_C']):
        s = g.conductivity_Sm
        add('Mahboub2026', comp, m, T, s.mean(), len(s), s.min(), s.max())
    for (m, T), g in load_mahboub_mixture().groupby(['concentration_molal',
                                                     'temperature_C']):
        s = g.conductivity_Sm
        add('Mahboub2026', MAHBOUB_MIX, m, T, s.mean(), len(s), s.min(),
            s.max(), m_total=3.0 * m)
    for _, r in load_cortes().iterrows():
        add('Cortes2025', 'NaCl', r.concentration_molal, r.temperature_C,
            r.conductivity_Sm, 1, r.conductivity_Sm, r.conductivity_Sm)
    for _, r in load_cortes_kcl().iterrows():
        add('Cortes2025', 'KCl', r.concentration_molal, r.temperature_C,
            r.conductivity_Sm, 1, r.conductivity_Sm, r.conductivity_Sm)
    for _, r in load_cortes_mixtures().iterrows():
        add('Cortes2025', r.compound, r.concentration_molal, r.temperature_C,
            r.conductivity_Sm, 1, r.conductivity_Sm, r.conductivity_Sm,
            m_total=r.molality_total)
    for _, r in load_garrity().iterrows():
        add('Garrity2026', 'NaCl', r.concentration_molal, r.temperature_C,
            r.conductivity_Sm, 1, r.conductivity_Sm, r.conductivity_Sm)
    for (x, T), g in load_garrity_mixture().groupby(['m_MgSO4',
                                                     'temperature_C']):
        s = g.conductivity_Sm
        add('Garrity2026', GARRITY_MIX, 1.5, T, s.mean(), len(s), s.min(),
            s.max(), m_total=1.5 + x)
    return pd.DataFrame(rows, columns=['dataset', 'solute', 'molality', 'T_C',
                                       'sigma_Sm', 'n_readings', 'sigma_min',
                                       'sigma_max', 'molality_total'])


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

    co = agg[(agg.dataset == 'Cortes2025') & (agg.solute == 'NaCl')]
    ax.plot(co.molality, co.sigma_Sm, 's', ms=MS - 1.5, mfc='none',
            mec=tcolor(20), mew=MEW, zorder=3.4)
    ga = agg[(agg.dataset == 'Garrity2026') & (agg.solute == 'NaCl')]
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


# Solute/system colours for fig_others. Chosen to be distinguishable from
# each other AND from the temperature colormap of the NaCl/MgSO4 figures
# (no blues/cyans/yellows/reds on the single-salt panel; matplotlib tab
# colours). Temperature on this figure is carried by marker fill + line
# style instead: warm = filled + solid, cold = open + dashed.
SALT_COLORS = {'KCl': '#2ca02c',      # tab:green
               'NH4Cl': '#9467bd',    # tab:purple
               'Na2CO3': '#e377c2',   # tab:pink
               'MgSO4': '#8c564b'}    # tab:brown
MIX_COLORS = {'cortes': '#1f77b4',    # tab:blue
              'garrity': '#ff7f0e',   # tab:orange
              'mahboub': '#d62728'}   # tab:red
SALT_TEX = {'KCl': 'KCl', 'NH4Cl': r'NH$_4$Cl',
            'Na2CO3': r'Na$_2$CO$_3$', 'MgSO4': r'MgSO$_4$'}


def _series(ax, g, xcol, col, warm, lw, ms, marker='o'):
    """One sigma-vs-molality series: line + markers + replicate-range bars.
    warm -> solid line, filled markers; cold -> dashed line, open markers."""
    g = g.sort_values(xcol)
    ls = '-' if warm else '--'
    kw = dict(dashes=(5, 3)) if not warm else dict(solid_capstyle='round')
    ax.plot(g[xcol], g.sigma_Sm, ls, color=col, lw=lw, zorder=2.5, **kw)
    ax.errorbar(g[xcol], g.sigma_Sm,
                yerr=[g.sigma_Sm - g.sigma_min, g.sigma_max - g.sigma_Sm],
                fmt=marker, ms=ms, mew=1.4 if warm else MEW - 0.4, color=col,
                mfc=col if warm else 'none', mec=PAPER if warm else col,
                capsize=0, elinewidth=ELW, zorder=3)


def fig_others(agg, size_in):
    """Two subpanels at slot print size: other single salts | mixtures."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=size_in, sharey=True)
    lw, ms = LW - 0.8, MS - 3.0
    grey = '#444444'

    # ---- left: other single salts, warm + coldest-available isotherms
    for solute, (Tw, Tc) in (('MgSO4', (25, -10)), ('NH4Cl', (25, -10)),
                             ('Na2CO3', (25, -10)), ('KCl', (20, 5))):
        col = SALT_COLORS[solute]
        sub = agg[agg.solute == solute]
        for T, warm in ((Tw, True), (Tc, False)):
            _series(axL, sub[sub.T_C == T], 'molality', col, warm, lw, ms)
    axL.set_xlim(0, 2.0)
    axL.set_xticks([0, 0.5, 1.0, 1.5])   # no 2.0: keeps the panel gap clear
    axL.set_xlabel('Molality (mol/kg)')
    axL.set_ylabel(r'Conductivity $\sigma$ (S/m)')
    handles = [Line2D([], [], ls='-', lw=lw, color=SALT_COLORS[s], marker='o',
                      ms=ms, mfc=SALT_COLORS[s], mec=PAPER, mew=1.4,
                      label=f'{SALT_TEX[s]}  {deg(tw, 0)} / {deg(tc, 0)}')
               for s, tw, tc in (('KCl', 20, 5), ('NH4Cl', 25, -10),
                                 ('Na2CO3', 25, -10), ('MgSO4', 25, -10))]
    handles += [
        Line2D([], [], ls='-', lw=lw, color=grey, marker='o', ms=ms, mfc=grey,
               mec=PAPER, mew=1.4, label='filled, solid: warm'),
        Line2D([], [], ls='--', lw=lw, color=grey, dashes=(5, 3), marker='o',
               ms=ms, mfc='none', mec=grey, mew=MEW - 0.4,
               label='open, dashed: cold')]
    axL.legend(handles=handles, loc='upper left', fontsize=FS_NOTE - 3,
               frameon=False, borderaxespad=0.25, handlelength=1.9,
               labelspacing=0.32, handletextpad=0.5)

    # ---- right: mixtures vs total dissolved-salt molality
    co = agg[(agg.dataset == 'Cortes2025') & (agg.T_C == 20)
             & agg.solute.str.startswith('NaCl:MgSO4_')]
    c_col = MIX_COLORS['cortes']
    _series(axR, co[co.solute == 'NaCl:MgSO4_1:1'], 'molality_total',
            c_col, True, lw, ms)
    for ratio, dx, dy in (('1:1', -0.02, -1.15), ('1:2', 0.07, -0.9),
                          ('2:1', 0.07, 0.55)):
        r = co[co.solute == f'NaCl:MgSO4_{ratio}'].sort_values('molality_total')
        if ratio != '1:1':
            axR.plot(r.molality_total, r.sigma_Sm, 'o', ms=ms, mfc=c_col,
                     mec=PAPER, mew=1.4, zorder=3)
        axR.text(r.molality_total.iloc[-1] + dx, r.sigma_Sm.iloc[-1] + dy,
                 ratio, color=c_col, fontsize=FS_NOTE - 3, fontweight='bold',
                 va='center', zorder=4)

    ga = agg[agg.solute == GARRITY_MIX]
    _series(axR, ga, 'molality_total', MIX_COLORS['garrity'], True, lw, ms,
            marker='^')

    ma = agg[agg.solute == MAHBOUB_MIX]
    for T, warm in ((25, True), (-10, False)):
        _series(axR, ma[ma.T_C == T], 'molality_total', MIX_COLORS['mahboub'],
                warm, lw, ms, marker='s')

    axR.set_xlim(0, 3.3)
    axR.set_xticks([0, 1, 2, 3])
    axR.set_xlabel('Total molality (mol/kg)')
    # Key as a colour-coded text stack in the empty top band (a legend box
    # with marker handles would collide with the Garrity points).
    key = [('NaCl:MgSO$_4$ ratios (Cortes, 20°C)', c_col, 0.0),
           ('1.5 NaCl + $x$ MgSO$_4$ (Garrity, ≈25°C)',
            MIX_COLORS['garrity'], 0.0),
           ('NaCl:MgSO$_4$:Na$_2$CO$_3$ 1:1:1', MIX_COLORS['mahboub'], 0.0),
           ('(Mahboub, 25 / -10°C)', MIX_COLORS['mahboub'], 0.04)]
    for i, (text, col, indent) in enumerate(key):
        axR.text(0.012 + indent, 0.978 - 0.068 * i, text, color=col,
                 transform=axR.transAxes, ha='left', va='top',
                 fontsize=FS_NOTE - 3)

    ymax = max(agg[agg.solute.isin(SALT_COLORS)].sigma_max.max(),
               co.sigma_Sm.max(), ga.sigma_max.max(), ma.sigma_max.max())
    axL.set_ylim(0, 1.06 * ymax)
    axL.set_yticks(np.arange(0, 1.06 * ymax, 5))
    for ax, title in ((axL, 'Other single salts'), (axR, 'Mixtures')):
        ax.grid(True, color='#dcdcdc', lw=1.2)
        ax.set_axisbelow(True)
        ax.text(0.975, 0.03, title, transform=ax.transAxes, ha='right',
                va='bottom', fontsize=FS_NOTE, color=grey, style='italic')
    fig.subplots_adjust(left=0.107, right=0.985, top=0.965, bottom=0.165,
                        wspace=0.07)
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
    save(fig_others(agg, sizes['Others']), 'fig_1bar_others')


if __name__ == '__main__':
    main()

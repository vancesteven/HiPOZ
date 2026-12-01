#!/usr/bin/env python3
"""
AGU 2026 poster: consolidated 1-bar conductivity vs concentration figures.

Three figures, each built at the EXACT print size of the poster slot it fills
(read from 2026AGU_Vance_Electrical_rev2.pptx with python-pptx), so every font
size in points is the size on the poster. Each is written in TWO variants:
without data-taker names (fig_1bar_<x>.*, these go on the poster; the names
are credited in the poster's own text box) and with names
(fig_1bar_<x>_credited.*). Output formats: png (300 dpi), pdf and svg, both
vector formats with EDITABLE TEXT (svg.fonttype='none', pdf.fonttype=42) for
Illustrator. No legend boxes anywhere: every series carries a direct label in
its own colour.

  fig_1bar_nacl[_credited].{png,pdf,svg} -> 'Picture 111'  NaCl:
      - Mahboub et al. (2026): 6 molalities x 7 temperatures (-10..25 C),
        mean of 3 replicates per point, error bars = replicate range,
        a line per temperature, filled circles, T labels at line ends.
      - Cortes (2025): 20 C, 4 molalities x 6 replicates, all 24 raw points,
        open squares (replicates 1-3 and 4-6 are two sessions; not averaged).
      - Garrity (2026): probe readings 2026-02-05, 5 molalities x 3 readings,
        all 15 raw points, open triangles. Taken BEFORE the probe temperature-
        compensation fix (~2026-03-08, notebook p.4; see the compensation note
        below), so they are ~25 C equivalents, plotted at ~25 C.
      - McCleskey et al. (2012) model curves at 5, 20, 25 C; solid to
        m = 0.7 mol/kg (validated ionic strength), dashed above (extrapolated).
  fig_1bar_mgso4[_credited].{png,pdf,svg} -> MgSO4, Mahboub only (no model:
      MgSO4 associates, so total-molality MC12 would overestimate sigma).
  fig_1bar_others[_credited].{png,pdf,svg} -> 'Picture 110'. Two subpanels,
      shared y:
      - 'Other single salts': sigma vs molality for MgSO4, NH4Cl, Na2CO3
        (Mahboub, 25 and -10 C) and KCl (Cortes, 20 and 5 C). Solute = colour,
        warm = filled + solid, cold = open + dashed; each solute+T pair is
        labelled at its line end.
      - 'Mixtures': sigma vs TOTAL dissolved-salt molality for the Cortes
        NaCl:MgSO4 ratios (20 C), the Garrity 1.5 NaCl + x MgSO4 probe series
        (all three notebook pages: ~25 C-equivalent RT page plus the in-situ
        10 C and 5 C pages), and the Mahboub 1:1:1 NaCl:MgSO4:Na2CO3 mixture
        (25 and -10 C). The lab's family plots (plot_mixture_families.py) use
        first-component molality on x, but that is degenerate for the Garrity
        series (NaCl fixed at 1.5), so this panel uses total molality for
        every series; both are in the CSV (molality = source first-/per-
        component value, molality_total = sum over components).

  fig_1bar_mc12dev[_credited].{png,pdf,svg} -> same slot size as
      fig_1bar_others ('Picture 110', fits either slot). Percent deviation
      100*(sigma_measured/sigma_MC12 - 1) vs molality, two subpanels:
      NaCl + KCl against the directly computed (fully dissociated) MC12
      model, and the associating Mahboub salts (MgSO4, NH4Cl, Na2CO3 at
      25 / -10 C) against the WATEQ4F-speciation MC12 values of
      mahboub2026/mahboub_mc12_deviations.csv. Zero line, +-2% band (MC12's
      stated accuracy), grey shading beyond the validated ionic strength
      (m > 0.7 mol/kg, 1:1 salts). Also writes benchtop_1bar_mc12dev.csv
      (the plotted deviations; MC12DEV_COLS).

Garrity probe temperature compensation (date-based split; notebook finding
recorded in coordination/open-questions.md, '2026-10-19 Findings from
labnotes/'): the notebook records discovering ~2026-03-08 that the probe's
temperature compensation was ON and turning it OFF in settings. Readings taken
BEFORE the fix -- the 2026-02-05 pure-NaCl page and the 2026-02-26 RT mixture
page -- are compensated to ~25 C (the 2/5/26 NaCl readings at a written
22.4-22.8 C match 25 C literature values: 47.0/86.4 mS/cm at 0.5/1.0 mol/kg vs
~46.8/85.8 expected at 25 C), and are treated as ~25 C values here. Readings
taken AFTER the fix -- the 2026-03-17 (10 C) and 2026-03-19 (5 C) mixture
pages -- are genuine in-situ values and enter at their per-reading thermometer
temperatures.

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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import make_poster_figures as mp                      # noqa: E402
from make_poster_figures import (                     # noqa: E402
    FS_AXLAB, FS_TICK, FS_TITLE, FS_LABEL, FS_NOTE, LW, MS, MEW, ELW, PAPER,
    deg, place_labels)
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


def setup():
    """Poster style + editable-text vector output (Illustrator)."""
    mp.setup()
    plt.rcParams['svg.fonttype'] = 'none'   # SVG keeps <text> elements
    plt.rcParams['pdf.fonttype'] = 42       # TrueType in PDF (also in mp.setup)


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

    Taken BEFORE the temperature-compensation fix (~2026-03-08, notebook p.4):
    compensation was ON, so the readings written at 22.4-22.8 C are
    compensated to ~25 C (they match 25 C literature values; see the module
    docstring) and are treated as 25 C here. Her Gamry fits are excluded
    (unresolved cell constant)."""
    d = pd.read_csv(os.path.join(REPO, 'cortes2026', 'garrity',
                                 'garrity_probe_readings.csv'), comment='#')
    d = d[(d.solute == 'NaCl') & (d.date == '2026-02-05')].copy()
    d['concentration_molal'] = d.concentration.astype(float)
    d['conductivity_Sm'] = [garrity_to_Sm(v, u)
                            for v, u in zip(d.value, d.reading_units)]
    d['temperature_C'] = 25.0   # probe-compensated reading (pre-fix page)
    return d[['concentration_molal', 'temperature_C', 'conductivity_Sm',
              'reading']].reset_index(drop=True)


def load_garrity_mixture():
    """Garrity 1.5 NaCl + x MgSO4 probe series, ALL THREE notebook pages.

    Date-based temperature-compensation split (fix found ~2026-03-08,
    notebook p.4; coordination/open-questions.md '2026-10-19 Findings from
    labnotes/'):
      - p.3 (2026-02-26, 'RT'): BEFORE the fix, compensation ON -> readings
        are ~25 C equivalents; temperature_C = 25.0.
      - p.5 (2026-03-17, 10 C bath) and p.6 (2026-03-19, 5 C bath): AFTER the
        fix -> genuine in-situ values at the per-reading thermometer T_C
        written on the pages.
    The '1:2' and '2:1' rows on each page are ratio mixtures, not part of the
    1.5 + x series, and are excluded."""
    d = pd.read_csv(os.path.join(REPO, 'cortes2026', 'garrity',
                                 'garrity_probe_readings.csv'), comment='#')
    d = d[(d.solute == 'NaCl:MgSO4')
          & d.concentration.str.startswith('1.5:')].copy()
    d['m_MgSO4'] = d.concentration.str.split(':').str[1].astype(float)
    d['conductivity_Sm'] = [garrity_to_Sm(v, u)
                            for v, u in zip(d.value, d.reading_units)]
    d['temperature_C'] = np.where(d.page == 3, 25.0, d.T_C.astype(float))
    return d[['page', 'm_MgSO4', 'temperature_C', 'conductivity_Sm',
              'reading']].reset_index(drop=True)


def consolidate():
    """Long table of all plotted points.

    Mahboub and Garrity-mixture rows are per-(solute, molality, T) aggregates
    (mean of replicates, min/max = replicate range); Cortes and Garrity-NaCl
    rows are individual readings with n_readings = 1. The 'solute' column
    holds the mixture system label for mixtures; 'molality' keeps the source
    convention (single-salt, first-component or per-component molality) and
    'molality_total' sums over components (equal to 'molality' for single
    salts). Garrity-mixture aggregates are per (notebook page, x): T_C is
    25.0 on the probe-compensated RT page and the mean of the per-reading
    thermometer values on the in-situ 10 C / 5 C pages."""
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
    for (page, x), g in load_garrity_mixture().groupby(['page', 'm_MgSO4']):
        s = g.conductivity_Sm
        add('Garrity2026', GARRITY_MIX, 1.5, g.temperature_C.mean(), s.mean(),
            len(s), s.min(), s.max(), m_total=1.5 + x)
    return pd.DataFrame(rows, columns=['dataset', 'solute', 'molality', 'T_C',
                                       'sigma_Sm', 'n_readings', 'sigma_min',
                                       'sigma_max', 'molality_total'])


# ---------------------------------------------------------------- model
# Fully dissociated ion pairs: exact for NaCl and KCl per the
# sigmaElectricMcCleskey2012 docstring (WATEQ4F leaves both dissociated),
# so no speciation/Reaktoro is needed for these two salts.
MC12_IONS = {'NaCl': ('Na_p1', 'Cl_m1'), 'KCl': ('K_p1', 'Cl_m1')}


def mc12_dissoc(solute, T_C_list, m):
    """McCleskey et al. (2012) sigma(m) for a fully dissociated 1:1 salt
    (NaCl or KCl), S/m. Returns array (nT, nM)."""
    ions = {ion: {'mols': np.asarray(m, float)} for ion in MC12_IONS[solute]}
    return elecCondMcCleskey2012(np.asarray(T_C_list, float), ions)['sigma_Sm']


def mc12_nacl(T_C_list, m):
    """McCleskey et al. (2012) sigma(m) for NaCl (fully dissociated), S/m."""
    return mc12_dissoc('NaCl', T_C_list, m)


def load_mahboub_mc12_csv():
    """Speciation-based MC12 values for Mahboub's associating salts.

    MgSO4, NH4Cl and Na2CO3 associate (or hydrolyse), so MC12 cannot be
    computed here from total molality; mahboub2026/mahboub_mc12_deviations.csv
    (built by mahboub_mc12_deviations.py with WATEQ4F speciation via Reaktoro)
    already holds the corrected, shared-ionic-strength model values
    (model_corrected_Sm) per replicate. Aggregates to one row per
    (solute, molality, T): mean measured sigma, replicate min/max, and the
    (replicate-independent) model value. meas_Sm == 0 rows are frozen samples
    (below the eutectic; the 0.0249 m MgSO4 / -10 C point), not liquid
    conductivities, and are dropped -- same rule as load_mahboub()."""
    d = pd.read_csv(os.path.join(REPO, 'mahboub2026',
                                 'mahboub_mc12_deviations.csv'))
    d = d[(d.meas_Sm > 0) & d.compound.isin(['MgSO4', 'NH4Cl', 'Na2CO3'])]
    rows = []
    for (c, m, T), g in d.groupby(['compound', 'molal', 'T_C']):
        rows.append((c, float(m), float(T), g.meas_Sm.mean(),
                     g.model_corrected_Sm.iloc[0], g.meas_Sm.min(),
                     g.meas_Sm.max()))
    return pd.DataFrame(rows, columns=['solute', 'molality', 'T_C',
                                       'sigma_meas', 'sigma_mc12',
                                       'sigma_min', 'sigma_max'])


def mc12dev_table(agg):
    """Percent deviations of the 1-bar benchtop data from MC12.

    dev_pct = 100 * (sigma_measured / sigma_MC12 - 1). One row per plotted
    point of fig_mc12dev: Mahboub NaCl per-(m, T) aggregates at all 7
    temperatures, every raw Cortes NaCl (20 C) / Garrity NaCl (~25 C
    probe-compensated, evaluated against MC12 at 25 C) reading, Cortes KCl at
    20 and 5 C -- all with MC12 computed directly (fully dissociated) -- and
    the Mahboub MgSO4/NH4Cl/Na2CO3 aggregates at 25 and -10 C with the
    speciation-based MC12 from mahboub_mc12_deviations.csv (mc12_source =
    'mahboub_csv'). dev_lo/dev_hi map the replicate range into deviation
    space (equal to dev_pct for single readings); they feed the figure's
    error bars and are not written to the CSV."""
    rows = []

    def add(dataset, solute, m, T, meas, mc12, src, lo=None, hi=None):
        rows.append(dict(
            dataset=dataset, solute=solute, molality=float(m), T_C=float(T),
            sigma_meas_Sm=meas, sigma_mc12_Sm=mc12,
            dev_pct=100.0 * (meas / mc12 - 1.0), mc12_source=src,
            dev_lo=100.0 * ((meas if lo is None else lo) / mc12 - 1.0),
            dev_hi=100.0 * ((meas if hi is None else hi) / mc12 - 1.0)))

    for _, r in agg[(agg.dataset == 'Mahboub2026')
                    & (agg.solute == 'NaCl')].iterrows():
        mc = float(mc12_dissoc('NaCl', [r.T_C], [r.molality])[0, 0])
        add('Mahboub2026', 'NaCl', r.molality, r.T_C, r.sigma_Sm, mc,
            'direct', r.sigma_min, r.sigma_max)
    for ds in ('Cortes2025', 'Garrity2026'):
        for _, r in agg[(agg.dataset == ds) & (agg.solute == 'NaCl')].iterrows():
            mc = float(mc12_dissoc('NaCl', [r.T_C], [r.molality])[0, 0])
            add(ds, 'NaCl', r.molality, r.T_C, r.sigma_Sm, mc, 'direct')
    kcl = agg[(agg.dataset == 'Cortes2025') & (agg.solute == 'KCl')
              & agg.T_C.isin([20.0, 5.0])]
    for _, r in kcl.iterrows():
        mc = float(mc12_dissoc('KCl', [r.T_C], [r.molality])[0, 0])
        add('Cortes2025', 'KCl', r.molality, r.T_C, r.sigma_Sm, mc, 'direct')
    sp = load_mahboub_mc12_csv()
    for _, r in sp[sp.T_C.isin([25.0, -10.0])].iterrows():
        add('Mahboub2026', r.solute, r.molality, r.T_C, r.sigma_meas,
            r.sigma_mc12, 'mahboub_csv', r.sigma_min, r.sigma_max)
    return pd.DataFrame(rows)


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


def fig_nacl(agg, size_in, credited=False):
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

    # Direct labels instead of a legend box (no legend anywhere). At this
    # print size 13 pt of text is about 0.8 S/m tall and a character is about
    # 0.04 mol/kg wide, so clearances below are >= one text height.
    # Cortes 20 C squares: label below-right of the last (1.5 mol/kg) cluster,
    # in the open wedge between the 20 C and 5 C Mahboub lines.
    co_end = co[co.molality == co.molality.max()]
    ax.annotate('20°C', (co_end.molality.iloc[0], co_end.sigma_Sm.min()),
                xytext=(14, -18), textcoords='offset points', ha='left',
                va='top', color=tcolor(20), fontsize=FS_NOTE - 2,
                fontweight='bold', zorder=4)
    # Garrity ~25 C triangles: label just right of the last (2.0 mol/kg)
    # triangle, in the gap between the 25 C and 20 C Mahboub lines.
    ga_end = ga[ga.molality == ga.molality.max()]
    ax.annotate('≈25°C', (ga_end.molality.iloc[0],
                                    ga_end.sigma_Sm.min()),
                xytext=(10, -6), textcoords='offset points', ha='left',
                va='center', color=tcolor(25), fontsize=FS_NOTE - 2,
                fontweight='bold', zorder=4)
    # McCleskey model: once, small grey italic by the 25 C dashed (extra-
    # polated) climb at top centre, clear of the data lines.
    ax.text(0.86, 0.945 * ytop,
            'McCleskey et al. (2012) model\n(dashed: extrapolated)',
            color='#777777', fontsize=FS_NOTE - 3, style='italic',
            ha='left', va='top', zorder=4)
    if credited:
        # Names go in a stacked attribution block in the empty lower right
        # (between the -10 C Mahboub line and the x axis): the marker
        # clusters themselves have no room for long labels. Right-aligned at
        # x = 2.59; the Mahboub line is short enough to clear the -10 C curve.
        for y_frac, txt, col in (
                (0.200, 'Mahboub et al. (2026)', tcolor(-10)),
                (0.145, 'Cortes (2025): open squares, 20°C', tcolor(20)),
                (0.070, 'Garrity (2026): open triangles\n'
                        '≈25°C (probe-compensated)', tcolor(25))):
            ax.text(0.96 * 2.7, y_frac * ytop, txt, color=col,
                    fontsize=FS_NOTE - 3, fontweight='bold', ha='right',
                    va='center', zorder=4)
    return fig


def fig_mgso4(agg, size_in, credited=False):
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
    if credited:
        ax.text(0.03, 0.96, 'Mahboub et al. (2026)', transform=ax.transAxes,
                ha='left', va='top', color='#444444', fontsize=FS_NOTE - 2,
                style='italic')
    return fig


# Solute/system colours for fig_others. Chosen to be distinguishable from
# each other AND from the temperature colormap of the NaCl/MgSO4 figures
# (no blues/cyans/yellows/reds on the single-salt panel; matplotlib tab
# colours). Temperature on this figure is carried by marker fill + line
# style instead: warm = filled + solid, cold = open + dashed; every line
# carries a direct solute+T label, so no legend is needed.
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


def _end_label(ax, g, xcol, text, col, dx=0.035, dy=0.0, ha='left',
               va='center', fs=None):
    """Direct label at the high-x end of series g, nudged by (dx, dy) data
    units. Every line is labelled, so filled/open needs no key."""
    g = g.sort_values(xcol)
    ax.text(g[xcol].iloc[-1] + dx, g.sigma_Sm.iloc[-1] + dy, text, color=col,
            fontsize=fs if fs is not None else FS_NOTE - 3, fontweight='bold',
            ha=ha, va=va, zorder=4)


def fig_others(agg, size_in, credited=False):
    """Two subpanels at slot print size: other single salts | mixtures.
    All series are direct-labelled; there is no legend and no key stack."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=size_in, sharey=True)
    lw, ms = LW - 0.8, MS - 3.0
    grey = '#444444'

    # ---- left: other single salts, warm + coldest-available isotherms,
    # each line labelled '<solute> <T>' at its line end in the solute colour.
    # (dx, dy, ha, va) per (solute, T), tuned visually against the data; at
    # this print size 13 pt of text is ~1 S/m tall and ~0.05 mol/kg per char.
    off = {('MgSO4', 25): (0.33, 0.76, 'right', 'center'),
           ('MgSO4', -10): (-0.02, 0.65, 'right', 'bottom'),
           ('NH4Cl', 25): (-0.17, 0.2, 'right', 'center'),
           ('NH4Cl', -10): (-0.17, 1.17, 'center', 'center'),
           ('Na2CO3', 25): (-0.49, 2.0, 'left', 'center'),
           ('Na2CO3', -10): (-0.12, -1.26, 'left', 'center'),
           ('KCl', 20): (0.045, 0.45, 'left', 'center'),
           ('KCl', 5): (0.07, -0.04, 'left', 'center')}
    for solute, (Tw, Tc) in (('MgSO4', (25, -10)), ('NH4Cl', (25, -10)),
                             ('Na2CO3', (25, -10)), ('KCl', (20, 5))):
        col = SALT_COLORS[solute]
        sub = agg[agg.solute == solute]
        for T, warm in ((Tw, True), (Tc, False)):
            g = sub[sub.T_C == T]
            _series(axL, g, 'molality', col, warm, lw, ms)
            dx, dy, ha, va = off[(solute, T)]
            _end_label(axL, g, 'molality', f'{SALT_TEX[solute]} {deg(T, 0)}',
                       col, dx=dx, dy=dy, ha=ha, va=va)
    axL.set_xlim(0, 2.0)
    axL.set_xticks([0, 0.5, 1.0, 1.5])   # no 2.0: keeps the panel gap clear
    axL.set_xlabel('Molality (mol/kg)')
    axL.set_ylabel(r'Conductivity $\sigma$ (S/m)')
    if credited:
        axL.text(0.03, 0.875, 'KCl: Cortes (2025)\nothers: Mahboub et al. (2026)',
                 transform=axL.transAxes, ha='left', va='top', color=grey,
                 fontsize=FS_NOTE - 5, style='italic')

    # ---- right: mixtures vs total dissolved-salt molality. Direct labels
    # only; placements are absolute data coordinates chosen against the
    # series endpoints (see the endpoint printout in tests / git history):
    # blue 1:1 ends (3.0, 9.76), 1:2 point (2.25, 7.74), 2:1 point
    # (2.25, 11.39); Garrity RT ends (2.5, 13.31) peaking 13.62, 10 C ends
    # (2.5, 9.01) peaking 9.71, 5 C ends (2.5, 7.77); Mahboub 1:1:1 ends
    # (2.1, 6.47) and (2.1, 3.09). 13 pt of text is ~1 S/m tall here.
    co = agg[(agg.dataset == 'Cortes2025') & (agg.T_C == 20)
             & agg.solute.str.startswith('NaCl:MgSO4_')]
    c_col = MIX_COLORS['cortes']
    _series(axR, co[co.solute == 'NaCl:MgSO4_1:1'], 'molality_total',
            c_col, True, lw, ms)

    def rtext(x, y, text, col, ha='left', va='center', fs=None, style=None):
        axR.text(x, y, text, color=col, fontsize=fs or FS_NOTE - 3,
                 fontweight='bold' if style is None else 'normal', ha=ha,
                 va=va, style=style, zorder=4)

    for ratio, x, y, ha, va in (('1:1', 3.05, 9.76, 'left', 'center'),
                                ('1:2', 2.25, 7.25, 'center', 'top'),
                                ('2:1', 2.17, 11.39, 'right', 'center')):
        r = co[co.solute == f'NaCl:MgSO4_{ratio}'].sort_values('molality_total')
        if ratio != '1:1':
            axR.plot(r.molality_total, r.sigma_Sm, 'o', ms=ms, mfc=c_col,
                     mec=PAPER, mew=1.4, zorder=3)
        rtext(x, y, ratio, c_col, ha=ha, va=va)
    # System label for the ratio family: stacked in the open band between
    # the 1:1 line end and the Garrity RT line.
    blue_label = ('NaCl:MgSO$_4$\n20°C\n(Cortes 2025)' if credited
                  else 'NaCl:MgSO$_4$\n20°C')
    rtext(2.7 if credited else 2.78, 11.6, blue_label, c_col, ha='center',
          fs=FS_NOTE - 4 if credited else FS_NOTE - 3)

    # Garrity 1.5 NaCl + x MgSO4: probe-compensated ~25 C RT page (filled,
    # solid) plus the in-situ 10 C and 5 C pages (open, dashed), all in the
    # same system colour; each line gets its T at the line end.
    g_col = MIX_COLORS['garrity']
    ga = agg[agg.solute == GARRITY_MIX]
    g_rt = ga[ga.T_C > 20]
    g_10 = ga[(ga.T_C > 8) & (ga.T_C < 12)]
    g_5 = ga[ga.T_C < 8]
    _series(axR, g_rt, 'molality_total', g_col, True, lw, ms, marker='^')
    _series(axR, g_10, 'molality_total', g_col, False, lw, ms, marker='^')
    _series(axR, g_5, 'molality_total', g_col, False, lw, ms, marker='^')
    rtext(2.58, 13.4, '≈25°C', g_col)
    rtext(2.58, 8.75, '10°C', g_col)
    rtext(2.62, 7.45, '5°C', g_col)
    # System label above the RT line (plenty of headroom: RT peaks at 13.62).
    rtext(1.65, 14.3, '1.5 NaCl + $x$ MgSO$_4$'
          + (' (Garrity 2026)' if credited else ''), g_col, ha='center',
          va='bottom', fs=FS_NOTE - 4 if credited else None)
    if credited:
        # Compensation caveat for the ~25 C (pre-fix) Garrity series, in the
        # empty bottom band left of the panel title, below the red dashed run.
        rtext(0.38, 0.55, '(≈25°C: probe-compensated)', g_col,
              fs=FS_NOTE - 5, style='italic')

    m_col = MIX_COLORS['mahboub']
    ma = agg[agg.solute == MAHBOUB_MIX]
    for T, warm in ((25, True), (-10, False)):
        _series(axR, ma[ma.T_C == T], 'molality_total', m_col, warm, lw, ms,
                marker='s')
    rtext(2.1, 5.9, '25°C', m_col, ha='center', va='top')
    rtext(2.2, 3.09, '−10°C', m_col)
    rtext(0.12, 10.2, '1:1:1 (+Na$_2$CO$_3$)'
          + ('\n(Mahboub 2026)' if credited else ''), m_col,
          fs=FS_NOTE - 4 if credited else None)

    axR.set_xlim(0, 3.3)
    axR.set_xticks([0, 1, 2, 3])
    axR.set_xlabel('Total molality (mol/kg)')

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


BAND_COLOR = '#dfe9df'      # +-2% band: MC12's stated accuracy
EXTRAP_COLOR = '#efefef'    # beyond-validity background shading


def _dev_series(ax, g, col, warm, lw, ms, marker='o', line=True):
    """One deviation-vs-molality series, fig_others conventions: warm ->
    solid line + filled markers, cold -> dashed + open; error bars are the
    replicate range mapped into deviation space (dev_lo/dev_hi)."""
    g = g.sort_values('molality')
    if line:
        ls = '-' if warm else '--'
        kw = dict(solid_capstyle='round') if warm else dict(dashes=(5, 3))
        ax.plot(g.molality, g.dev_pct, ls, color=col, lw=lw, zorder=2.5, **kw)
    ax.errorbar(g.molality, g.dev_pct,
                yerr=[g.dev_pct - g.dev_lo, g.dev_hi - g.dev_pct],
                fmt=marker, ms=ms, mew=1.4 if warm else MEW - 0.4, color=col,
                mfc=col if warm else 'none', mec=PAPER if warm else col,
                capsize=0, elinewidth=ELW, zorder=3)


def fig_mc12dev(dev, size_in, credited=False):
    """Percent deviation from McCleskey et al. (2012) vs molality, at the
    fig_1bar_others slot size. Two subpanels (independent y: the speciated
    salts deviate by tens of percent, the 1:1 salts by ~10):
      - left, 'NaCl & KCl': direct MC12 (fully dissociated). Mahboub NaCl
        isotherms at all 7 T (tcolor, T labels at line ends), Cortes NaCl
        20 C open squares, Garrity NaCl ~25 C open triangles (probe-
        compensated, vs MC12 at 25 C), Cortes KCl at 20/5 C in the
        fig_others KCl green.
      - right, 'speciated salts': MgSO4, NH4Cl, Na2CO3 at 25 / -10 C with
        the WATEQ4F-speciation MC12 from mahboub_mc12_deviations.csv
        (associating salts: MC12 from total molality would be wrong).
    Both panels: zero line, light +-2% band (MC12's stated accuracy) and, on
    the left, grey shading beyond the validated ionic strength
    (m > 0.7 mol/kg for these 1:1 salts). On the right the validity limit is
    solute-dependent in m (I_eff: 3m for Na2CO3, up to 4m for MgSO4) and
    -10 C is below the 0-95 C range, so a note replaces the shading."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=size_in)
    lw, ms = LW - 0.8, MS - 3.0
    grey = '#444444'

    # ---- left: NaCl + KCl against direct (fully dissociated) MC12.
    xmaxL, yloL, yhiL = 3.05, -18.0, 27.0
    axL.axvspan(MC12_VALID_M, xmaxL, color=EXTRAP_COLOR, zorder=0.3)
    mah = dev[(dev.dataset == 'Mahboub2026') & (dev.solute == 'NaCl')]
    items = []
    for T in sorted(mah.T_C.unique()):
        g = mah[mah.T_C == T].sort_values('molality')
        col = tcolor(T)
        _dev_series(axL, g, col, True, lw, ms)
        items.append((g.molality.iloc[-1], g.dev_pct.iloc[-1], deg(T, 0), col))
    co = dev[(dev.dataset == 'Cortes2025') & (dev.solute == 'NaCl')]
    axL.plot(co.molality, co.dev_pct, 's', ms=ms, mfc='none', mec=tcolor(20),
             mew=MEW - 0.4, zorder=3.4)
    ga = dev[(dev.dataset == 'Garrity2026') & (dev.solute == 'NaCl')]
    axL.plot(ga.molality, ga.dev_pct, '^', ms=ms + 1.0, mfc='none',
             mec=tcolor(25), mew=MEW - 0.4, zorder=3.4)
    kcl = dev[dev.solute == 'KCl']
    k_col = SALT_COLORS['KCl']
    for T, warm in ((20.0, True), (5.0, False)):
        g = kcl[kcl.T_C == T]
        _dev_series(axL, g, k_col, warm, lw, ms)
    # KCl labels: the wedge right of the line ends (m = 1.5) is blocked by
    # the 1.7112 mol/kg Mahboub error-bar column, so both labels sit in the
    # empty band above/right of it, tied to their line ends by thin leaders.
    for T, xy, xytext in ((5.0, (1.53, 5.9), (1.58, 9.3)),
                          (20.0, (1.54, 2.2), (2.04, 5.9))):
        axL.annotate(f'KCl {deg(T, 0)}', xy, xytext=xytext, ha='left',
                     va='bottom' if T == 5 else 'center', color=k_col,
                     fontsize=FS_NOTE - 3, fontweight='bold', zorder=4,
                     arrowprops=dict(arrowstyle='-', color=k_col, lw=1.4,
                                     shrinkA=2, shrinkB=2))
    # Cortes 20 C squares: label left of the lower 0.5 mol/kg session
    # cluster (same tan as the Mahboub 20 C line: same temperature).
    axL.annotate('20°C', (0.5, 6.55), xytext=(-9, 0),
                 textcoords='offset points', ha='right', va='center',
                 color=tcolor(20), fontsize=FS_NOTE - 3, fontweight='bold',
                 zorder=4)
    # Garrity ~25 C triangles: label left of the isolated 2.0 mol/kg cluster
    # (below it would collide with the credited attribution block).
    axL.annotate('≈25°C', (2.0, ga[ga.molality == 2.0].dev_pct.mean()),
                 xytext=(-14, 0), textcoords='offset points', ha='right',
                 va='center', color=tcolor(25), fontsize=FS_NOTE - 3,
                 fontweight='bold', zorder=4)
    axL.set_xlim(0, xmaxL)
    axL.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    axL.set_ylim(yloL, yhiL)
    axL.set_yticks(np.arange(-15, yhiL, 5))
    axL.set_ylabel('Deviation from\nMcCleskey et al. (2012) (%)',
                   fontsize=FS_AXLAB - 4)
    axL.text(1.85, yhiL - 1.0, 'beyond MC12 validity\n(m > 0.7 mol/kg)',
             color='#888888', fontsize=FS_NOTE - 5, style='italic',
             ha='center', va='top', zorder=4)
    if credited:
        axL.text(0.03, 0.02, 'NaCl: Mahboub et al. (2026),\n'
                 '  Cortes (2025) squares,\n  Garrity (2026) triangles\n'
                 '  (≈25°C probe-comp.)\nKCl: Cortes (2025)',
                 transform=axL.transAxes, ha='left', va='bottom', color=grey,
                 fontsize=FS_NOTE - 6, style='italic', zorder=4,
                 linespacing=1.0)

    # ---- right: associating salts vs the speciation-based MC12 of
    # mahboub_mc12_deviations.csv (25 / -10 C, fig_others colours).
    # (dx, dy, ha, va) per (solute, T), tuned visually. Na2CO3 -10 C is
    # labelled at its line START (the end-of-line wedge at y ~ 12-16 is
    # taken by the NH4Cl -10 C run and the MgSO4 -10 C label).
    off = {('MgSO4', 25): (0.06, 0, 'left', 'center'),
           ('MgSO4', -10): (0.06, 0, 'left', 'center'),
           ('NH4Cl', 25): (0.06, 0, 'left', 'center'),
           ('NH4Cl', -10): (0.06, 0, 'left', 'center'),
           ('Na2CO3', 25): (0.06, 0, 'left', 'center')}
    for solute in ('MgSO4', 'NH4Cl', 'Na2CO3'):
        col = SALT_COLORS[solute]
        sub = dev[dev.solute == solute]
        for T, warm in ((25.0, True), (-10.0, False)):
            g = sub[sub.T_C == T]
            _dev_series(axR, g, col, warm, lw, ms)
            if (solute, int(T)) not in off:
                continue
            dx, dy, ha, va = off[(solute, int(T))]
            _end_label(axR, g.rename(columns={'dev_pct': 'sigma_Sm'}),
                       'molality', f'{SALT_TEX[solute]} {deg(T, 0)}', col,
                       dx=dx, dy=dy, ha=ha, va=va)
    axR.text(0.16, 29.5, f"{SALT_TEX['Na2CO3']} {deg(-10, 0)}",
             color=SALT_COLORS['Na2CO3'], fontsize=FS_NOTE - 3,
             fontweight='bold', ha='left', va='center', zorder=4)
    axR.set_xlim(0, 3.15)
    axR.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    axR.set_ylim(-20, 63)
    axR.set_yticks(np.arange(-20, 63, 10))
    note = ('speciated MC12 (WATEQ4F)' + (':\nmahboub_mc12_deviations.csv'
                                          if credited else '')
            + '\nvalidity: I$_{eff}$ ≤ 0.7 mol/kg, 0–95°C\n'
              '(most points beyond; −10°C all)')
    axR.text(0.97, 0.97, note, transform=axR.transAxes, ha='right', va='top',
             color='#888888', fontsize=FS_NOTE - 5, style='italic', zorder=4)
    for ax, title in ((axL, 'NaCl & KCl'), (axR, 'Speciated salts')):
        ax.axhline(0.0, color='#777777', lw=1.8, zorder=1.2)
        ax.axhspan(-2, 2, color=BAND_COLOR, zorder=0.4)
        ax.grid(True, color='#dcdcdc', lw=1.2)
        ax.set_axisbelow(True)
        ax.set_xlabel('Molality (mol/kg)')
        ax.text(0.975, 0.03, title, transform=ax.transAxes, ha='right',
                va='bottom', fontsize=FS_NOTE, color=grey, style='italic')
    fig.subplots_adjust(left=0.135, right=0.99, top=0.965, bottom=0.165,
                        wspace=0.24)
    place_labels(axL, items, fs=FS_LABEL - 5, x_off_frac=0.008)
    return fig


def save(fig, name):
    for ext in ('png', 'pdf', 'svg'):
        path = os.path.join(HERE, f'{name}.{ext}')
        fig.savefig(path, dpi=300)
        print('wrote', path)
    plt.close(fig)


MC12DEV_COLS = ['dataset', 'solute', 'molality', 'T_C', 'sigma_meas_Sm',
                'sigma_mc12_Sm', 'dev_pct', 'mc12_source']


def main():
    setup()
    sizes = slot_sizes_in()
    agg = consolidate()
    agg.to_csv(os.path.join(HERE, 'benchtop_1bar_consolidated.csv'), index=False)
    print('wrote', os.path.join(HERE, 'benchtop_1bar_consolidated.csv'),
          f'({len(agg)} rows)')
    dev = mc12dev_table(agg)
    dev_csv = os.path.join(HERE, 'benchtop_1bar_mc12dev.csv')
    dev[MC12DEV_COLS].to_csv(dev_csv, index=False)
    print('wrote', dev_csv, f'({len(dev)} rows)')
    for credited, suffix in ((False, ''), (True, '_credited')):
        save(fig_nacl(agg, sizes['NaCl'], credited), f'fig_1bar_nacl{suffix}')
        save(fig_mgso4(agg, sizes['MgSO4'], credited), f'fig_1bar_mgso4{suffix}')
        save(fig_others(agg, sizes['Others'], credited), f'fig_1bar_others{suffix}')
        save(fig_mc12dev(dev, sizes['Others'], credited),
             f'fig_1bar_mc12dev{suffix}')


if __name__ == '__main__':
    main()

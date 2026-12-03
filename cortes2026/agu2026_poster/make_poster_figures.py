#!/usr/bin/env python3
"""
AGU 2026 poster figures (A: sigma vs P, 4 panels; B: relative sigma vs P for 0.9 and
1.9 mol/kg NaCl, 2 panels, with Adams & Hall 1931 to their full 418.9 MPa; C: percent
increase to 200 MPa vs T; D: relative sigma vs P for 0.70 mol/kg KCl with Horne &
Young 1967 digitized isotherms to their full ~438 MPa; E: divalent sulfate sigma(P)
in S/m, three linear panels split by magnitude; F: divalent sulfate pressure ratio
sigma_P/sigma_0.1, Larionov & Kryukov isotherms + Fisher & Fox 25 C cluster).

Same data, run selection, exclusions and anchoring as plot_sigma_P_main.py (it is
imported; nothing is re-fitted). Numbers shown come from poster_facts.compute().
Figures E and F reuse the loaders of plot_sulfate_ff79_larionov.py (conversions
documented there); they do not need poster_facts.compute().

    echo n | python cortes2026/agu2026_poster/make_poster_figures.py

Writes fig_A_sigma_P.{png,pdf}, fig_B_relative_sigma.{png,pdf},
fig_C_pct_increase_vs_T.{png,pdf}, fig_D_kcl_relative_sigma.{png,pdf},
fig_E_sulfate_sigma.{png,pdf}, fig_F_sulfate_ratio.{png,pdf} next to this
file. Each figure is created at its
PRINT size (inches), so every font size in points below is the size on the poster.
PNG at 300 dpi, PDF vector. No LaTeX needed (mathtext).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.cm import ScalarMappable

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poster_facts as pf  # noqa: E402  (imports the main-figure module and sigma_P_sources)
import plot_sulfate_ff79_larionov as sulf  # noqa: E402  (divalent-sulfate loaders, fig_E/fig_F)
pm, src = pf.pm, pf.src

# ---------------------------------------------------------------- style
FS_AXLAB, FS_TICK, FS_TITLE, FS_LABEL, FS_NOTE = 22, 18, 24, 18, 16   # points at print size
LW, MS, MEW, ELW = 3.0, 10.5, 2.4, 2.0
PAPER = 'white'
SIZES = {'A': (26.5, 7.5), 'B': (13.0, 7.5), 'C': (7.0, 6.0), 'D': (7.0, 7.5),
         'E': (11.0, 7.2), 'F': (9.0, 7.4)}   # inches, print size
FLAG_10C = True   # annotate the 9.85 C Aug-2025 isotherm whose 1-bar step looks unsettled (facts h)

# Colour = temperature, continuous, cold = blue ... warm = red. NOT the main figure's
# TEMP_COLORS bins (those are not monotone: violet at 4-8 C, pink at 24-27 C).
T_ANCHORS = [(0, '#13307a'), (9, '#2a7fc4'), (16.5, '#4fb0d6'), (19, '#9c9c9c'), (21.5, '#f4b41a'), (29, '#d5461b'), (36, '#8c1515')]
CMAP = LinearSegmentedColormap.from_list(
    'temp', [((t - T_ANCHORS[0][0]) / (T_ANCHORS[-1][0] - T_ANCHORS[0][0]), c) for t, c in T_ANCHORS])


def tcolor(T):
    return CMAP((min(max(T, 0), 36) - 0) / 36.0)


def cvd_report(Ts):
    """Smallest CAM02-UCS colour difference between isotherms >= 4 K apart, for normal
    vision and simulated deutan/protan/tritan deficiency (severity 100)."""
    from colorspacious import cspace_convert, deltaE
    out = {}
    for name, sp in (('normal', None), ('deuteranopia', 'deuteranomaly'), ('protanopia', 'protanomaly'),
                     ('tritanopia', 'tritanomaly')):
        rgb = np.array([tcolor(T)[:3] for T in Ts])
        if sp:
            rgb = np.clip(cspace_convert(rgb, {'name': 'sRGB1+CVD', 'cvd_type': sp, 'severity': 100}, 'sRGB1'), 0, 1)
        m = np.inf
        for i, a in enumerate(Ts):
            for j, b in enumerate(Ts):
                if j > i and abs(a - b) >= 4:
                    m = min(m, float(deltaE(rgb[i], rgb[j], input_space='sRGB1')))
        out[name] = m
    return out


def setup():
    plt.rcParams.update({
        'text.usetex': False, 'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
        'font.size': FS_TICK, 'axes.labelsize': FS_AXLAB, 'axes.titlesize': FS_TITLE,
        'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'axes.linewidth': 2.0,
        'xtick.major.width': 2.0, 'ytick.major.width': 2.0, 'xtick.major.size': 8, 'ytick.major.size': 8,
        'figure.facecolor': PAPER, 'axes.facecolor': PAPER, 'savefig.facecolor': PAPER,
        'axes.edgecolor': '#222222', 'axes.labelcolor': '#111111', 'text.color': '#111111',
        'pdf.fonttype': 42, 'ps.fonttype': 42})


def deg(T, nd=1):
    return '%.*f\u00b0C' % (nd, T)


def temp_key(ax, rect, title='Our runs: temperature (\u00b0C)'):
    """Small horizontal temperature colour key inset at `rect` (axes fraction),
    using the same CMAP/tcolor scale as the isotherms. Replaces per-run end labels
    where literature curves run through the label column (fig_B, fig_D)."""
    cax = ax.inset_axes(rect)
    cb = ax.figure.colorbar(ScalarMappable(norm=Normalize(0, 36), cmap=CMAP), cax=cax,
                            orientation='horizontal', ticks=[0, 10, 20, 30])
    cb.ax.tick_params(labelsize=FS_TICK - 4, length=4, width=1.2)
    cb.outline.set_linewidth(1.2)
    cax.set_title(title, fontsize=FS_LABEL - 4, pad=6)
    return cb


def place_labels(ax, items, x_off_frac=0.018, fs=FS_LABEL, gap_pts=None):
    """Direct labels right of each curve end. items = (x, y, text, colour) or
    (x, y, text, colour, fontsize) — the optional 5th element overrides fs for that
    label (multi-line text gets proportionally more room). Labels are pushed apart
    vertically (in display space) so none overlap; a thin leader joins a displaced
    label to its curve end."""
    fig = ax.figure
    fig.canvas.draw()
    sizes = [(it[4] if len(it) > 4 else fs) for it in items]
    # vertical extent of each label in points (fontsize x number of lines)
    hgt = [s * (1 + it[2].count('\n')) for s, it in zip(sizes, items)]

    def gap(a, b):  # with uniform single-line items this is the old fs * 1.18
        return (gap_pts or (0.5 * (hgt[a] + hgt[b])) * 1.18) * fig.dpi / 72.0

    tr = ax.transData
    pts = np.array([tr.transform((it[0], it[1])) for it in items])
    order = np.argsort(pts[:, 1])
    ypix = pts[:, 1].copy()
    for k in range(1, len(order)):
        ypix[order[k]] = max(ypix[order[k]], ypix[order[k - 1]] + gap(order[k - 1], order[k]))
    # re-centre the pushed group so labels do not all drift upward
    shift = 0.5 * (np.mean(ypix - pts[:, 1]))
    ypix -= shift
    for k in range(1, len(order)):
        ypix[order[k]] = max(ypix[order[k]], ypix[order[k - 1]] + gap(order[k - 1], order[k]))
    x0, x1 = ax.get_xlim()
    inv = tr.inverted()
    for it, yp, sz, h in zip(items, ypix, sizes, hgt):
        x, y, text, col = it[0], it[1], it[2], it[3]
        xt = x + x_off_frac * (x1 - x0) * 2.2
        yt = inv.transform((0, yp))[1]
        ax.text(xt, yt, text, color=col, fontsize=sz, va='center', ha='left', clip_on=False,
                fontweight='bold')
        g = (gap_pts or h * 1.18) * fig.dpi / 72.0
        if abs(yt - y) > 0.4 * (ax.get_ylim()[1] - ax.get_ylim()[0]) * g / ax.bbox.height:
            ax.plot([x + 0.004 * (x1 - x0), xt - 0.004 * (x1 - x0)], [y, yt], '-', color=col, lw=1.6,
                    clip_on=False, zorder=1)


def draw_points(ax, g, xcol, ycol, col, lo=None, hi=None, fill_desc=True):
    for desc in (True, False):
        q = g.descent.to_numpy() == desc
        if not q.any():
            continue
        kw = dict(fmt='o', ms=MS, mew=MEW, color=col, capsize=0, elinewidth=ELW, zorder=3,
                  mfc=PAPER if desc else col, mec=col if desc else PAPER)
        if lo is None:
            ax.plot(g[xcol][q], g[ycol][q], 'o', ms=MS, mew=MEW, mfc=PAPER if desc else col,
                    mec=col if desc else PAPER, zorder=3)
            ax.lines[-1].set_color(col)
        else:
            ax.errorbar(g[xcol][q], g[ycol][q], yerr=[lo[q], hi[q]], **kw)


# ---------------------------------------------------------------- Fig A
def fig_A(res):
    d = res['d']
    fig, axs = plt.subplots(1, 4, figsize=SIZES['A'])
    panels = [('NaCl 0.5 mol/kg, 0-700 MPa', 'NaCl', 0.5, (-18, 930), np.arange(0, 701, 200)),
              ('NaCl 0.9 mol/kg, 0-200 MPa', 'NaCl', 0.9, (-6, 300), np.arange(0, 201, 50)),
              ('NaCl 1.9 mol/kg, 0-200 MPa', 'NaCl', 1.9, (-6, 300), np.arange(0, 201, 50)),
              ('KCl 0.70 mol/kg, 0-200 MPa', 'KCl', 0.70, (-6, 300), np.arange(0, 201, 50))]
    for ax, (title, sol, m, xl, xt) in zip(axs, panels):
        sub = d[(d.solute == sol) & (abs(d.molality - m) < 0.05)]
        ylo, yhi = sub.sigma_lo.min(), sub.sigma_hi.max()
        pad = 0.08 * (yhi - ylo)
        ax.set_ylim(ylo - pad, yhi + pad * (2.2 if m == 0.5 else 1))
        ax.set_xlim(*xl)
        ax.set_xticks(xt)
        items = []
        for run, g in sub.groupby('run', sort=False):
            col = tcolor(g.T_C.mean())
            P, S = pm.guide(g)
            ax.plot(P, S, '-', color=col, lw=LW, zorder=2, solid_capstyle='round')
            lo = np.sqrt((g.sigma_Sm - g.sigma_lo) ** 2 + (g.unc * g.sigma_Sm) ** 2)
            hi = np.sqrt((g.sigma_hi - g.sigma_Sm) ** 2 + (g.unc * g.sigma_Sm) ** 2)
            draw_points(ax, g, 'P_MPa', 'sigma_Sm', col, lo.to_numpy(), hi.to_numpy())
            items.append((g.P_MPa.max(), S[-1], deg(g.T_C.mean()), col))
        if m == 0.5:
            ah = res['ah']
            up, full = ah['up'], ah['ah']
            ax.plot(up.P_MPa, up.sigma_Sm, '-', color='k', lw=2.4, zorder=2.5)
            ax.plot(full.P_MPa, full.sigma_Sm, 'P', color='k', ms=11, mew=0, zorder=3.5)
            ax.annotate('Adams & Hall (1931),\n25.00\u00b0C (black +)', xy=(330, 4.74), xytext=(300, 5.1),
                        fontsize=FS_LABEL, color='k', ha='center', va='bottom',
                        arrowprops=dict(arrowstyle='-', color='k', lw=1.8, shrinkA=2, shrinkB=2))
        place_labels(ax, items)
        ax.set_title(title, pad=14)
        ax.set_xlabel('Pressure (MPa)')
        ax.grid(True, color='#dcdcdc', lw=1.2)
        ax.set_axisbelow(True)
    axs[0].set_ylabel(r'Conductivity $\sigma$ (S/m)')
    fig.text(0.5, 0.012, 'Colour = temperature.  Filled = compression, open = decompression.  '
             '1-bar values anchored to McCleskey (2011, 2012); 1.9 mol/kg: lab KCl standard.',
             ha='center', va='bottom', fontsize=FS_NOTE, color='#333333')
    fig.subplots_adjust(left=0.055, right=0.992, top=0.90, bottom=0.2, wspace=0.27)
    return fig


def rel_panel(ax, d, solute, m, xlim=(-8, 430), xticks=np.arange(0, 401, 100)):
    """Relative-sigma isotherms sigma(P)/sigma(1 bar) for `solute` at molality m
    (shared by fig_B and fig_D so the normalization cannot drift); returns
    place_labels items. The default xlim covers the full Adams & Hall (1931)
    range (418.9 MPa); fig_D widens it for Horne & Young's ~438 MPa stations.
    Our runs still end at 200 MPa."""
    sub = d[(d.solute == solute) & (abs(d.molality - m) < 0.05)]
    items = []
    ax.axhline(1.0, color='#888888', lw=1.8, zorder=1)
    for run, g in sub.groupby('run', sort=False):
        g = g.sort_values('time')
        s1 = src.first_ambient(g).sigma_Sm
        g = g.assign(ratio=g.sigma_Sm / s1)
        col = tcolor(g.T_C.mean())
        c = np.polyfit(g.P_MPa, g.ratio, 3)
        P = np.linspace(g.P_MPa.min(), g.P_MPa.max(), 200)
        ax.plot(P, np.polyval(c, P), '-', color=col, lw=LW, zorder=2)
        draw_points(ax, g, 'P_MPa', 'ratio', col)
        items.append((P[-1], float(np.polyval(c, P[-1])), deg(g.T_C.mean()), col))
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xlabel('Pressure (MPa)')
    ax.grid(True, color='#dcdcdc', lw=1.2)
    ax.set_axisbelow(True)
    return items


# ---------------------------------------------------------------- Fig B
def fig_B(res):
    d, ah = res['d'], res['ah']
    fig, axs = plt.subplots(1, 2, figsize=SIZES['B'], sharey=True)
    Pg = np.linspace(0.1, 428, 200)   # Pan et al. model curves drawn to the new axis edge

    # ---- left: 0.9 mol/kg, with Adams & Hall and Pan et al. extrapolations
    ax = axs[0]
    rel_panel(ax, d, 'NaCl', 0.9)
    # Adams and Hall, 25 C, 0.5 mol/kg, full range (to 418.9 MPa)
    up = ah['up']
    ax.plot(up.P_MPa, up.sigma_Sm / up.sigma_Sm.iloc[0], '--', color='k', lw=3.0,
            dashes=(5, 2.5), zorder=2.5)
    ax.plot(up.P_MPa, up.sigma_Sm / up.sigma_Sm.iloc[0], 'P', color='k', ms=12, mew=0, zorder=3.5)
    # Pan et al. (2021), extrapolated, at two temperatures inside their T range
    for T in (1.7, 20.6):
        r = pf.pan_curve(0.902, T, Pg)
        ax.plot(Pg, r, ':', color=tcolor(T), lw=4.2, zorder=2.2, dash_capstyle='round')
    ax.set_title('NaCl 0.9 mol/kg', pad=14)
    ax.set_ylabel(r'$\sigma(P)\,/\,\sigma$(1 bar)')

    # ---- right: 1.9 mol/kg (10 wt%), Pan et al. at the top of their fitted concentration range
    ax = axs[1]
    rel_panel(ax, d, 'NaCl', 1.9)
    for T in (1.1, 20.2):
        r = pf.pan_curve(1.900, T, Pg)
        ax.plot(Pg, r, ':', color=tcolor(T), lw=4.2, zorder=2.2, dash_capstyle='round')
    ax.set_title('NaCl 1.9 mol/kg (10 wt%)', pad=14)

    axs[0].set_ylim(0.77, 1.16)   # shared; covers Pan's cold curves down to ~0.78 at 428 MPa
    # The literature curves now run past 200 MPa through the old end-label column,
    # so run temperatures are read from a colour key (top of the right panel,
    # above every curve) instead of per-run end labels.
    temp_key(axs[1], [0.30, 0.86, 0.62, 0.04])
    axs[0].text(215, 0.948, 'Pan et al. (2021),\n20.6\u00b0C, extrapolated', color=tcolor(20.6), fontsize=FS_LABEL - 2,
                va='top', ha='left', fontweight='bold')
    axs[0].text(25, 0.862, 'Pan et al. (2021),\n1.7\u00b0C, extrapolated', color=tcolor(1.7), fontsize=FS_LABEL - 2,
                va='top', ha='left', fontweight='bold')
    axs[0].annotate('Adams & Hall (1931)\n0.5 mol/kg, 25\u00b0C', xy=(395, 1.033), xytext=(425, 1.140), fontsize=FS_LABEL - 3,
                    color='k', va='top', ha='right', fontweight='bold',
                    arrowprops=dict(arrowstyle='-', color='k', lw=1.8, shrinkA=2, shrinkB=4))
    axs[1].text(215, 0.938, 'Pan et al. (2021),\n20.2\u00b0C', color=tcolor(20.2), fontsize=FS_LABEL - 2,
                va='top', ha='left', fontweight='bold')
    axs[1].text(25, 0.862, 'Pan et al. (2021),\n1.1\u00b0C', color=tcolor(1.1), fontsize=FS_LABEL - 2,
                va='top', ha='left', fontweight='bold')
    fig.text(0.5, 0.012, 'Filled = compression, open = decompression.\n'
             'Pan et al. data: 212-1713 MPa; 1.9 mol/kg is the top of their fitted concentration range.',
             ha='center', va='bottom', fontsize=FS_NOTE - 1.5, color='#333333')
    fig.subplots_adjust(left=0.105, right=0.988, top=0.91, bottom=0.17, wspace=0.08)
    return fig


# ---------------------------------------------------------------- Fig D
HY_SPECS = ((0.30, '24.75'), (0.30, '5.50'), (1.00, '18.11'), (1.00, '0.22'))


def fig_D(res):
    """KCl 0.70 mol/kg relative sigma vs P (as fig_B's panels), with Horne & Young
    (1967) digitized K_P/K_1atm isotherms overlaid at their full extent (stations
    to ~438 MPa): dash-dot, no markers, coloured by temperature like our runs.
    Their 0.30 and 1.00 mol/L families (labelled in mol/kg: 0.30 and 1.03, via
    src.kcl_molality at 25 C) bracket our 0.70 mol/kg and the four temperatures
    bracket our run temperatures. Our runs end at 200 MPa."""
    d = res['d']
    fig, ax = plt.subplots(figsize=SIZES['D'])
    rel_panel(ax, d, 'KCl', 0.70, xlim=(-8, 452))
    for c0, lab in HY_SPECS:
        hd = src.with_ratio(src.horne_young_kcl_ratio(c0, lab))
        T = hd.T_C.iloc[0]
        col = tcolor(T)
        ax.plot(hd.P_MPa, hd.ratio, '-.', color=col, lw=1.6, alpha=0.9, zorder=2)
        if lab == '5.50':   # topmost curve: spelt-out label in the free upper-left corner
            k = int((hd.P_MPa - 270).abs().to_numpy().argmin())   # mid-curve anchor, clear of other curves
            ax.annotate('Horne & Young 1967,\n0.30 mol/kg, 5.5°C (dash-dot)',
                        xy=(float(hd.P_MPa.iloc[k]), float(hd.ratio.iloc[k])), xytext=(12, 1.150),
                        fontsize=FS_LABEL - 4, color=col, va='center', ha='left', fontweight='bold',
                        arrowprops=dict(arrowstyle='-', color=col, lw=1.4, shrinkA=4, shrinkB=4))
        else:
            # outside the right edge; label heights chosen so each leader runs clear
            # of the neighbouring curve ends (0.2 C below the 5.5 C end, 18.1 C below
            # the 24.8 C curve, 24.8 C between them)
            y_lab = {'0.22': 1.084, '24.75': 1.064, '18.11': 1.034}[lab]
            ax.annotate(f'H&Y {src.kcl_molality(c0):.2f} mol/kg\n{deg(T)}',
                        xy=(float(hd.P_MPa.iloc[-1]), float(hd.ratio.iloc[-1])), xytext=(464, y_lab),
                        fontsize=FS_LABEL - 5, color=col, va='center', ha='left', fontweight='bold',
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle='-', color=col, lw=1.2, shrinkA=2, shrinkB=3))
    ax.set_ylim(0.968, 1.168)
    ax.set_title('KCl 0.70 mol/kg', pad=14)
    ax.set_ylabel(r'$\sigma(P)\,/\,\sigma$(1 bar)')
    temp_key(ax, [0.53, 0.22, 0.42, 0.035], title='Our runs: T (\u00b0C)')   # free band above sigma = 1, below the curves
    fig.text(0.5, 0.012, 'Filled = compression, open = decompression.\n'
             'Dash-dot: Horne & Young (1967), digitized;\n'
             '0.30 and 1.03 mol/kg bracket our 0.70 mol/kg\n'
             '(H&Y published mol/L; converted at 25°C.)',
             ha='center', va='bottom', fontsize=FS_NOTE - 1.5, color='#333333')
    # right margin grown further: the H&Y end labels now sit at the full-extent
    # curve ends (~392/438 MPa), right at the axis edge
    fig.subplots_adjust(left=0.175, right=0.72, top=0.91, bottom=0.26)
    return fig


# ---------------------------------------------------------------- Fig E
# Divalent sulfates, absolute sigma (S/m) vs P, LINEAR y: three panels split by
# magnitude so each stays linear and readable. Data and conversions come from
# plot_sulfate_ff79_larionov (imported as sulf; derivations in its docstring).
# Larionov & Kryukov are drawn dashed with markers, Fisher & Fox solid with
# markers; L&K 25 C uses the same colour as fig_F's 25 C isotherm.
LAR_COL = dict(sulf.LAR_T_COLORS)        # T_K -> colour, cold -> warm, 298-423 K
FF_COL = {'MgSO4_100.9': '#0e3a72', 'MgSO4_5.007': '#3d76b4', 'MgSO4_0.488': '#8ab4e0',
          'CaSO4': '#2f7d4f', 'CoSO4': '#b0632a', 'NiSO4': '#7b5ea7'}


def _salt_tex(salt):
    return salt[:2] + 'SO$_4$'


def _ff_lab(salt, c0):
    return f'{_salt_tex(salt)} {c0:g}$\\times$10$^{{-4}}$ mol/kg'


def fig_E(res=None):
    """sigma(P) in S/m for the divalent sulfates, linear y, three panels by
    magnitude: (a) ~0.15 S/m (F&F MgSO4 100.9e-4 + L&K 0.01 mol/kg, 25 C),
    (b) ~0.012 S/m (F&F MgSO4/CaSO4/CoSO4/NiSO4 ~5e-4 + L&K 0.0005 mol/kg),
    (c) ~0.0013 S/m (F&F MgSO4 0.488e-4). `res` is ignored (kept for main()'s
    fn(res) loop); only the sulfate loaders are needed."""
    fig, axs = plt.subplots(1, 3, figsize=SIZES['E'],
                            gridspec_kw=dict(width_ratios=[1.0, 1.0, 0.55]))

    def ff(ax, salt, c0, col, lw=LW - 0.6):
        d = sulf.ff79_sigma(salt, 25, c0)
        ax.plot(d.P_MPa, d.sigma_Sm, '-', color=col, lw=lw, marker='o', ms=MS - 2.5,
                mec=PAPER, mew=1.0, zorder=3)
        return d

    def lar(ax, m, col):
        d = sulf.larionov_sigma(m, 298)
        ax.plot(d.P_MPa, d.sigma_Sm, '--', color=col, lw=LW - 0.6, marker='^', ms=MS - 2,
                mec=PAPER, mew=1.0, zorder=4)
        return d

    # ---- (a) ~0.15 S/m
    ax = axs[0]
    d = ff(ax, 'MgSO4', 100.9, FF_COL['MgSO4_100.9'])
    ax.annotate('F&F 1979\nMgSO$_4$\n100.9$\\times$10$^{-4}$', xy=(float(d.P_MPa.iloc[-1]), float(d.sigma_Sm.iloc[-1])),
                xytext=(250, 0.1825), fontsize=FS_LABEL - 2, color=FF_COL['MgSO4_100.9'], va='top', ha='left',
                fontweight='bold', arrowprops=dict(arrowstyle='-', color=FF_COL['MgSO4_100.9'], lw=1.4,
                                                   shrinkA=4, shrinkB=4))
    d = lar(ax, 0.01, LAR_COL[298])
    ax.text(380, 0.1655, 'L&K 1984\n(dashed)\nMgSO$_4$\n0.01 mol/kg', fontsize=FS_LABEL - 3,
            color=LAR_COL[298], va='top', ha='left', fontweight='bold')
    ax.set_title('\u2248 0.01 mol/kg', pad=12, fontsize=FS_TITLE - 4)
    ax.set_ylabel(r'$\sigma$ (S/m)')
    ax.set_ylim(0.150, 0.200)

    # ---- (b) ~0.012 S/m
    # The L&K dashed curve crosses the F&F curve-end region, so labels sit in
    # free space: Ni/Ca/Mg stacked above the L&K maximum with short leaders,
    # Co under its own curve, L&K in the empty lower-left with a leader.
    ax = axs[1]
    stack = {'NiSO4': 0.01368, 'CaSO4': 0.01342, 'MgSO4': 0.01316}
    for salt, c0 in (('NiSO4', 5.292), ('CaSO4', 4.98), ('MgSO4', 5.007), ('CoSO4', 4.847)):
        key = 'MgSO4_5.007' if salt == 'MgSO4' else salt
        d = ff(ax, salt, c0, FF_COL[key], lw=LW - 1.2)
        lab = f'{_salt_tex(salt)} {c0:g}$\\times$10$^{{-4}}$'
        if salt in stack:
            ax.annotate(lab, xy=(float(d.P_MPa.iloc[-1]), float(d.sigma_Sm.iloc[-1])), xytext=(228, stack[salt]),
                        color=FF_COL[key], fontsize=FS_LABEL - 4, va='center', ha='left', fontweight='bold',
                        arrowprops=dict(arrowstyle='-', color=FF_COL[key], lw=1.2, shrinkA=2, shrinkB=5,
                                        relpos=(0.0, 0.5)))
        else:
            ax.text(70, 0.01125, lab, color=FF_COL[key], fontsize=FS_LABEL - 4, va='center', ha='left',
                    fontweight='bold')
    d = lar(ax, 0.0005, LAR_COL[298])
    k = int((d.P_MPa - 686.5).abs().to_numpy().argmin())
    ax.annotate('L&K 1984 (dashed)\nMgSO$_4$\n0.0005 mol/kg',
                xy=(float(d.P_MPa.iloc[k]), float(d.sigma_Sm.iloc[k])), xytext=(70, 0.01092),
                fontsize=FS_LABEL - 4, color=LAR_COL[298], va='top', ha='left', fontweight='bold',
                arrowprops=dict(arrowstyle='-', color=LAR_COL[298], lw=1.4, shrinkA=4, shrinkB=5,
                                relpos=(1.0, 0.85)))
    ax.set_title('\u2248 5\u00d710\u207b\u2074 mol/kg', pad=12, fontsize=FS_TITLE - 4)
    ax.set_ylabel(r'$\sigma$ (mS/m)', fontsize=FS_AXLAB - 2)
    ax.set_ylim(0.0102, 0.0139)
    ax.set_yticks(np.arange(0.0105, 0.01376, 0.0005))
    ax.set_yticklabels([f'{v:g}' for v in np.arange(10.5, 13.76, 0.5)])

    # ---- (c) ~0.0013 S/m
    ax = axs[2]
    d = ff(ax, 'MgSO4', 0.488, FF_COL['MgSO4_0.488'])
    ax.text(12, 0.001374, 'F&F 1979\nMgSO$_4$\n0.488$\\times$10$^{-4}$', fontsize=FS_LABEL - 4,
            color='#4a7bb0', va='top', ha='left', fontweight='bold')
    ax.set_title('0.488\u00d710\u207b\u2074', pad=12, fontsize=FS_TITLE - 4)
    ax.set_ylabel(r'$\sigma$ (mS/m)', fontsize=FS_AXLAB - 2)
    ax.set_ylim(0.00122, 0.00140)
    ax.set_yticks(np.arange(0.00125, 0.00141, 0.00005))
    ax.set_yticklabels([f'{v * 1000:g}' for v in np.arange(0.00125, 0.00141, 0.00005)])

    for ax, xmax, step in zip(axs, (810, 810, 230), (200, 200, 100)):
        ax.set_xlim(-15, xmax)
        ax.set_xticks(np.arange(0, xmax - 5, step))
        ax.set_xlabel('Pressure (MPa)')
        ax.grid(True, color='#dcdcdc', lw=1.2)
        ax.set_axisbelow(True)
    fig.suptitle('Divalent sulfate $\\sigma$(P) at 25\u00b0C', fontsize=FS_TITLE, y=0.985)
    fig.text(0.5, 0.012, 'Fisher & Fox (1979): solid, 1-2000 atm.  Larionov & Kryukov (1984): dashed, to 784.6 MPa.\n'
             'Published \u039b converted to \u03c3 with SeaFreeze water density; concentration labels in mol/kg, '
             'as-published digits\n(F&F published mol/L; difference \u22640.3% at these dilutions). '
             'Flagged misprint cells excluded.',
             ha='center', va='bottom', fontsize=FS_NOTE - 2, color='#333333')
    fig.subplots_adjust(left=0.105, right=0.97, top=0.83, bottom=0.26, wspace=0.42)
    return fig


# ---------------------------------------------------------------- Fig F
def fig_F(res=None):
    """Divalent sulfate pressure ratio sigma_P/sigma_0.1MPa, poster-styled from
    the paper figure's right panel: six L&K 0.01 mol/kg isotherms (25-150 C,
    cold -> warm colours shared with fig_E), the F&F 25 C four-salt ~5e-4
    cluster labelled once, Fisher (1962) MgSO4 0.01 M grey dashed cross-check.
    `res` is ignored (kept for main()'s fn(res) loop)."""
    fig, ax = plt.subplots(figsize=SIZES['F'])
    ax.axhline(1.0, color='#888888', lw=1.8, zorder=1)
    items = []
    for T_K, col in sulf.LAR_T_COLORS:
        d = sulf.larionov_sigma(0.01, T_K)
        ax.plot(d.P_MPa, d.ratio, '--', color=col, lw=LW - 0.6, marker='o', ms=MS - 2.5,
                mec=PAPER, mew=1.0, zorder=4)
        lab = f'{T_K - 273}\u00b0C'
        if T_K == 423:
            lab += '  L&K 1984\n0.01 mol/kg'
        items.append((float(d.P_MPa.iloc[-1]), float(d.ratio.iloc[-1]), lab, col))
    # F&F 25 C ~5e-4 cluster: four salts coincide to < 0.6%; label the braid once
    for i, (salt, c0) in enumerate((('MgSO4', 5.007), ('CaSO4', 4.98), ('CoSO4', 4.847), ('NiSO4', 5.292))):
        key = 'MgSO4_5.007' if salt == 'MgSO4' else salt
        d = sulf.ff79_sigma(salt, 25, c0)
        ax.plot(d.P_MPa, d.ratio, '-', color=FF_COL[key], lw=LW - 1.4, marker='s', ms=MS - 4,
                mec=PAPER, mew=0.8, zorder=3)
        if i == 0:
            ff_end = (float(d.P_MPa.iloc[-1]), float(d.ratio.iloc[-1]))
    ax.annotate('Fisher & Fox 1979, 25\u00b0C:\nMgSO$_4$, CaSO$_4$, CoSO$_4$, NiSO$_4$\n~5\u00d710\u207b\u2074 mol/kg',
                xy=ff_end, xytext=(255, 1.088), fontsize=FS_LABEL - 3, color='#2f7d4f', va='top', ha='left',
                fontweight='bold', arrowprops=dict(arrowstyle='-', color='#2f7d4f', lw=1.4, shrinkA=4, shrinkB=4))
    # Fisher (1962) MgSO4 0.01 M, grey dashed cross-check (lands on L&K 25 C)
    f62 = src.fisher_1962_mgso4_ratio(0.01001)
    ax.plot(f62.P_MPa, f62.ratio, '--', color='#9a9a9a', lw=2.0, marker='D', ms=MS - 4,
            mec=PAPER, mew=0.8, zorder=2)
    ax.annotate('Fisher 1962 (grey)\nMgSO$_4$ 0.01 mol/kg, 25\u00b0C',
                xy=(float(f62.P_MPa.iloc[-1]), float(f62.ratio.iloc[-1])), xytext=(245, 1.152),
                fontsize=FS_LABEL - 4, color='#777777', va='top', ha='left', fontweight='bold',
                arrowprops=dict(arrowstyle='-', color='#9a9a9a', lw=1.4, shrinkA=4, shrinkB=4))
    place_labels(ax, items, fs=FS_LABEL - 1)
    ax.set_xlim(-15, 810)
    ax.set_xticks(np.arange(0, 801, 200))
    ax.set_ylim(0.95, 1.65)
    ax.set_xlabel('Pressure (MPa)')
    ax.set_ylabel(r'$\sigma_P\,/\,\sigma_{0.1\,\mathrm{MPa}}$')
    ax.set_title('Divalent sulfate $\\sigma_P/\\sigma_{0.1\\,\\mathrm{MPa}}$', pad=14)
    ax.grid(True, color='#dcdcdc', lw=1.2)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.012, 'Ratios are \u03c3$_P$/\u03c3$_{0.1}$ = (\u039b$_P$/\u039b$_{0.1}$)\u00d7(\u03c1$_P$/\u03c1$_{0.1}$), '
             'so they sit above the papers\u2019 own \u039b-ratio figures.\n'
             'F&F \u039b(P) uses the compressed concentration c\u2080\u03c1$_r$(P); inverted with SeaFreeze \u03c1$_r$.\n'
             'L&K temperatures 298-423 K (labelled \u00b0C, \u22120.15 K); their 423 K low-P point is at\n'
             'saturated vapor pressure (~0.48 MPa), plotted at 0.1 MPa; flagged misprints excluded.',
             ha='center', va='bottom', fontsize=FS_NOTE - 3, color='#333333')
    fig.subplots_adjust(left=0.105, right=0.82, top=0.92, bottom=0.26)
    return fig


# ---------------------------------------------------------------- Fig C
def fig_C(res):
    t, ah = res['tab'], res['ah']
    fig, ax = plt.subplots(figsize=SIZES['C'])
    spec = [('NaCl 0.5', 'D', '-', 'NaCl 0.5 mol/kg'), ('NaCl 0.9', 's', '--', 'NaCl 0.9 mol/kg'),
            ('NaCl 1.9', 'v', '-.', 'NaCl 1.9 mol/kg'), ('KCl 0.70', '^', ':', 'KCl 0.70 mol/kg')]
    for sol, mk, ls, lab in spec:
        s = t[(t.solution == sol) & t.pct_200.notna()].sort_values('T_C')
        err = s.pct_200_steprange if sol == 'NaCl 0.5' else s.ud_max_pp
        ax.plot(s.T_C, s.pct_200, ls, color='#444444', lw=2.4, zorder=1)
        ax.errorbar(s.T_C, s.pct_200, yerr=err, fmt='none', ecolor='#222222', elinewidth=ELW, capsize=6, capthick=ELW, zorder=2)
        for r, e in zip(s.itertuples(), err):
            ax.plot(r.T_C, r.pct_200, mk, ms=MS + 1.5, mfc=tcolor(r.T_C), mec='#111111', mew=1.6, zorder=3)
    ax.plot([25], [ah['pct_200']], '*', ms=24, mfc='k', mec='k', zorder=4)
    ax.annotate('Adams & Hall (1931)\n0.5 mol/kg, 25\u00b0C', xy=(25, ah['pct_200']), xytext=(29.8, -1.8), fontsize=FS_LABEL - 4,
                ha='center', va='bottom', arrowprops=dict(arrowstyle='-', color='k', lw=1.8, shrinkA=2, shrinkB=14))
    ax.text(37.5, 17.0, 'NaCl 0.5 mol/kg', fontsize=FS_LABEL, ha='right', va='bottom', color='#222222', fontweight='bold')
    ax.annotate('NaCl 0.9 mol/kg', xy=(29.3, 6.3), xytext=(37.5, 8.9), fontsize=FS_LABEL, ha='right', va='bottom',
                color='#222222', fontweight='bold',
                arrowprops=dict(arrowstyle='-', color='#222222', lw=1.5, shrinkA=2, shrinkB=10, relpos=(0.85, 0.0)))
    ax.text(-0.5, -1.7, 'NaCl 1.9 mol/kg', fontsize=FS_LABEL, ha='left', va='bottom', color='#222222', fontweight='bold')
    ax.text(15.0, 14.6, 'KCl\n0.70 mol/kg', fontsize=FS_LABEL, ha='right', va='bottom', color='#222222', fontweight='bold')
    if FLAG_10C:
        r = t[(t.solution == 'NaCl 0.5') & (abs(t.T_C - 9.85) < 0.3)].iloc[0]
        ax.annotate('1-bar step\nunsettled?', xy=(r.T_C, r.pct_200), xytext=(r.T_C + 3.0, r.pct_200 - 1.5), fontsize=FS_LABEL - 2,
                    ha='left', va='center', arrowprops=dict(arrowstyle='-', color='#333333', lw=1.5, shrinkA=2, shrinkB=8))
    ax.set_xlim(-1.5, 38)
    ax.set_ylim(-2.2, 37)
    ax.set_xlabel('Temperature (\u00b0C)')
    ax.set_ylabel(r'$\sigma$ increase to 200 MPa (%)')
    ax.set_title('Increase to 200 MPa', pad=14)
    ax.grid(True, color='#dcdcdc', lw=1.2)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.012, 'Bars: |down - up| (NaCl 0.9, 1.9, KCl);\nstep range (NaCl 0.5, no decompression kept).',
             ha='center', va='bottom', fontsize=FS_NOTE - 1.5, color='#333333')
    fig.subplots_adjust(left=0.15, right=0.975, top=0.91, bottom=0.25)
    return fig


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(HERE, f'{name}.{ext}'), dpi=300)
    plt.close(fig)


def main():
    setup()
    res = pf.compute()
    Ts = sorted(set(res['tab'].T_C.round(2)))
    print('CVD min CAM02-UCS dE between isotherm colours >= 4 K apart:', {k: round(v, 1) for k, v in cvd_report(Ts).items()})
    for key, fn, name in (('A', fig_A, 'fig_A_sigma_P'), ('B', fig_B, 'fig_B_relative_sigma'),
                          ('C', fig_C, 'fig_C_pct_increase_vs_T'),
                          ('D', fig_D, 'fig_D_kcl_relative_sigma'),
                          ('E', fig_E, 'fig_E_sulfate_sigma'), ('F', fig_F, 'fig_F_sulfate_ratio')):
        fig = fn(res)
        save(fig, name)
        w, h = SIZES[key]
        print(f'{name}: print size {w} x {h} in -> {int(w * 300)} x {int(h * 300)} px at 300 dpi')


if __name__ == '__main__':
    main()

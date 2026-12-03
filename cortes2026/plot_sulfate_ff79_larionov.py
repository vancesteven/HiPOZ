#!/usr/bin/env python3
"""Standalone literature figure: divalent sulfate conductivity vs pressure,
Fisher & Fox (1979) and Larionov & Kryukov (1984), both converted to sigma
in S/m from the committed as-published transcription CSVs in literature/.

Left panel  -- absolute sigma (S/m, log y) vs P at ~25 C: Fisher & Fox (1979)
  MgSO4 at three concentrations spanning their 25 C block (0.488, 5.007,
  100.9 x 1e-4 mol/L) plus CaSO4/CoSO4/NiSO4 at the concentration closest to
  5e-4 mol/L, 1-2000 atm; Larionov & Kryukov (1984) MgSO4 0.01 and 0.0005
  mol/kg at 298 K to 784.6 MPa. The Larionov 0.0005 mol/kg curve lands on the
  F&F ~5e-4 cluster (0.5% apart at 1 bar) and their 0.01 mol/kg curve lands on
  F&F 100.9e-4 -- the two data sets cross-validate (L&K's own comparison with
  Fisher 1962, printed in parentheses in their table, agreed to ~1%).

Right panel -- sigma_P / sigma_(0.1 MPa) vs P: Larionov & Kryukov 0.01 mol/kg
  isotherms at all six temperatures (298-423 K, labelled 25-150 C), F&F 25 C
  ratio curves for all four sulfates to 203 MPa, and Fisher (1962) MgSO4
  0.01 M kappa_P/kappa_1 as a grey dashed cross-check. NOTE the sigma ratio
  here is the Lambda ratio TIMES the water density ratio (see conversions
  below), so these curves sit above the papers' own Lambda-ratio figures and
  peak at higher pressure (298 K: sigma ratio peaks at 392.3 MPa, where the
  printed Lambda ratio peaks at 196.1 MPa).

Unit conversions (both exact inversions of the papers' stated definitions):

* Larionov & Kryukov (1984), p. 21 (quoted in the CSV header): molar
  conductivity Lambda = 1000*kappa/(m*rho) with kappa in ohm-1 cm-1, m in
  mol per kg of SOLVENT and rho the PURE-WATER density (their ref. [8]) in
  g/cm3.  Inverting, kappa = Lambda*m*rho/1000 [ohm-1 cm-1 = S/cm], so

      sigma [S/m] = 100*kappa = Lambda * m_molkg * rho_gcm3 / 10

  with rho(T, P) from SeaFreeze 'water1'.  Pin: 0.01 m, 298 K, 0.1 MPa,
  Lambda = 154.6, rho = 0.99705 g/cm3  ->  sigma = 0.15414 S/m.

* Fisher & Fox (1979) print EQUIVALENT conductance Lambda (ohm-1 cm2
  equiv-1) against the 1-atm concentration c0 (mol/L); at pressure they use
  the compressed concentration -- p. 314: "To obtain equivalent conductance
  at elevated pressure, we use molar concentrations obtained by multiplying
  the atmospheric pressure value by the solvent density ratio as shown in
  Table I."  So Lambda(P) = 1000*kappa(P)/C_eq(P) with
  C_eq(P) = 2*c0*rho_r(P) equiv/L (2 equiv/mol for the 2-2 sulfates), and

      sigma [S/m] = 100*kappa = 0.2 * Lambda * c0_molL * rho_r(P)

  with rho_r(P) = rho_w(T,P)/rho_w(T,1 atm) from SeaFreeze 'water1' (the
  paper's own Table I ratio is 1.07464 at 2000 atm vs SeaFreeze 1.0758,
  0.11%).  Pressure stations are true atm: 1 atm = 0.101325 MPa.

Exclusions: F&F Table II cells flagged in the CSV note column (the 14 flags
of fisher_fox_1979_sulfate_NOTES.md, including the physically impossible
NiSO4 15 C, 2.165e-4 M, 1500 atm "191.26") are dropped; the Larionov 0.01 m,
784.6 MPa, 348 K cell (printed 229.9, certainly a misprint for 299.9) is
dropped from its isotherm.  The Larionov 423 K "0.1 MPa" row is at saturated
vapor pressure (their footnote *); its density is evaluated at
P_sat(423.15 K) ~ 0.476 MPa and the point is plotted at the printed 0.1 MPa.

Style matches plot_sulfate_sigma_P_lit.py: usetex off, STIX mathtext,
svg.fonttype 'none' (editable SVG text), pdf.fonttype 42, direct end labels
(no legend), concentrations labelled in mol/kg (F&F's mol/L are dilute, so
the as-published digits carry over via sigma_P_sources.dilute_molality).

Usage:  python cortes2026/plot_sulfate_ff79_larionov.py       (seconds)
Writes: nacl_sigma_P/sulfate_ff79_larionov_sigma_P.{png,pdf,svg}
"""
import os
import sys

import numpy as np
import pandas as pd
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
STEM = 'sulfate_ff79_larionov_sigma_P'
FF_CSV = os.path.join(HERE, 'literature',
                      'fisher_fox_1979_sulfate_tableII_conductance.csv')
LAR_CSV = os.path.join(HERE, 'literature',
                       'larionov_kryukov_1984_mgso4_molar_conductivity.csv')
ATM_MPA = src.ATM_MPA  # 1 atm = 0.101325 MPa
# Saturated vapor pressure of water at 423.15 K (150 C), IAPWS: 0.4762 MPa.
# The Larionov 423 K entry printed in the "0.1 MPa" row is at P_sat (their
# footnote *); its DENSITY is evaluated here, the POINT is drawn at the
# printed 0.1 MPa station.
P_SAT_423K_MPA = 0.476

# F&F 25 C picks: MgSO4 lowest / ~middle / highest c0 of the 25 C block,
# CaSO4/CoSO4/NiSO4 at the concentration closest to 5e-4 mol/L. c0 in
# 1e-4 mol/L as printed. Single-hue blue ramp for MgSO4 (light -> dark with
# concentration), one distinct colour per other salt.
FF_MGSO4 = [(0.488, '#8ab4e0'), (5.007, '#3d76b4'), (100.9, '#0e3a72')]
FF_OTHER = [('CaSO4', 4.98, '#2f7d4f'), ('CoSO4', 4.847, '#b0632a'),
            ('NiSO4', 5.292, '#7b5ea7')]
# Larionov isotherm colours, cold -> warm (25 -> 150 C)
LAR_T_COLORS = [(298, '#2b5f9e'), (323, '#4292c6'), (348, '#74a9cf'),
                (373, '#f4a582'), (398, '#d6604d'), (423, '#b2182b')]
DEG = r'$^\circ$C'


def _style():
    """plot_sulfate_sigma_P_lit.py conventions: no usetex (svg.fonttype='none'
    keeps <text> elements), STIX serif mathtext, TrueType fonts in the PDF."""
    plt.rcParams.update({
        'text.usetex': False, 'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
        'font.size': 11, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'axes.edgecolor': '#52514e', 'axes.labelcolor': INK,
        'xtick.color': '#52514e', 'ytick.color': '#52514e',
    })


def water_rho_gcm3(P_MPa, T_K):
    """Pure-water density (g/cm3) at scalar T_K over an array of P_MPa,
    SeaFreeze 'water1' (verified: (0.1, 298.15) -> 0.99705)."""
    from seafreeze.seafreeze import seafreeze
    P = np.atleast_1d(np.asarray(P_MPa, dtype=float))
    T = np.array([float(T_K)])
    return seafreeze(np.array([P, T], dtype=object), 'water1').rho[:, 0] / 1000.0


def larionov_sigma(conc_molkg, T_K):
    """Larionov & Kryukov (1984) MgSO4 isotherm as sigma (S/m).

    source == 'this_work' rows only; the flagged misprint cell (0.01 m,
    784.6 MPa, 348 K, printed 229.9 for ~299.9) is excluded. sigma =
    Lambda * m * rho / 10 (derivation in the module docstring); rho is the
    pure-water density at (P, T_K + 0.15) -- their x98 K stations are
    x98.15 K (25.00, 50.00, ... C), matching the 0.15414 S/m pin at 298 K.
    'ratio' is sigma / sigma(printed 0.1 MPa row)."""
    d = pd.read_csv(LAR_CSV, comment='#')
    d = d[(d.source == 'this_work') & (d.conc_molkg == conc_molkg)
          & (d.T_K == T_K)]
    d = d[~d.note.fillna('').str.contains('misprint')]
    if d.empty:
        raise ValueError(f'Larionov & Kryukov have no {conc_molkg} m at {T_K} K')
    d = d.sort_values('P_MPa')
    P = d.P_MPa.to_numpy(dtype=float)
    # density pressure: the 423 K "0.1 MPa" entry is at saturation pressure
    P_rho = P.copy()
    if T_K == 423:
        P_rho[P_rho == 0.1] = P_SAT_423K_MPA
    rho = water_rho_gcm3(P_rho, T_K + 0.15)
    sigma = d.Lambda_cm2_ohm1_mol1.to_numpy() * conc_molkg * rho / 10.0
    out = pd.DataFrame({'P_MPa': P, 'Lambda': d.Lambda_cm2_ohm1_mol1.to_numpy(),
                        'rho_gcm3': rho, 'sigma_Sm': sigma})
    out['ratio'] = out.sigma_Sm / out.sigma_Sm[out.P_MPa == 0.1].iloc[0]
    return out


def ff79_sigma(salt, temp_C, c0_1e4):
    """Fisher & Fox (1979) Table II series as sigma (S/m).

    Rows with a non-empty note (the flagged misprint/suspect cells of the
    NOTES file) are excluded. sigma = 0.2 * Lambda * c0 * rho_r (derivation
    and the p. 314 compressed-concentration quote in the module docstring);
    rho_r from SeaFreeze at temp_C. 'ratio' is sigma / sigma(1 atm)."""
    d = pd.read_csv(FF_CSV, comment='#')
    d = d[(d.quantity == 'Lambda') & (d.salt == salt) & (d.temp_C == temp_C)
          & np.isclose(d.c0_1e4_molL, c0_1e4)]
    d = d[d.note.fillna('').str.strip() == '']
    if d.empty:
        raise ValueError(f'F&F 1979 have no clean {salt} {temp_C} C at '
                         f'{c0_1e4}e-4 M')
    d = d.sort_values('P_atm')
    P_MPa = d.P_atm.to_numpy(dtype=float) * ATM_MPA
    rho_r = src.rho_r_water(P_MPa, T_C=temp_C)
    sigma = 0.2 * d.value.to_numpy() * c0_1e4 * 1e-4 * rho_r
    out = pd.DataFrame({'P_MPa': P_MPa, 'P_atm': d.P_atm.to_numpy(dtype=float),
                        'Lambda': d.value.to_numpy(), 'rho_r': rho_r,
                        'sigma_Sm': sigma})
    out['ratio'] = out.sigma_Sm / out.sigma_Sm[out.P_atm == 1].iloc[0]
    return out


def _clab(c0_1e4):
    """Concentration label, mol/kg, keeping the as-published digits (F&F's
    mol/L are dilute: m = c/rho_w differs by ~0.3%, below label precision;
    sigma_P_sources.dilute_molality)."""
    return f'{c0_1e4:g}' + r'$\times$10$^{-4}$'


def build_figure():
    """Two panels: absolute sigma (S/m, log y) and sigma_P/sigma_0.1MPa."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.9))

    # ---------------------------------------------- left: absolute sigma
    items = []
    for c0, col in FF_MGSO4:
        d = ff79_sigma('MgSO4', 25, c0)
        ax1.plot(d.P_MPa, d.sigma_Sm, '-', color=col, lw=1.6, marker='o',
                 ms=4, mec=PAPER, mew=0.5, zorder=4)
        items.append((d.P_MPa.iloc[-1], d.sigma_Sm.iloc[-1],
                      f'MgSO$_4$ {_clab(c0)} — F&F', col))
    for salt, c0, col in FF_OTHER:
        d = ff79_sigma(salt, 25, c0)
        sub = '$_4$'
        ax1.plot(d.P_MPa, d.sigma_Sm, '-', color=col, lw=1.3, marker='s',
                 ms=3.5, mec=PAPER, mew=0.5, zorder=3)
        items.append((d.P_MPa.iloc[-1], d.sigma_Sm.iloc[-1],
                      f'{salt[:2]}SO{sub} {_clab(c0)} — F&F', col))
    for m, ls, mk in ((0.01, '--', '^'), (0.0005, '--', 'v')):
        d = larionov_sigma(m, 298)
        ax1.plot(d.P_MPa, d.sigma_Sm, ls, color=INK, lw=1.3, marker=mk,
                 ms=4.5, mec=PAPER, mew=0.5, zorder=5)
        items.append((d.P_MPa.iloc[-1], d.sigma_Sm.iloc[-1],
                      f'MgSO$_4$ {m:g} mol/kg — L&K', INK, ls))
    ax1.set_yscale('log')
    ax1.set_xlim(-15, 1215)
    ax1.set_xticks(np.arange(0, 801, 200))
    label_ends(ax1, items, 822, gap=0.105, log=True)
    ax1.set_xlabel('Pressure (MPa)')
    ax1.set_ylabel(r'$\sigma$ (S/m)')
    ax1.set_title(f'Divalent sulfate $\\sigma$ at 25 {DEG}', fontsize=11.5)
    ax1.annotate('L&K 0.0005 mol/kg lands on the F&F\n~5$\\times$10$^{-4}$ '
                 'cluster, and their 0.01 mol/kg\non F&F 101$\\times$10$^{-4}$: '
                 'the two data sets\ncross-validate (L&K quote ~1% agreement\n'
                 'with Fisher 1962 at 298 K).',
                 xy=(0.30, 0.42), xycoords='axes fraction', va='top', ha='left',
                 fontsize=8.4, color=INK,
                 bbox=dict(boxstyle='square,pad=0.45', fc=PAPER, ec='#d8d7d3',
                           lw=0.7))

    # -------------------------------------- right: sigma_P / sigma_0.1MPa
    items2 = []
    for T_K, col in LAR_T_COLORS:
        d = larionov_sigma(0.01, T_K)
        ax2.plot(d.P_MPa, d.ratio, '-', color=col, lw=1.7, marker='o', ms=4,
                 mec=PAPER, mew=0.5, zorder=4)
        items2.append((d.P_MPa.iloc[-1], d.ratio.iloc[-1],
                       f'{T_K - 273} {DEG} — L&K 0.01 mol/kg', col))
    # The four F&F ~5e-4 ratio curves coincide to < 0.6% (1.100-1.105 at
    # 2000 atm): draw all four, label the braid once, near its end.
    items2b = []
    ff_ratio = [('MgSO4', 5.007, '#3d76b4')] + FF_OTHER
    for i, (salt, c0, col) in enumerate(ff_ratio):
        d = ff79_sigma(salt, 25, c0)
        ax2.plot(d.P_MPa, d.ratio, '-', color=col, lw=1.1, marker='s', ms=3,
                 mec=PAPER, mew=0.4, zorder=3)
        if i == 0:
            items2b.append((d.P_MPa.iloc[-1], d.ratio.iloc[-1],
                            'Fisher & Fox 1979, 25 ' + DEG + ': MgSO$_4$, '
                            'CaSO$_4$, CoSO$_4$, NiSO$_4$ ~5$\\times$10$^{-4}$ '
                            'mol/kg', col))
    try:  # Fisher (1962) MgSO4 0.01 M kappa_P/kappa_1, grey dashed cross-check
        f62 = src.fisher_1962_mgso4_ratio(0.01001)
        ax2.plot(f62.P_MPa, f62.ratio, '--', color=GREY, lw=1.2, marker='D',
                 ms=3.5, mec=PAPER, mew=0.4, zorder=2)
        items2b.append((f62.P_MPa.iloc[-1], f62.ratio.iloc[-1],
                        f'Fisher 1962 MgSO$_4$ 0.01 mol/kg, 25 {DEG}', GREY,
                        '--'))
    except Exception:
        pass  # optional overlay; the panel stands without it
    ax2.axhline(1.0, color='#9a9a9a', lw=0.8, zorder=1)
    ax2.set_xlim(-15, 1215)
    ax2.set_xticks(np.arange(0, 801, 200))
    ax2.set_ylim(0.95, 1.64)
    label_ends(ax2, items2, 822, gap=0.036)
    over = {items2b[0][2]: 1.035}
    if len(items2b) > 1:
        over[items2b[1][2]] = 1.132  # below the 50 C curve, above the braid
    label_ends(ax2, items2b, 245, gap=0.05, y_override=over)
    ax2.set_xlabel('Pressure (MPa)')
    ax2.set_ylabel(r'$\sigma_P\,/\,\sigma_{0.1\,\mathrm{MPa}}$')
    ax2.set_title(r'Pressure ratio $\sigma_P/\sigma_{0.1\,\mathrm{MPa}}$',
                  fontsize=11.5)

    fig.suptitle('MgSO$_4$ and divalent sulfates under pressure: '
                 'Fisher & Fox (1979) and Larionov & Kryukov (1984)',
                 fontsize=12.5, y=0.985)
    fig.text(0.5, 0.045,
             'F&F published mol/L; labels keep the printed digits in mol/kg '
             r'(difference $\leq$0.3% at these dilutions). Their $\Lambda(P)$ '
             r'uses the compressed concentration $c_0\,\rho_r(P)$ (p. 314); '
             r'inverted here with SeaFreeze $\rho_r$. Ratios shown are '
             r'$\sigma_P/\sigma_{0.1}=(\Lambda_P/\Lambda_{0.1})\times'
             r'(\rho_P/\rho_{0.1})$, so they differ from the papers'
             "' own $\\Lambda$-ratio figures.",
             ha='center', va='bottom', fontsize=7.6, color='#555555')
    fig.text(0.5, 0.012,
             'L&K temperatures are 298–423 K, labelled as rounded '
             f'{DEG} (298 K $\\to$ 25 {DEG}; $-$0.15 K). Their 423 K low-P '
             'point is at saturated vapor pressure (~0.48 MPa, footnote *), '
             'plotted at the printed 0.1 MPa; flagged misprint cells are '
             'excluded.',
             ha='center', va='bottom', fontsize=7.6, color='#555555')
    for ax in (ax1, ax2):
        ax.grid(True, color='#e4e3df', lw=0.6)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.90, bottom=0.165,
                        wspace=0.24)
    return fig


def save_figures(out_dir=OUT):
    """Write <out_dir>/sulfate_ff79_larionov_sigma_P.{png,pdf,svg}."""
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

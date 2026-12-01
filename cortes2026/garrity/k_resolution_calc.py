#!/usr/bin/env python3
"""Computations for cortes2026/garrity/K_resolution.md (2026-12-01).

Arbitrates between the two cell constants from Rose Garrity's 2026-02-19 run:
K = 101.4 1/m (15 mS/cm KCl standard) vs K = 98.4 1/m (2764 uS/cm standard),
using (1) MC12 at each bottle's stated composition, (2) her own NaCl triplets
at 0.5/0.75/1.0 mol/kg vs McCleskey (2011) Table 3, (3) her probe readings.
"""
import sys
import numpy as np
import pandas as pd

REPO = '/Users/svance/src/hipozgenai'
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + '/cortes2026')
from gamryTools import CalStdFit, wKCl_ppt, kcl_std_molal
from vessel_1bar_check import sigma_prior_nacl, _mc12

fits = pd.read_csv(REPO + '/cortes2026/garrity/rosedata_20260219_fits.csv')
fits['T_C'] = fits.T_K - 273.15

cal_cubic = CalStdFit(interpMethod='cubic')
cal_linear = CalStdFit(interpMethod='linear')

rows = []

# ---------------- 1. Standards: implied K under each reference ----------------
std = fits[fits.type == 'standard'].copy()
for _, r in std.iterrows():
    lbl = int(r.std_uScm)
    m_kcl = kcl_std_molal(wKCl_ppt[lbl])
    s_cub = cal_cubic(r.T_K, lbl_uScm=lbl)
    s_lin = cal_linear(r.T_K, lbl_uScm=lbl)
    s_mc12 = _mc12(r.T_C, {'K_p1': m_kcl, 'Cl_m1': m_kcl})
    rows.append(dict(
        block='standard', label=r.label, filename=r.filename, T_C=round(r.T_C, 3),
        m_molal=round(m_kcl, 6), Z_Ohm=r.Z_Ohm,
        sigma_bottle_cubic_Sm=s_cub, sigma_bottle_linear_Sm=s_lin,
        sigma_MC12_Sm=s_mc12,
        K_bottle=s_cub * r.Z_Ohm, K_bottle_linear=s_lin * r.Z_Ohm,
        K_MC12=s_mc12 * r.Z_Ohm,
        bottle_vs_MC12_pct=100 * (s_cub / s_mc12 - 1)))

std_tab = pd.DataFrame(rows)
print('=== Standards ===')
print(std_tab.drop(columns=['block', 'filename']).round(4).to_string(index=False))

# Bottle sigma at exactly 25 C vs label and MC12 at 25 C
print('\nBottle table & MC12 at 25.00 C:')
for lbl in (2764, 15000, 80000):
    m_kcl = kcl_std_molal(wKCl_ppt[lbl])
    s25 = cal_cubic(298.15, lbl_uScm=lbl)
    smc = _mc12(25.0, {'K_p1': m_kcl, 'Cl_m1': m_kcl})
    print(f'  {lbl:>6} uS/cm: m={m_kcl:.5f} mol/kg  bottle(25C)={s25:.4f} S/m  '
          f'MC12(25C)={smc:.4f} S/m  label/MC12-1 = {100*(s25/smc-1):+.2f}%')

K15 = std_tab[std_tab.label == '15mS'].K_bottle.mean()
K2764 = std_tab[std_tab.label == '2764uS'].K_bottle.mean()
K15_mc12 = std_tab[std_tab.label == '15mS'].K_MC12.mean()
K2764_mc12 = std_tab[std_tab.label == '2764uS'].K_MC12.mean()
print(f'\nMean K (bottle table):  15mS {K15:.3f}   2764uS {K2764:.3f}   '
      f'gap {100*(K15/K2764-1):+.2f}%')
print(f'Mean K (MC12 @ composition): 15mS {K15_mc12:.3f}   2764uS {K2764_mc12:.3f}   '
      f'gap {100*(K15_mc12/K2764_mc12-1):+.2f}%')

# ---------------- 2. NaCl triplets vs McCleskey (2011) ----------------
nacl = fits[(fits.comp == 'NaCl') & (fits.w_molal_nominal <= 1.0)].copy()
nacl_rows = []
for _, r in nacl.iterrows():
    s11 = sigma_prior_nacl(min(r.w_molal_nominal, 0.9999), r.T_C)
    nacl_rows.append(dict(
        block='NaCl_vs_MC11', label=r.label, filename=r.filename,
        m_molal=r.w_molal_nominal, T_C=round(r.T_C, 3), Z_Ohm=r.Z_Ohm,
        sigma_MC11_Sm=s11, K_implied_MC11=s11 * r.Z_Ohm,
        sigma_K15_Sm=r.sigma_Sm_K15mS, sigma_K2764_Sm=r.sigma_Sm_K2764uS,
        dev_K15_pct=100 * (r.sigma_Sm_K15mS / s11 - 1),
        dev_K2764_pct=100 * (r.sigma_Sm_K2764uS / s11 - 1)))
nacl_tab = pd.DataFrame(nacl_rows)
print('\n=== NaCl 0.5-1.0 mol/kg vs McCleskey (2011) ===')
print(nacl_tab.drop(columns=['block', 'filename']).round(4).to_string(index=False))
g = nacl_tab.groupby('m_molal').agg(K_implied_MC11=('K_implied_MC11', 'mean'),
                                    dev_K15_pct=('dev_K15_pct', 'mean'),
                                    dev_K2764_pct=('dev_K2764_pct', 'mean'))
print('\nTriplet means:')
print(g.round(3).to_string())
print(f"\nMean implied K over 0.5/0.75/1.0: {nacl_tab.K_implied_MC11.mean():.3f} "
      f"+/- {nacl_tab.groupby('m_molal').K_implied_MC11.mean().std():.3f} (sd over molalities)")
print(f"RMS dev under K15:   {np.sqrt((nacl_tab.dev_K15_pct**2).mean()):.3f}%")
print(f"RMS dev under K2764: {np.sqrt((nacl_tab.dev_K2764_pct**2).mean()):.3f}%")

# ---------------- 3. Probe cross-check ----------------
# p.1 probe readings 2026-02-05, likely temperature-compensated to 25 C.
probe_25C_mScm = {0.5: [47.02, 46.92, 46.75], 0.75: [65.37, 65.42, 65.30],
                  1.0: [86.47, 86.33, 86.28], 1.5: [121.9, 121.9, 121.6],
                  2.0: [145.5, 145.5, 145.3]}
probe_rows = []
for m, vals in probe_25C_mScm.items():
    s25 = np.mean(vals) / 10.0  # S/m
    sub = fits[(fits.comp == 'NaCl') & (fits.w_molal_nominal == m)]
    T_C = sub.T_C.mean()
    Z = sub.Z_Ohm.mean()
    if m <= 1.0:
        ratio = sigma_prior_nacl(min(m, 0.9999), T_C) / sigma_prior_nacl(min(m, 0.9999), 25.0)
        src = 'MC11'
    else:  # outside MC11 tables: use MC12 T-ratio at the same molality (shape only)
        ions = {'Na_p1': m, 'Cl_m1': m}
        ratio = _mc12(T_C, ions) / _mc12(25.0, ions)
        src = 'MC12-ratio (outside validated I)'
    sT = s25 * ratio
    probe_rows.append(dict(
        block='probe', m_molal=m, T_C=round(T_C, 3), Z_Ohm=round(Z, 4),
        sigma_probe_25C_Sm=s25, T_ratio=ratio, T_ratio_src=src,
        sigma_probe_atT_Sm=sT, K_implied_probe=sT * Z,
        dev_K15_pct=100 * (K15 / Z / sT - 1),
        dev_K2764_pct=100 * (K2764 / Z / sT - 1)))
probe_tab = pd.DataFrame(probe_rows)
print('\n=== Probe (2/5, compensated to 25 C) corrected to the Gamry T ===')
print(probe_tab.drop(columns=['block']).round(4).to_string(index=False))

# Probe vs MC11 at 25 C (sanity on the compensation hypothesis)
print('\nProbe(25C-compensated) vs MC11 at 25 C:')
for m in (0.5, 0.75, 1.0):
    s25 = np.mean(probe_25C_mScm[m]) / 10
    print(f'  m={m}: probe {s25:.3f} vs MC11 {sigma_prior_nacl(min(m, 0.9999), 25.0):.3f} S/m '
          f'({100*(s25/sigma_prior_nacl(min(m, 0.9999), 25.0)-1):+.2f}%)')

# ---------------- 4. The 2 mol/kg oddity ----------------
# Molar conductivity Lambda = sigma/m vs sqrt(m) from her own data under each K;
# linear fit over 0.5-1.5, extrapolated to 2.0.
print('\n=== 2 mol/kg check: Lambda(sqrt m) trend from her own 0.5-1.5 data ===')
meas = fits[fits.comp == 'NaCl'].groupby('w_molal_nominal').agg(
    Z=('Z_Ohm', 'mean'), s15=('sigma_Sm_K15mS', 'mean'), s2764=('sigma_Sm_K2764uS', 'mean'),
    cv_pct=('Z_Ohm', lambda z: 100 * z.std() / z.mean()))
print('Triplet Z CV (%):')
print(meas.cv_pct.round(3).to_string())
for col, Kname in (('s15', 'K15mS'), ('s2764', 'K2764uS')):
    mfit = np.array([0.5, 0.75, 1.0, 1.5])
    lam = meas.loc[mfit, col].values / mfit
    p = np.polyfit(np.sqrt(mfit), lam, 1)
    lam2 = np.polyval(p, np.sqrt(2.0))
    pred2 = lam2 * 2.0
    obs2 = meas.loc[2.0, col]
    print(f'{Kname}: predicted sigma(2.0) = {pred2:.3f} S/m, observed {obs2:.3f} '
          f'({100*(obs2/pred2-1):+.2f}%)')
# Probe at 2.0 corrected to Gamry T, vs Gamry
r2 = probe_tab[probe_tab.m_molal == 2.0].iloc[0]
print(f"Probe at 2.0 corrected to {r2.T_C} C: {r2.sigma_probe_atT_Sm:.3f} S/m; "
      f"Gamry K15 {meas.loc[2.0,'s15']:.3f} ({100*(meas.loc[2.0,'s15']/r2.sigma_probe_atT_Sm-1):+.2f}%), "
      f"K2764 {meas.loc[2.0,'s2764']:.3f} ({100*(meas.loc[2.0,'s2764']/r2.sigma_probe_atT_Sm-1):+.2f}%)")

# ---------------- 5. June 18 standards cross-check ----------------
# Labnotes p.7: standards re-measured with the Gamry on 6/18/26 (data/20260618,
# all labelled Default; sweep times match the notebook). The K15/K2764 ratio is
# geometry-independent, so it tests the bottle tables' mutual consistency.
from glob import glob as _glob
from gamryTools import Solution
print('\n=== June 18 standards (data/20260618, sweeps per labnotes p.7) ===')
J18 = {'2764uS': (2764, ['102810', '102903', '102957']),
       '15mS': (15000, ['103326', '103420', '103514']),
       '80mS': (80000, ['103850', '103945', '104040'])}
j18_rows = []
for lab, (lbl, times) in J18.items():
    for t in times:
        f = _glob(f'{REPO}/data/20260618/Default_20260618_{t}_*.txt')[0]
        s = Solution(cmap_name='viridis')
        s.load_file(f)
        s.fit_circuit(circ_type='CPE', initial_guess=None, print_circuit=False,
                      basin_hopping=False, multiproc=False,
                      f_range_hz=1e3 * np.array([10, 100]))
        sig = cal_cubic(s.T_K, lbl_uScm=lbl)
        j18_rows.append(dict(block='june18_standard', label=lab,
                             filename=f.split('/')[-1], m_molal=kcl_std_molal(wKCl_ppt[lbl]),
                             T_C=round(s.T_K - 273.15, 3), Z_Ohm=s.Rcalc_ohm,
                             sigma_bottle_cubic_Sm=sig, K_bottle=sig * s.Rcalc_ohm))
j18 = pd.DataFrame(j18_rows)
print(j18.drop(columns=['block', 'filename']).round(4).to_string(index=False))
Kj = j18.groupby('label').K_bottle.mean()
print(f"June 18 mean K: {Kj.round(3).to_dict()};  "
      f"K15/K2764 = {Kj['15mS']/Kj['2764uS']:.4f} (Feb 19: {K15/K2764:.4f})")

# MC12 at 2.0 mol/kg NaCl (outside validated I_eff <= 0.7; rough context only)
print(f"\nMC12 NaCl 2.0 mol/kg (OUTSIDE validity): "
      f"{_mc12(22.70, {'Na_p1': 2.0, 'Cl_m1': 2.0}):.3f} S/m at 22.70 C, "
      f"{_mc12(25.0, {'Na_p1': 2.0, 'Cl_m1': 2.0}):.3f} at 25 C")

# ---------------- 6. Combined table out ----------------
out = pd.concat([std_tab, nacl_tab, probe_tab, j18], ignore_index=True)
out.to_csv(REPO + '/cortes2026/garrity/K_resolution.csv', index=False, float_format='%.6g')
print('\nwrote cortes2026/garrity/K_resolution.csv')

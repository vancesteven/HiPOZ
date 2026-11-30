#!/usr/bin/env python3
"""Compare our sigma(P) pipeline against the lab zAnalysis configs (Diaz quick analyses).

Diaz's quick plots (e.g. '5 wt% NaCl HPLT.png', '10 wt% NaCl HPLT.png' in this
directory) draw conductivity_Sm straight from the zAnalysis configs. This script
matches every Nov-2026 sweep between those configs and our CPE fits
(diaz_hp_sweep_fits.csv) and prints, per run:

- dR%: our fitted R vs the config's Z_Ohm (fit-method agreement),
- K_ours vs K_cfg: the cell constants each analysis applied,
- dsig%: our UNANCHORED sigma (K_ours/R) vs the config sigma,
- anchor: the McCleskey 1-bar factor the poster/main figure additionally applies
  (from ../nacl_sigma_P/sigma_P_main_anchor_factors.csv; 'False' = recorded, not applied),
- net%: our PLOTTED sigma vs the config sigma (dsig x applied anchor).

See calibration_comparison.md for the interpretation (2026-11-30).
"""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
NEED = ['filename', 'P_MPa', 'T_K', 'type', 'Z_Ohm', 'conductivity_Sm']


def load_configs():
    frames = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'data', '202611*', 'zAnalysis*.csv'))):
        c = pd.read_csv(f)
        if not set(NEED) <= set(c.columns):
            continue  # e.g. 20261117_analyzed has no Z_Ohm
        frames.append(c[NEED])
    cfg = pd.concat(frames, ignore_index=True)
    return cfg[cfg.type == 'measurement'].drop_duplicates(subset='filename', keep='last')


def main():
    ours = pd.read_csv(os.path.join(HERE, 'diaz_hp_sweep_fits.csv'))
    ours = ours[ours.folder.astype(str).str.startswith('202611')]
    af = pd.read_csv(os.path.join(ROOT, 'cortes2026', 'nacl_sigma_P',
                                  'sigma_P_main_anchor_factors.csv')).set_index('run')
    m = ours.merge(load_configs(), on='filename', suffixes=('', '_cfg'))
    print(f'matched sweeps: {len(m)}')
    m['dR_pct'] = 100 * (m.Z_Ohm / m.R - 1)
    m['dsig_pct'] = 100 * ((m.K_cell / m.R) / m.conductivity_Sm - 1)
    m['K_cfg'] = m.conductivity_Sm * m.Z_Ohm
    hdr = ('run', 'K_ours', 'K_cfg', 'dR%', 'dsig%', 'anchor', 'net%')
    print('%-32s %7s %7s %6s %6s %14s %6s' % hdr)
    for run, g in m.groupby('run', sort=False):
        a = af.factor.get(run)
        applied = bool(af.applied.get(run)) if a is not None else False
        net = g.dsig_pct.mean() + 100 * ((a if applied else 1.0) - 1)
        print('%-32s %7.2f %7.2f %+6.2f %+6.2f %8.4f %-5s %+6.2f' % (
            run[:32], g.K_cell.mean(), g.K_cfg.mean(), g.dR_pct.mean(),
            g.dsig_pct.mean(), a if a is not None else float('nan'),
            'True' if applied else 'False', net))


if __name__ == '__main__':
    main()

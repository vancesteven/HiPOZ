"""Consolidated 1-bar benchtop figures (cortes2026/agu2026_poster/benchtop_1bar.py).

Checks the Garrity probe-reading unit conversion, the date-based
temperature-compensation split (pre-fix pages ~25 C-equivalent, post-fix 10 C
and 5 C mixture pages in situ), the consolidation counts for the four
datasets, the Garrity Gamry merge (sigma = K/Z under the approved
K = 101.4 m^-1 recomputed by hand for one triplet, the 2.0 mol/kg flag,
'Default' exclusion), the McCleskey et al. (2012) percent-deviation
table/CSV behind
fig_1bar_mc12dev (one NaCl deviation recomputed by hand from the Table 1
coefficients, speciated-salt rows traced back to
mahboub2026/mahboub_mc12_deviations.csv), and that the generated PNG/PDF/SVG
files exist, with PNG aspect ratios matching the poster slots
('Picture 110'/'Picture 111') and SVGs carrying editable <text> elements
(svg.fonttype='none').
"""
import math
import os
import sys

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTER = os.path.join(REPO, 'cortes2026', 'agu2026_poster')
sys.path.insert(0, POSTER)
sys.path.insert(0, REPO)

import benchtop_1bar as b1  # noqa: E402

STEMS = ['fig_1bar_nacl', 'fig_1bar_mgso4', 'fig_1bar_others',
         'fig_1bar_mc12dev']
ALL_STEMS = STEMS + [s + '_credited' for s in STEMS]


@pytest.fixture(scope='module')
def agg():
    return b1.consolidate()


def test_garrity_unit_conversion_hand_checked():
    # LABNOTES p.1: NaCl 0.5 mol/kg, trial 1 reads 47.02 mS/cm = 4.702 S/m.
    assert b1.garrity_to_Sm(47.02, 'mS/cm') == pytest.approx(4.702)
    # KCl 84 uS/cm standard scale: 85.85 uS/cm = 8.585e-3 S/m.
    assert b1.garrity_to_Sm(85.85, 'uS/cm') == pytest.approx(8.585e-3)
    g = b1.load_garrity()
    row = g[(g.concentration_molal == 0.5) & (g.reading == 1)]
    assert len(row) == 1
    assert row.conductivity_Sm.iloc[0] == pytest.approx(4.702)


def test_horne1966_loader_hand_checked():
    # Horne & Johnson (1966) Table I: 0.10124 M, 14.193 C prints
    # k = 0.008066 ohm^-1 cm^-1 (S/cm) -> 0.8066 S/m; the mol/L label is
    # carried as molality (< 0.5% difference at these dilutions).
    d = b1.load_horne1966()
    assert len(d) == 98
    r = d[(d.conc_label_molL == 0.10124) & (d.temp_C == 14.193)]
    assert len(r) == 1
    assert r.sigma_Sm.iloc[0] == pytest.approx(0.8066)
    assert r.molality.iloc[0] == pytest.approx(0.10124)
    assert not r.flagged.iloc[0] and not r.k_suspect.iloc[0]
    # the five published-'misprint?' rows are flagged ('bold' rows are not)
    assert d.flagged.sum() == 5
    assert sorted(d[d.flagged].temp_C) == [-1.138, 5.720, 6.982, 13.300,
                                           14.123]


def test_horne1966_k_misprint_excluded_from_interpolation():
    d = b1.load_horne1966()
    # The 0.010124 M / 13.300 C row prints k with an extra zero (0.0001246
    # for an implied 0.001236): k_suspect, and dropped from the
    # interpolation support. With it gone the series tops out at 13.122 C,
    # so asking for 13.300 C is extrapolation and must raise -- proof the
    # misprinted row no longer feeds the interpolation.
    bad = d[(d.conc_label_molL == 0.010124) & (d.temp_C == 13.300)]
    assert len(bad) == 1
    assert bad.k_suspect.iloc[0] and bad.flagged.iloc[0]
    with pytest.raises(ValueError):
        b1.horne1966_sigma_at([13.300], conc=0.010124)
    # Just inside the cleaned range the interpolation works and sits on the
    # true (not misprinted) k ~ 0.001236 S/cm level.
    s = b1.horne1966_sigma_at([13.122], conc=0.010124)[0]
    assert s == pytest.approx(0.1232, abs=1e-4)
    # 0.001012 M / 6.982 C ('T or k likely misprinted') is the other
    # k_suspect row; nothing in the plotted 0.10124 M series is excluded.
    assert d.k_suspect.sum() == 2
    assert not d[d.conc_label_molL == 0.10124].k_suspect.any()


def test_horne1966_panel_interpolation_hand_checked():
    # fig_mgso4 panel temperatures inside the 0.10124 M series range are
    # -1 and 5 C (Mahboub isotherms at -10/-6/-3/-1/5/20/25 C). Linear
    # interpolation by hand:
    #   -1 C between (-1.190, 0.5239) and (-0.739, 0.5331 S/m) -> 0.52778
    #    5 C between ( 4.996, 0.6405) and ( 5.140, 0.6431 S/m) -> 0.64057
    s = b1.horne1966_sigma_at([-1.0, 5.0])
    assert s[0] == pytest.approx(0.5239 + (0.190 / 0.451) * 0.0092, abs=2e-4)
    assert s[0] == pytest.approx(0.52778, abs=2e-4)
    assert s[1] == pytest.approx(0.64057, abs=2e-4)


def test_horne1964_loader_and_interpolation_hand_checked():
    # Horne & Courant (1964) Fig. 1 digitization: 25 rows, 0.100 M KCl.
    # T = 2.50 C digitized kappa = 0.007679 ohm^-1 cm^-1 -> 0.7679 S/m.
    d = b1.load_horne1964()
    assert len(d) == 25
    r = d[d.T_degC == 2.50]
    assert len(r) == 1
    assert r.sigma_Sm.iloc[0] == pytest.approx(0.7679)
    assert r.molality.iloc[0] == pytest.approx(0.100)
    assert not r.flagged.iloc[0]
    # the six noted ambiguous digitizations are flagged and excluded from
    # the interpolation support
    assert d.flagged.sum() == 6
    assert sorted(d[d.flagged].T_degC) == [-0.98, 3.77, 5.14, 5.38, 5.62,
                                           8.40]
    # 5 C (the one fig_others KCl panel temperature inside range) then
    # interpolates the nearest CLEAN neighbours 4.96 and 6.76 C (5.14/5.38/
    # 5.62 are flagged): by hand 0.8225 + (0.04/1.80)*(0.8632-0.8225)
    s = b1.horne1964_sigma_at([5.0])[0]
    assert s == pytest.approx(0.8225 + (0.04 / 1.80) * 0.0407, abs=1e-4)
    assert s == pytest.approx(0.82340, abs=1e-4)
    # 20 C (the warm panel KCl temperature) is outside the digitized range:
    # no extrapolation, no point on the figure
    with pytest.raises(ValueError):
        b1.horne1964_sigma_at([20.0])


def test_literature_labels_in_svgs():
    # fig_mgso4 carries the Horne & Johnson (1966) comparison label and
    # fig_others the Horne & Courant (1964, digitized) one, in both
    # variants, as editable SVG text ('&' is XML-escaped, so match around
    # it).
    for stem in ('fig_1bar_mgso4', 'fig_1bar_mgso4_credited'):
        with open(os.path.join(POSTER, stem + '.svg'), encoding='utf-8') as f:
            content = f.read()
        assert 'Horne' in content and 'Johnson 1966' in content, stem
    for stem in ('fig_1bar_others', 'fig_1bar_others_credited'):
        with open(os.path.join(POSTER, stem + '.svg'), encoding='utf-8') as f:
            content = f.read()
        assert 'Horne' in content and 'Courant 1964' in content, stem
        assert '(digitized), KCl 0.1 m, 5' in content, stem


def test_consolidation_counts_new_systems(agg):
    # Mahboub single salts: aggregates of 3 replicates, molalities x 7 temps
    assert len(agg[(agg.dataset == 'Mahboub2026') & (agg.solute == 'NH4Cl')]) == 28   # 4 x 7
    assert len(agg[(agg.dataset == 'Mahboub2026') & (agg.solute == 'Na2CO3')]) == 35  # 5 x 7
    mix = agg[agg.solute == b1.MAHBOUB_MIX]
    assert len(mix) == 16                    # 4 per-component molalities x 4 temps
    assert (mix.n_readings == 3).all()
    assert (mix.dataset == 'Mahboub2026').all()
    # Cortes KCl: one reading per condition, 4 molalities x 3 temps
    kcl = agg[(agg.dataset == 'Cortes2025') & (agg.solute == 'KCl')]
    assert len(kcl) == 12
    assert (kcl.n_readings == 1).all()
    # Cortes NaCl:MgSO4 ratio mixtures: 1:1 has 4 molalities, 1:2/2:1 one each,
    # all at 5/10/20 C, one reading per condition
    cmix = agg[agg.solute.str.startswith('NaCl:MgSO4_') & (agg.dataset == 'Cortes2025')]
    assert len(cmix) == 18                   # (4 + 1 + 1) x 3 temps
    assert len(cmix[cmix.solute == 'NaCl:MgSO4_1:1']) == 12
    # Garrity 1.5 NaCl + x MgSO4: all three notebook pages, 10 x-values
    # (x = 0.0..1.0) x 3 readings each, aggregated per (page, x):
    #   p.3 RT (pre-fix, probe-compensated)  -> 10 rows at T_C = 25.0
    #   p.5 (post-fix, in situ)              -> 10 rows at thermometer ~10 C
    #   p.6 (post-fix, in situ)              -> 10 rows at thermometer ~5 C
    gmix = agg[agg.solute == b1.GARRITY_MIX]
    assert len(gmix) == 30
    assert (gmix.n_readings == 3).all()
    rt = gmix[gmix.T_C == 25.0]
    t10 = gmix[(gmix.T_C > 8) & (gmix.T_C < 12)]
    t5 = gmix[gmix.T_C < 8]
    assert len(rt) == len(t10) == len(t5) == 10
    assert ((t10.T_C - 10.0).abs() < 0.3).all()   # per-reading thermometer means
    assert ((t5.T_C - 5.0).abs() < 0.4).all()
    for series in (rt, t10, t5):
        assert series.molality_total.min() == pytest.approx(1.5)   # x = 0
        assert series.molality_total.max() == pytest.approx(2.5)   # x = 1.0
    # The '1:2' and '2:1' probe rows on pp.3/5/6 are ratio mixtures, not part
    # of the 1.5 + x series, and stay excluded.
    # 261 rows before the Garrity Gamry merge + 5 Gamry triplet aggregates;
    # the frozen (below-eutectic) 0.0249 m MgSO4 / -10 C point and the
    # unidentified Gamry 'Default' triplet stay excluded.
    assert len(agg) == 266


def test_garrity_cold_mixture_hand_checked(agg):
    gmix = agg[agg.solute == b1.GARRITY_MIX]
    # p.5 (10 C), 1.5:0.2: readings 91.95/91.29/91.28 mS/cm, thermometer
    # 10.2/9.7/9.9 C -> mean 9.150667 S/m at 9.933 C, total 1.7 mol/kg
    g = gmix[(gmix.T_C > 8) & (gmix.T_C < 12)
             & (gmix.molality_total.round(6) == 1.7)]
    assert len(g) == 1
    assert g.sigma_Sm.iloc[0] == pytest.approx((9.195 + 9.129 + 9.128) / 3)
    assert g.T_C.iloc[0] == pytest.approx((10.2 + 9.7 + 9.9) / 3)
    # p.6 (5 C), 1.5:1.0: readings 77.21/77.98/77.79 mS/cm, thermometer
    # 5.0/5.2/5.1 C -> mean 7.766 S/m at 5.1 C, total 2.5 mol/kg
    g = gmix[(gmix.T_C < 8) & (gmix.molality_total.round(6) == 2.5)]
    assert len(g) == 1
    assert g.sigma_Sm.iloc[0] == pytest.approx(7.766)
    assert g.T_C.iloc[0] == pytest.approx(5.1)
    # Cold series sit well below the compensated RT page, in order
    rt = gmix[gmix.T_C == 25.0]
    t10 = gmix[(gmix.T_C > 8) & (gmix.T_C < 12)]
    t5 = gmix[gmix.T_C < 8]
    assert t10.sigma_Sm.max() < rt.sigma_Sm.min()
    assert t5.sigma_Sm.max() < t10.sigma_Sm.min()


def test_mixture_total_molality_hand_checked(agg):
    # Single salts: molality_total is just the molality
    singles = agg[agg.solute.isin(['NaCl', 'KCl', 'MgSO4', 'NH4Cl', 'Na2CO3'])]
    assert (singles.molality_total == singles.molality).all()
    # Cortes 2:1 at NaCl molality 1.5 -> MgSO4 0.75, total 2.25 mol/kg
    assert b1.mix_total_factor('2:1') == pytest.approx(1.5)
    r = agg[(agg.solute == 'NaCl:MgSO4_2:1') & (agg.T_C == 20)]
    assert len(r) == 1
    assert r.molality.iloc[0] == pytest.approx(1.5)
    assert r.molality_total.iloc[0] == pytest.approx(2.25)
    # Garrity 1.5 NaCl + 0.2 MgSO4 (RT page): total 1.7 mol/kg; LABNOTES p.3
    # readings 128.6, 126.7, 125.9 mS/cm -> mean 12.7067 S/m, range
    # [12.59, 12.86]
    g = agg[(agg.solute == b1.GARRITY_MIX) & (agg.T_C == 25.0)
            & (agg.molality_total.round(6) == 1.7)]
    assert len(g) == 1
    assert g.sigma_Sm.iloc[0] == pytest.approx((12.86 + 12.67 + 12.59) / 3)
    assert g.sigma_min.iloc[0] == pytest.approx(12.59)
    assert g.sigma_max.iloc[0] == pytest.approx(12.86)
    # Mahboub 1:1:1 mixture: per-component 0.4 -> total 1.2 mol/kg
    m = agg[(agg.solute == b1.MAHBOUB_MIX) & (agg.molality == 0.4)]
    assert len(m) == 4   # one row per temperature
    assert m.molality_total.tolist() == pytest.approx([1.2] * 4)


def test_consolidation_counts(agg):
    mah_nacl = agg[(agg.dataset == 'Mahboub2026') & (agg.solute == 'NaCl')]
    mah_mg = agg[(agg.dataset == 'Mahboub2026') & (agg.solute == 'MgSO4')]
    assert len(mah_nacl) == 42          # 6 molalities x 7 temperatures
    assert len(mah_mg) == 41        # 6 x 7 minus the frozen 0.0249 m / -10 C point
    assert (mah_nacl.n_readings == 3).all() and (mah_mg.n_readings == 3).all()
    cor = agg[(agg.dataset == 'Cortes2025') & (agg.solute == 'NaCl')]
    assert len(cor) == 24               # 4 molalities x 6 replicates, raw
    gar = agg[(agg.dataset == 'Garrity2026') & (agg.solute == 'NaCl')]
    assert len(gar) == 15               # 5 molalities x 3 readings, raw
    # 2026-02-05 page predates the probe temperature-compensation fix
    # (~2026-03-08), so these readings are ~25 C equivalents.
    assert (gar.T_C == 25.0).all()
    assert ((cor.n_readings == 1).all() and (gar.n_readings == 1).all())
    # replicate range brackets the mean on the aggregates
    m = agg[agg.dataset == 'Mahboub2026']
    assert ((m.sigma_min <= m.sigma_Sm) & (m.sigma_Sm <= m.sigma_max)).all()


def test_garrity_gamry_hand_checked(agg):
    # K = 101.4 m^-1 from the 15 mS/cm standard, per
    # cortes2026/garrity/K_resolution.md (approved 2026-12-01).
    fits = pd.read_csv(os.path.join(REPO, 'cortes2026', 'garrity',
                                    'rosedata_20260219_fits.csv'))
    std = fits[(fits.type == 'standard') & (fits.label == '15mS')]
    assert len(std) == 3
    K = std.K_cell.mean()
    assert K == pytest.approx(101.42, abs=0.01)
    # 0.75 mol/kg triplet: the CSV's sigma_Sm_K15mS must equal K / Z_Ohm
    # row by row, to the printed digits (sigma = K_cell / Z).
    tri = fits[(fits.comp == 'NaCl') & (fits.w_molal_nominal == 0.75)]
    assert len(tri) == 3
    assert sorted(tri.Z_Ohm) == pytest.approx([16.198, 16.21, 16.2489])
    for _, r in tri.iterrows():
        assert r.sigma_Sm_K15mS == pytest.approx(K / r.Z_Ohm, rel=2e-5)
    # Hand value: 101.419 / 16.2489 = 6.2416 S/m (first sweep of the triplet)
    assert tri.sigma_Sm_K15mS.max() == pytest.approx(6.26124)
    assert tri.sigma_Sm_K15mS.min() == pytest.approx(6.2416)
    # Consolidated aggregates: 5 molalities, mean of 3, replicate range,
    # in-situ Gamry T ~22.7 C; the unidentified 'Default' triplet excluded.
    gg = agg[agg.dataset == 'garrity_gamry'].sort_values('molality')
    assert gg.molality.tolist() == [0.5, 0.75, 1.0, 1.5, 2.0]
    assert (gg.n_readings == 3).all()
    assert (gg.solute == 'NaCl').all()
    assert ((gg.T_C - 22.7).abs() < 0.1).all()
    r = gg[gg.molality == 0.75].iloc[0]
    assert r.sigma_Sm == pytest.approx((6.2416 + 6.2566 + 6.26124) / 3)
    assert r.sigma_min == pytest.approx(6.2416)
    assert r.sigma_max == pytest.approx(6.26124)
    # Flag: exactly the 2.0 mol/kg aggregate (solution-prep suspect,
    # -3.6% off her own trend; K_resolution.md 'The 2 mol/kg oddity').
    assert gg.flagged.tolist() == [False, False, False, False, True]
    assert agg.flagged.sum() == 1


@pytest.fixture(scope='module')
def dev_csv():
    return pd.read_csv(os.path.join(POSTER, 'benchtop_1bar_mc12dev.csv'))


def test_mc12dev_nacl_hand_checked(dev_csv):
    # sigma_MC12 for NaCl 0.5133 mol/kg at 25 C, computed HERE from the
    # McCleskey et al. (2012) Table 1 coefficients (lambda0/A quadratics in
    # T, Eq. 8 with the shared I = m for a fully dissociated 1:1 salt):
    T, m = 25.0, 0.5133
    sqI = math.sqrt(m)
    lam_Na = (0.003763 * T**2 + 0.877 * T + 26.23
              - (0.00027 * T**2 + 1.141 * T + 32.07) * sqI / (1 + 1.7 * sqI))
    lam_Cl = (0.003817 * T**2 + 1.337 * T + 40.99
              - (0.00613 * T**2 + 0.9469 * T + 22.01) * sqI / (1 + 1.5 * sqI))
    sigma_mc12 = (lam_Na + lam_Cl) * m / 10.0   # mS/cm -> S/m
    assert sigma_mc12 == pytest.approx(4.6495, abs=2e-4)   # hand value

    r = dev_csv[(dev_csv.dataset == 'Mahboub2026') & (dev_csv.solute == 'NaCl')
                & (dev_csv.molality == m) & (dev_csv.T_C == T)]
    assert len(r) == 1
    r = r.iloc[0]
    assert r.mc12_source == 'direct'
    assert r.sigma_mc12_Sm == pytest.approx(sigma_mc12, rel=1e-6)
    # Measured: mean of the three Mahboub replicates 4.861/4.875/4.885 S/m
    assert r.sigma_meas_Sm == pytest.approx((4.861 + 4.875 + 4.885) / 3)
    assert r.dev_pct == pytest.approx(
        100 * (r.sigma_meas_Sm / sigma_mc12 - 1), rel=1e-6)
    assert r.dev_pct == pytest.approx(4.82, abs=0.01)   # hand value


def test_mc12dev_speciated_rows_match_mahboub_csv(dev_csv):
    # The associating salts cannot use the direct (fully dissociated) MC12;
    # their rows must carry the speciation-based model of
    # mahboub2026/mahboub_mc12_deviations.csv (model_corrected_Sm), and
    # dev_pct must equal the replicate-mean deviation from that file.
    src = pd.read_csv(os.path.join(REPO, 'mahboub2026',
                                   'mahboub_mc12_deviations.csv'))
    sp = dev_csv[dev_csv.mc12_source == 'mahboub_csv']
    assert sorted(sp.solute.unique()) == ['MgSO4', 'NH4Cl', 'Na2CO3']
    assert sorted(sp.T_C.unique()) == [-10.0, 25.0]
    for _, r in sp.iterrows():
        g = src[(src.compound == r.solute) & (src.molal == r.molality)
                & (src.T_C == r.T_C) & (src.meas_Sm > 0)]
        assert len(g) == 3                                  # 3 replicates
        assert r.sigma_mc12_Sm == pytest.approx(g.model_corrected_Sm.iloc[0])
        assert r.sigma_meas_Sm == pytest.approx(g.meas_Sm.mean())
        assert r.dev_pct == pytest.approx(
            100 * (g.meas_Sm.mean() / g.model_corrected_Sm.iloc[0] - 1))
    # The frozen (below-eutectic, sigma = 0) 0.0249 m MgSO4 / -10 C sample
    # is in the source CSV as a -100% row but must NOT be plotted.
    assert len(sp[(sp.solute == 'MgSO4') & (sp.T_C == -10.0)
                  & (sp.molality == 0.0249)]) == 0
    assert (dev_csv.dev_pct > -50).all()


def test_mc12dev_table_counts(agg, dev_csv):
    dev = b1.mc12dev_table(agg)
    # The CSV is the table minus the dev_lo/dev_hi error-bar helpers.
    assert list(dev_csv.columns) == b1.MC12DEV_COLS
    assert len(dev) == len(dev_csv) == 123
    n = dev.groupby(['dataset', 'solute']).size()
    assert n[('Mahboub2026', 'NaCl')] == 42     # 6 molalities x 7 T, direct
    assert n[('Cortes2025', 'NaCl')] == 24      # raw readings, 20 C
    assert n[('Garrity2026', 'NaCl')] == 15     # raw readings, vs MC12 25 C
    assert n[('garrity_gamry', 'NaCl')] == 5    # triplet means, vs MC12 22.7 C
    assert n[('Cortes2025', 'KCl')] == 8        # 4 molalities x (20, 5) C
    assert n[('Mahboub2026', 'MgSO4')] == 11    # 6 + 6 minus the frozen pt
    assert n[('Mahboub2026', 'NH4Cl')] == 8
    assert n[('Mahboub2026', 'Na2CO3')] == 10
    assert (dev[dev.solute.isin(['NaCl', 'KCl'])].mc12_source == 'direct').all()
    gar = dev[dev.dataset == 'Garrity2026']
    assert (gar.T_C == 25.0).all()              # probe-compensated readings
    gg = dev[dev.dataset == 'garrity_gamry']
    assert ((gg.T_C - 22.7).abs() < 0.1).all()  # in-situ Gamry temperatures
    # flagged: exactly the Garrity Gamry 2.0 mol/kg (prep-suspect) row, in
    # the table and in the written CSV
    for d in (dev, dev_csv):
        fl = d[d.flagged]
        assert len(fl) == 1
        assert fl.iloc[0].dataset == 'garrity_gamry'
        assert fl.iloc[0].molality == 2.0
    assert sorted(dev[dev.solute == 'KCl'].T_C.unique()) == [5.0, 20.0]
    # replicate-range helpers bracket the mean deviation
    assert ((dev.dev_lo <= dev.dev_pct + 1e-12)
            & (dev.dev_pct <= dev.dev_hi + 1e-12)).all()


def test_mc12dev_svgs_carry_key_labels():
    for stem in ('fig_1bar_mc12dev', 'fig_1bar_mc12dev_credited'):
        svg = os.path.join(POSTER, stem + '.svg')
        assert os.path.exists(svg), svg
        with open(svg, encoding='utf-8') as f:
            content = f.read()
        assert '<text' in content
        # Both panels carry the SAME validity note (one copy each), and the
        # y-label states the computed formula, 100 (meas - MC12) / MC12
        # (matplotlib keeps the mathtext source as an SVG comment).
        for snippet in ('KCl', 'Deviation from MC12',
                        r'\sigma_\mathrm{meas}-\sigma_\mathrm{MC12})'
                        r'\,/\,\sigma_\mathrm{MC12}'):
            assert snippet in content, f'{svg} missing {snippet!r}'
        for snippet in ('beyond MC12 validity', 'dashed lines, open symbols'):
            assert content.count(snippet) == 2, f'{svg}: {snippet!r} not x2'
    with open(os.path.join(POSTER, 'fig_1bar_mc12dev_credited.svg'),
              encoding='utf-8') as f:
        content = f.read()
    assert 'mahboub_mc12_deviations.csv' in content
    assert 'McCleskey et al. (2012)' in content


def test_figures_exist_and_match_slot_aspect():
    from PIL import Image
    sizes = b1.slot_sizes_in()
    slot_of = {'fig_1bar_nacl': 'NaCl', 'fig_1bar_mgso4': 'MgSO4',
               'fig_1bar_others': 'Others', 'fig_1bar_mc12dev': 'Others'}
    for stem in ALL_STEMS:
        png = os.path.join(POSTER, stem + '.png')
        pdf = os.path.join(POSTER, stem + '.pdf')
        assert os.path.exists(png), png
        assert os.path.exists(pdf), pdf
        w_in, h_in = sizes[slot_of[stem.replace('_credited', '')]]
        with Image.open(png) as im:
            px_aspect = im.size[0] / im.size[1]
        assert px_aspect == pytest.approx(w_in / h_in, rel=0.01)


def test_svgs_exist_with_editable_text():
    # Illustrator-editable text: svg.fonttype='none' keeps <text> elements
    # instead of converting glyphs to paths.
    for stem in ALL_STEMS:
        svg = os.path.join(POSTER, stem + '.svg')
        assert os.path.exists(svg), svg
        with open(svg, encoding='utf-8') as f:
            content = f.read()
        assert '<text' in content, f'{svg} has no <text> elements (paths only?)'

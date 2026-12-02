"""sigma_P_sources: absolute literature, 1-bar reference hierarchy, anchoring."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'cortes2026'))
sys.path.insert(0, REPO)
import sigma_P_sources as S  # noqa: E402


def test_kcl_molality_conversion():
    """kcl_molality: the 25 C mol/L -> mol/kg conversion used for the Horne &
    Young figure labels (apparent molar volume Vphi = 26.85 + 1.84 sqrt(c))."""
    assert round(S.kcl_molality(0.30), 3) == 0.303
    assert round(S.kcl_molality(1.00), 3) == 1.033
    assert round(S.kcl_molality(2.00), 3) == 2.131
    # implied solution density at 1.00 M (1 L = 1000/m g water + c M_KCl g
    # salt) vs handbook 1.0426 g/cm^3: agreement to ~0.04%
    m = S.kcl_molality(1.00)
    rho = (1000.0 / m + 1.00 * S.M_KCL * 1000) / 1000
    assert abs(rho - 1.0426) < 0.0008


def test_dilute_molality_matches_molarity():
    """For the dilute literature series (<= 0.1 mol/L) m = c/rho_w and differs
    from c by < 0.31% (the rho_w factor); the full KCl conversion agrees with
    the dilute one to < 0.1% at the figure concentrations (<= 0.022 mol/L),
    so the labels keep the published digits."""
    for c in (0.0005, 0.002, 0.01, 0.02, 0.02007, 0.02206, 0.1):
        m = S.dilute_molality(c)
        assert abs(m / c - 1) < 0.0031
        if c <= 0.03:
            assert abs(S.kcl_molality(c) / m - 1) < 0.001


def test_fisher_fox_002M_absolute():
    d = S.fisher_fox_kcl(0.02)
    assert d.sigma_Sm.iloc[0] == pytest.approx(0.2767, abs=0.0005)
    s2000 = np.interp(2000 * S.ATM_MPA, d.P_MPa, d.sigma_Sm)
    assert s2000 == pytest.approx(0.2767 * 1.0787, rel=0.005)


def test_fisher_1962_002M_consistent_with_fisher_fox():
    f62, ff = S.fisher_1962_kcl(0.02), S.fisher_fox_kcl(0.02)
    P = 2000 * S.ATM_MPA
    assert np.interp(P, f62.P_MPa, f62.sigma_Sm) == pytest.approx(
        np.interp(P, ff.P_MPa, ff.sigma_Sm), rel=0.005)


def test_sigma_ref_1bar_hierarchy():
    v, src = S.sigma_ref_1bar('NaCl', 0.902, 29.3)
    assert v == pytest.approx(8.426, abs=0.01) and src == 'McCleskey (2011)'
    assert S.sigma_ref_1bar('KCl', 0.70, 3.0)[1] == 'McCleskey et al. (2012)'
    assert S.sigma_ref_1bar('KCl', 0.5, 25.0)[0] == pytest.approx(5.920, rel=1e-6)


def test_anchor_factor_nov16_is_unity():
    g = S.our_steps_2026(False)
    g = g[g.run == 'NaCl 0.9 m, Nov 16']
    f, scaled = S.anchor_to_1bar(g)
    assert f == pytest.approx(1.0, abs=0.002)
    r = S.with_ratio(g).ratio.to_numpy()
    assert (S.with_ratio(scaled).ratio.to_numpy() == pytest.approx(r))  # shape kept


def test_nov19_out_of_vessel_sweeps_excluded():
    """Nov 19 >= 16:44 is the sample holder in an external chiller (Diaz
    notebook p. 35): every sweep is excluded, and each group carries the
    notebook's identification (5 wt% NaCl, KCl true standard at 17:21,
    10 wt% NaCl at 17:50). None reaches the kept steps."""
    sw = pd.read_csv(S.SWEEPS_2026_CSV, parse_dates=['time'], keep_default_na=False)
    late = sw[(sw.time >= '2026-11-19 16:44') & (sw.time < '2026-11-20')]  # Nov 20-24 runs follow
    assert len(late) == 12 and late.excluded.str.startswith('out-of-vessel check').all()
    hh = late.filename.str.slice(17, 23)
    assert late[hh.str.startswith('1644') | hh.str.startswith('1645') | hh.str.startswith('1646')].excluded.str.contains('5 wt% NaCl').all()
    assert late[hh.str.startswith('172')].excluded.str.contains('True Standard at 5:21 pm').all()
    assert (late[hh.str.startswith('175')].excluded.str.contains('10 wt% NaCl').sum() == 3)
    steps = pd.read_csv(S.STEPS_2026_CSV, parse_dates=['time'])
    assert not ((steps.time >= '2026-11-19 16:44') & (steps.time < '2026-11-20')).any()

# ---------------- Adams and Hall (1931) complete NaCl Table I (../ThermoLit)
# Hand pins: m = (w/100)/(1-(w/100))/M_NACL with M_NACL = 0.05844 kg/mol.
AH_MOLALITY_PINS = {  # wt% as published -> mol/kg
    0.1168: 0.02001, 0.2921: 0.05013, 0.5836: 0.10045, 1.1387: 0.19709,
    1.1495: 0.19898, 2.8650: 0.50471, 20.26: 4.34763, 23.79: 5.34161,
    23.92: 5.37998, 23.98: 5.39773, 24.76: 5.63108, 26.09: 6.04033,
    26.48: 6.16314}


def test_adams_hall_nacl_molality_pins():
    for w, m in AH_MOLALITY_PINS.items():
        assert S.nacl_wt_to_molal(w) == pytest.approx(m, abs=5e-6), w
    assert S.nacl_wt_to_molal(2.8650) == pytest.approx(S.ADAMS_NACL_MOLAL, rel=1e-12)


def test_adams_hall_registry_molalities_and_anchors():
    """MC12 absolute anchor ONLY for the 25.00 C series (all <= 0.505 mol/kg
    <= 0.7); the 4.35-6.16 mol/kg brines (24.93/29.93/0 C) are ratio-only."""
    for (w, T), _ in S.ADAMS_NACL_SERIES.items():
        d = S.adams_hall_nacl_series(w, T)
        assert d.molality.iloc[0] == pytest.approx(S.nacl_wt_to_molal(w), rel=1e-12)
        assert (d.T_C == T).all() and (d.solute == 'NaCl').all()
        if T == 25.0:
            assert d.molality.iloc[0] <= S.ADAMS_MC12_MAX_MOLAL
            assert d.sigma_Sm.notna().all()
            assert 'McCleskey et al. (2012)' in d.K_source.iloc[0]
        else:
            assert d.sigma_Sm.isna().all() and d.sigma_lo.isna().all()
            assert 'no absolute anchor' in d.K_source.iloc[0]
            assert d.ratio.iloc[0] == 1.0 and d.P_MPa.iloc[0] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        S.adams_hall_nacl_series(26.09, 25.0)  # brine exists only at 0 C


def test_adams_hall_dilute_ratio_rises_brine_ratio_falls():
    """Opposite pressure trends: dilute sigma ratio = R0/R RISES above 1
    (0.1168 wt% peaks at 1/0.93200 = 1.07296 near 215 MPa), while the brines'
    FALLS below 1 (26.09 wt% at 0 C bottoms at 1/1.1701 = 0.85463 at 329
    MPa)."""
    d = S.with_ratio(S.adams_hall_nacl_series(0.1168, 25.0))
    assert d.ratio.max() == pytest.approx(1 / 0.93200, abs=1e-4)
    assert d.ratio.max() > 1
    assert d.P_MPa[d.ratio.idxmax()] == pytest.approx(215.5)
    b = S.with_ratio(S.adams_hall_nacl_series(26.09, 0.0))
    assert b.ratio.min() == pytest.approx(1 / 1.1701, abs=1e-4)
    asc = b[(~b.descent) & (b.P_MPa > 1)]
    assert (asc.ratio < 1).all()                      # falls, monotonically
    assert (asc.ratio.diff().dropna() < 0).all()
    assert b.P_MPa[b.ratio.idxmin()] == pytest.approx(328.9)


def test_adams_hall_dilute_absolute_sigma0_is_mc12():
    import vessel_1bar_check as vbc
    d = S.adams_hall_nacl_series(0.1168, 25.0)
    sigma0 = vbc._mc12(25.0, {'Na_p1': d.molality.iloc[0], 'Cl_m1': d.molality.iloc[0]})
    assert d.sigma_Sm.iloc[0] == pytest.approx(sigma0, rel=1e-9)  # R/R0 = 1 row
    assert d.sigma_Sm.iloc[5] == pytest.approx(sigma0 / 0.93200, rel=1e-9)  # 2155 bar


def test_adams_hall_r0_groups_and_descent():
    """1.1387 wt% is the only file with two r0_groups (a short 3-row run, then
    the full cycle): both start at R/R0 = 1, descent is flagged per group
    after its own pressure maximum, and the published per-group R/R0 makes
    1/(R/R0) the correct ratio for every row."""
    d = S.with_ratio(S.adams_hall_nacl_series(1.1387, 25.0))
    assert len(d) == 21
    assert d.ratio.iloc[0] == pytest.approx(1.0) and d.ratio.iloc[3] == pytest.approx(1.0)
    assert list(np.where(d.descent)[0]) == [17, 18, 19, 20]
    assert not d.descent[:3].any()  # group 1 is ascending only
    # 20.26 wt%: two compression cycles in one group; only the final
    # decompression leg (after the 3901-bar maximum) is flagged
    t = S.adams_hall_nacl_series(20.26, 29.93)
    assert list(np.where(t.descent)[0]) == [20, 21, 22, 23]


def test_supplement_svg_carries_adams_hall_family_labels(tmp_path):
    """The new Adams and Hall labels reach the drawn figure: one family label
    per NaCl panel for the dilute 25 C series and per-brine mol/kg labels
    (wt% parenthetical, repo convention is mol/kg). Rendered with usetex off
    as in test_horne_fisher_pressure_ratios."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import plot_nacl_sigma_P as mp
    with matplotlib.rc_context({'text.usetex': False, 'font.family': 'serif',
                                'svg.fonttype': 'none'}):
        fig = mp.build_figure(mp.tidy_ours(), mp.load_literature())
        fig.savefig(tmp_path / 'supplement.svg')
        plt.close(fig)
    svg = (tmp_path / 'supplement.svg').read_text()
    # one family label per panel ('--' is escaped '- -' inside SVG comments,
    # where matplotlib records label text that mathtext splits into glyph runs)
    assert svg.count('0.020--0.20 mol/kg') + svg.count('0.020- -0.20 mol/kg') == 1
    assert svg.count('0.020--0.50 mol/kg') + svg.count('0.020- -0.50 mol/kg') == 1
    for frag in ('6.04 mol/kg (26.09 wt', '4.35 mol/kg (20.26 wt',
                 '5.34 mol/kg (23.79 wt', '5.38 mol/kg (23.92 wt',
                 '5.40 mol/kg (23.98 wt', '5.63 mol/kg (24.76 wt',
                 '6.16 mol/kg (26.48 wt'):
        assert svg.count(frag) == 1, frag
    # near-duplicate 0.197/0.199 mol/kg runs are plotted but never labelled
    assert '0.197 mol/kg' not in svg and '0.199 mol/kg' not in svg


def test_nov17_first_1bar_anchor_is_unity_in_supplement_K():
    g = S.our_steps_2026(False)
    g = g[g.run == 'NaCl 0.9 m, Nov 17, 24.8 C']
    f, _ = S.anchor_to_1bar(g)
    assert f == pytest.approx(1.000, abs=0.002)
    # one K for all six isotherms
    k = pd.read_csv(S.STEPS_2026_CSV)
    assert k[k.run.str.contains('Nov 1[789]')].K_cell.nunique() == 1

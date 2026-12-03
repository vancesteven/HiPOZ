"""Ratio-only literature loaders (Horne and Young 1967 KCl; Fisher 1962
MgSO4/K2SO4/MgCl2) and the figures that draw them.

Hand-checked values below are computed from the committed literature CSVs by
hand (the conversions, not the transcriptions, are what these tests pin down):
  * kg/cm^2 -> MPa: 2475 kg/cm^2 x 0.0980665 = 242.7146 MPa.
  * kappa_p/kappa_1 = (Lambda_p/Lambda_1) x rho_r: MgSO4 0.02 M at 2000 atm is
    1.126 (Table III) x 1.0758 (Table I Dorsey rho_r) = 1.211351.
  * MgCl2 0.02007 M at 1000 atm must give 1.0718: the value the CSV header's
    misprint analysis derives independently from Appendix B.

The SVG checks render the supplement figure with usetex off (usetex text
becomes paths in SVG; the shipped supplement png/pdf stay usetex) and the
sulfate figure as shipped (svg.fonttype='none'), then look for the new label
text."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'cortes2026'))
sys.path.insert(0, REPO)
import sigma_P_sources as S  # noqa: E402

KGCM2 = 0.0980665


def test_horne_young_0p30M_24p75C_hand_values():
    d = S.horne_young_kcl_ratio(0.30, '24.75')
    # synthetic 1-atm anchor row first (the figure has no station below ~465)
    assert d.P_MPa.iloc[0] == pytest.approx(0.101325)
    assert d.ratio.iloc[0] == 1.0 and d.evidence.iloc[0] == ''
    assert len(d) == 10  # 9 digitized stations + the anchor
    # hand conversion: 2475 kg/cm^2 x 0.0980665 = 242.7146 MPa, ratio 1.0821
    row = d[np.isclose(d.P_MPa, 242.7146, atol=0.001)]
    assert len(row) == 1 and row.ratio.iloc[0] == pytest.approx(1.0821)
    # ratio-only: no absolute conductivity is invented
    assert d.sigma_Sm.isna().all() and d.sigma_lo.isna().all()
    assert (d.solute == 'KCl').all() and (d.T_C == 24.75).all()
    assert (d.excluded == '').all() and not d.descent.any()


def test_horne_young_1p00M_0p22C_and_fig11():
    d = S.horne_young_kcl_ratio(1.00, '0.22')
    assert len(d) == 9  # 8 stations + anchor
    row = d[np.isclose(d.P_MPa, 2490 * KGCM2, atol=0.001)]
    assert row.ratio.iloc[0] == pytest.approx(1.1271)  # the series maximum
    # 2.00 M exists only in Fig 11
    f11 = S.horne_young_kcl_ratio(2.00, '19.92')
    row = f11[np.isclose(f11.P_MPa, 1985 * KGCM2, atol=0.001)]
    assert row.ratio.iloc[0] == pytest.approx(1.0559)


def test_horne_young_merged_pair_serves_both_isotherms():
    # Fig 5's 2.57/3.86 merged circle at 3010 kg/cm^2 returns for either label
    for lab in ('2.57', '3.86'):
        d = S.horne_young_kcl_ratio(1.00, lab)
        m = d[d.evidence == 'marker_merged']
        assert np.isclose(m.P_MPa, 3010 * KGCM2, atol=0.001).any()


def test_horne_young_unassigned_rows_never_returned():
    for c, lab in ((0.30, '24.75'), (0.30, '5.50'), (1.00, '0.22'),
                   (1.00, '18.11'), (2.00, '19.92')):
        d = S.horne_young_kcl_ratio(c, lab)
        assert d.ratio.notna().all()
        assert not d.evidence.str.contains('unassigned').any()
        assert (d.ratio.iloc[1:] > 1).all()  # every station is above 1 atm
    with pytest.raises(ValueError):
        S.horne_young_kcl_ratio(0.30, 'unassigned')
    with pytest.raises(ValueError):
        S.horne_young_kcl_ratio(0.30, '99')


def test_with_ratio_keeps_ratio_only_sources():
    d = S.with_ratio(S.horne_young_kcl_ratio(0.30, '5.50'))
    assert d.ratio.notna().all() and d.ratio.max() == pytest.approx(1.1390)


def test_fisher_mgso4_ratio_hand_value():
    d = S.fisher_1962_mgso4_ratio(0.02)
    assert d.ratio.iloc[0] == 1.0 and d.sigma_Sm.isna().all()
    # hand: Lambda_p/Lambda_1 = 1.126 (Table III, 2000 atm) x rho_r = 1.0758
    r2000 = np.interp(2000 * S.ATM_MPA, d.P_MPa, d.ratio)
    assert r2000 == pytest.approx(1.126 * 1.0758, abs=1e-9)
    assert r2000 == pytest.approx(1.211351, abs=1e-4)
    assert (d.solute == 'MgSO4').all() and (d.T_C == 25.0).all()


def test_fisher_k2so4_mgcl2_ratios():
    k2 = S.fisher_1962_salt_ratio('K2SO4', 0.02206)
    assert np.interp(2000 * S.ATM_MPA, k2.P_MPa, k2.ratio) == pytest.approx(
        1.018 * 1.0758, abs=1e-9)
    mg = S.fisher_1962_salt_ratio('MgCl2', 0.02007)
    # cross-check the value the MgCl2 CSV header derives from Appendix B
    assert np.interp(1000 * S.ATM_MPA, mg.P_MPa, mg.ratio) == pytest.approx(
        1.0718, abs=2e-4)
    with pytest.raises(ValueError):
        S.fisher_1962_salt_ratio('K2SO4', 0.5)


def test_kcl_literature_table_carries_horne_series():
    import plot_nacl_sigma_P as mp
    t = mp.kcl_literature_table(mp.load_literature())
    hy = t[t.source == 'Horne and Young 1967']
    assert sorted(hy.c.unique()) == [0.3, 1.0, 2.0]
    assert set(np.round(hy.T_C.unique(), 2)) == {0.22, 5.5, 18.11, 19.92, 24.75}
    assert hy.sigma_Sm.isna().all() and hy.ratio.notna().all()
    # the committed CSV is the same table
    disk = os.path.join(mp.OUT, 'kcl_literature_ratio.csv')
    if os.path.exists(disk):
        import pandas as pd
        on_disk = pd.read_csv(disk)
        assert (on_disk.source == 'Horne and Young 1967').sum() == len(hy)


def test_supplement_svg_carries_horne_labels(tmp_path):
    """Horne and Young end labels reach the drawn figure. Rendered with usetex
    off so the SVG keeps <text> (the shipped png/pdf are usetex; label text is
    rc-independent)."""
    import plot_nacl_sigma_P as mp
    with matplotlib.rc_context({'text.usetex': False, 'font.family': 'serif',
                                'svg.fonttype': 'none'}):
        fig = mp.build_figure(mp.tidy_ours(), mp.load_literature())
        fig.savefig(tmp_path / 'supplement.svg')
        plt.close(fig)
    svg = (tmp_path / 'supplement.svg').read_text()
    assert '<text' in svg
    assert svg.count('Horne') == 5  # the five chosen isotherms, labelled
    # labels in mol/kg (published mol/L -> sigma_P_sources.kcl_molality)
    for frag in ('0.30 mol/kg, Horne', '1.03 mol/kg, Horne', '2.13 mol/kg, Horne',
                 '(digitized)'):
        assert frag in svg, frag


def test_sulfate_figure_svg_and_outputs(tmp_path):
    import plot_sulfate_sigma_P_lit as sp
    sp.save_figures(str(tmp_path))
    svg = (tmp_path / (sp.STEM + '.svg')).read_text()
    assert '<text' in svg  # svg.fonttype='none' kept editable text
    for frag in ('MgSO', '0.0005 mol/kg', '0.02 mol/kg', 'KCl 0.02 mol/kg',
                 'Fisher', 'free ions', 'Pressure (MPa)'):
        assert frag in svg, frag
    # the shipped copies exist beside the supplement
    for ext in ('.png', '.pdf', '.svg'):
        assert os.path.exists(os.path.join(sp.OUT, sp.STEM + ext)), ext

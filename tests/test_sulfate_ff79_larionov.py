"""Fisher & Fox (1979) / Larionov & Kryukov (1984) sulfate sigma(P) figure
(cortes2026/plot_sulfate_ff79_larionov.py).

Hand-checked values below pin the UNIT CONVERSIONS from the committed
as-published CSVs (the transcriptions themselves are pinned by the CSV
headers/NOTES), in the style of test_horne_fisher_pressure_ratios.py:

  * Larionov & Kryukov molar conductivity -> sigma:
    sigma = Lambda*m*rho/10 with rho the pure-water density in g/cm3.
    0.01 m, 298 K, 0.1 MPa: 154.6 * 0.01 * 0.99705 / 10 = 0.15414 S/m.
  * Fisher & Fox equivalent conductance -> sigma (2-2 salts, 2 equiv/mol,
    compressed concentration c0*rho_r per their p. 314):
    sigma = 0.2*Lambda*c0*rho_r.  At 1 atm rho_r = 1 exactly, so MgSO4
    25 C, c0 = 5.007e-4 mol/L, Lambda = 116.95 gives
    0.2 * 116.95 * 5.007e-4 * 1 = 0.011711374 S/m.

The flagged misprint cells (F&F NOTES flags; L&K 0.01 m / 784.6 MPa / 348 K
"229.9") must be absent from the plotted arrays, and the SVG must carry the
source names and the S/m axis label (with '&' XML-escaped)."""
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
import plot_sulfate_ff79_larionov as sp  # noqa: E402


def test_larionov_conversion_pin():
    # 0.01 m, 298 K, 0.1 MPa: Lambda = 154.6 (as published), SeaFreeze
    # rho(0.1 MPa, 298.15 K) = 0.99705 g/cm3
    #   sigma = 154.6 * 0.01 * 0.99705 / 10 = 0.154144 S/m
    d = sp.larionov_sigma(0.01, 298)
    row = d[d.P_MPa == 0.1]
    assert len(row) == 1
    assert row.rho_gcm3.iloc[0] == pytest.approx(0.99705, abs=5e-5)
    assert row.sigma_Sm.iloc[0] == pytest.approx(0.15414, abs=5e-4)
    assert row.ratio.iloc[0] == 1.0


def test_excluded_misprint_cells_absent():
    # L&K 0.01 m, 348 K: the 784.6 MPa cell prints 229.9 (misprint for
    # ~299.9) and is excluded -> 8 of the 9 stations remain
    d = sp.larionov_sigma(0.01, 348)
    assert len(d) == 8
    assert not np.isclose(d.P_MPa, 784.6).any()
    assert not np.isclose(d.Lambda, 229.9).any()
    # F&F NiSO4 15 C, 2.165e-4 M: the 1500 atm cell prints the physically
    # impossible 191.26 (> Lambda0 = 108.95) and is excluded
    f = sp.ff79_sigma('NiSO4', 15, 2.165)
    assert len(f) == 8  # 9 pressure stations minus the flagged cell
    assert not np.isclose(f.P_atm, 1500).any()
    assert not np.isclose(f.Lambda, 191.26).any()
    # the whole-row-flagged NiSO4 25 C 4.082e-4 series raises (no clean rows)
    with pytest.raises(ValueError):
        sp.ff79_sigma('NiSO4', 25, 4.082)


def test_ff79_sigma_hand_value():
    # MgSO4 25 C, c0 = 5.007e-4 mol/L, 1 atm, Lambda = 116.95 as published.
    # C_eq = 2 * 5.007e-4 equiv/L; kappa = 116.95 * 2 * 5.007e-4 / 1000
    #      = 1.17114e-4 S/cm; sigma = 100 * kappa = 0.0117114 S/m
    # (rho_r = 1 exactly at the 1 atm reference).
    d = sp.ff79_sigma('MgSO4', 25, 5.007)
    row = d[d.P_atm == 1]
    assert row.rho_r.iloc[0] == pytest.approx(1.0, abs=1e-12)
    assert row.sigma_Sm.iloc[0] == pytest.approx(0.2 * 116.95 * 5.007e-4,
                                                 abs=1e-9)
    assert row.sigma_Sm.iloc[0] == pytest.approx(0.0117114, abs=1e-6)
    assert row.ratio.iloc[0] == 1.0


def test_larionov_298K_ratio_maximum():
    # The PRINTED Lambda ratio at 298 K peaks at the 196.1 MPa station
    # (174.3 vs 154.6 at 0.1 MPa), as in the paper's own ratio figure; the
    # SIGMA ratio = Lambda ratio x rho_P/rho_0.1 keeps rising with the water
    # compression and peaks two stations later, at 392.3 MPa -- exactly the
    # Lambda-vs-sigma distinction the figure footnote states.
    d = sp.larionov_sigma(0.01, 298)
    assert d.P_MPa[d.Lambda.idxmax()] == pytest.approx(196.1)
    assert d.P_MPa[d.ratio.idxmax()] == pytest.approx(392.3)
    assert d.ratio.max() == pytest.approx(1.2433, abs=2e-3)
    # and at the 196.1 MPa station the sigma ratio is 1.2106
    assert d.ratio[np.isclose(d.P_MPa, 196.1)].iloc[0] == pytest.approx(
        1.2106, abs=2e-3)


def test_overlap_cross_validation():
    # L&K 0.0005 mol/kg should land on F&F MgSO4 5.007e-4 mol/L at 1 bar
    # (their quoted agreement with Fisher 1962 was ~1%)
    lk = sp.larionov_sigma(0.0005, 298).sigma_Sm.iloc[0]
    ff = sp.ff79_sigma('MgSO4', 25, 5.007).sigma_Sm.iloc[0]
    assert lk == pytest.approx(ff, rel=0.01)


def test_figure_svg_and_outputs(tmp_path):
    sp.save_figures(str(tmp_path))
    svg = (tmp_path / (sp.STEM + '.svg')).read_text()
    assert '<text' in svg  # svg.fonttype='none' kept editable text
    assert 'Larionov' in svg
    assert 'Fisher &amp; Fox' in svg  # '&' is XML-escaped in the SVG
    assert '(S/m)' in svg  # the sigma axis label's unit
    for frag in ('mol/kg', '0.01 mol/kg', 'Fisher 1962', 'Pressure (MPa)'):
        assert frag in svg, frag
    # the shipped copies exist beside the other literature figures
    for ext in ('.png', '.pdf', '.svg'):
        assert os.path.exists(os.path.join(sp.OUT, sp.STEM + ext)), ext
    plt.close('all')

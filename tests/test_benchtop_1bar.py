"""Consolidated 1-bar benchtop figures (cortes2026/agu2026_poster/benchtop_1bar.py).

Checks the Garrity probe-reading unit conversion, the consolidation counts for
the three datasets, and that the generated PNGs exist with aspect ratios
matching the poster slots ('Picture 110'/'Picture 111') they fill.
"""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTER = os.path.join(REPO, 'cortes2026', 'agu2026_poster')
sys.path.insert(0, POSTER)
sys.path.insert(0, REPO)

import benchtop_1bar as b1  # noqa: E402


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
    # Garrity 1.5 NaCl + x MgSO4: RT page only (10 x-values x 3 readings,
    # aggregated); the 5 C and 10 C pages are excluded entirely
    gmix = agg[agg.solute == b1.GARRITY_MIX]
    assert len(gmix) == 10
    assert (gmix.n_readings == 3).all()
    assert (gmix.T_C == 25.0).all()
    assert gmix.molality_total.min() == pytest.approx(1.5)   # x = 0
    assert gmix.molality_total.max() == pytest.approx(2.5)   # x = 1.0
    assert len(agg) == 241  # one MgSO4 point frozen (below eutectic), excluded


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
    # Garrity 1.5 NaCl + 0.2 MgSO4: total 1.7 mol/kg; LABNOTES p.3 readings
    # 128.6, 126.7, 125.9 mS/cm -> mean 12.7067 S/m, range [12.59, 12.86]
    g = agg[(agg.solute == b1.GARRITY_MIX)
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
    assert ((cor.n_readings == 1).all() and (gar.n_readings == 1).all())
    # replicate range brackets the mean on the aggregates
    m = agg[agg.dataset == 'Mahboub2026']
    assert ((m.sigma_min <= m.sigma_Sm) & (m.sigma_Sm <= m.sigma_max)).all()


def test_figures_exist_and_match_slot_aspect():
    from PIL import Image
    sizes = b1.slot_sizes_in()
    for solute, stem in (('NaCl', 'fig_1bar_nacl'), ('MgSO4', 'fig_1bar_mgso4'),
                         ('Others', 'fig_1bar_others')):
        png = os.path.join(POSTER, stem + '.png')
        pdf = os.path.join(POSTER, stem + '.pdf')
        assert os.path.exists(png), png
        assert os.path.exists(pdf), pdf
        w_in, h_in = sizes[solute]
        with Image.open(png) as im:
            px_aspect = im.size[0] / im.size[1]
        assert px_aspect == pytest.approx(w_in / h_in, rel=0.01)

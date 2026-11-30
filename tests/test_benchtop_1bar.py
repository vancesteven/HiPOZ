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


def test_consolidation_counts(agg):
    mah_nacl = agg[(agg.dataset == 'Mahboub2026') & (agg.solute == 'NaCl')]
    mah_mg = agg[(agg.dataset == 'Mahboub2026') & (agg.solute == 'MgSO4')]
    assert len(mah_nacl) == 42          # 6 molalities x 7 temperatures
    assert len(mah_mg) == 42
    assert (mah_nacl.n_readings == 3).all() and (mah_mg.n_readings == 3).all()
    cor = agg[agg.dataset == 'Cortes2025']
    assert len(cor) == 24               # 4 molalities x 6 replicates, raw
    gar = agg[agg.dataset == 'Garrity2026']
    assert len(gar) == 15               # 5 molalities x 3 readings, raw
    assert ((cor.n_readings == 1).all() and (gar.n_readings == 1).all())
    # replicate range brackets the mean on the aggregates
    m = agg[agg.dataset == 'Mahboub2026']
    assert ((m.sigma_min <= m.sigma_Sm) & (m.sigma_Sm <= m.sigma_max)).all()


def test_figures_exist_and_match_slot_aspect():
    from PIL import Image
    sizes = b1.slot_sizes_in()
    for solute, stem in (('NaCl', 'fig_1bar_nacl'), ('MgSO4', 'fig_1bar_mgso4')):
        png = os.path.join(POSTER, stem + '.png')
        pdf = os.path.join(POSTER, stem + '.pdf')
        assert os.path.exists(png), png
        assert os.path.exists(pdf), pdf
        w_in, h_in = sizes[solute]
        with Image.open(png) as im:
            px_aspect = im.size[0] / im.size[1]
        assert px_aspect == pytest.approx(w_in / h_in, rel=0.01)

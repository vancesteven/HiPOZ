"""Poster figs E and F: divalent sulfates from the Fisher & Fox (1979) and
Larionov & Kryukov (1984) transcriptions, via plot_sulfate_ff79_larionov's
loaders (nothing re-fitted, no poster_facts.compute() needed).

fig_E: sigma(P) in S/m, LINEAR y, three panels split by magnitude (~0.15 /
~0.012 / ~0.0013 S/m). fig_F: pressure ratio sigma_P/sigma_0.1MPa with the six
L&K 0.01 mol/kg isotherms (25-150 C), the F&F 25 C four-salt cluster and the
Fisher (1962) grey dashed cross-check, full 0-800 MPa range.

Style conventions under test: L&K dashed with markers ('^' in fig_E, 'o' in
fig_F), F&F solid with markers; built exactly as make_poster_figures.main()
builds them (fn(res) with res unused)."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'cortes2026', 'agu2026_poster'))
sys.path.insert(0, os.path.join(REPO, 'cortes2026'))
sys.path.insert(0, REPO)
import make_poster_figures as m  # noqa: E402

LAR_MAX_MPA = 784.6   # Larionov & Kryukov's top station
FF_MAX_MPA = 2000 * 0.101325   # F&F 2000 atm = 202.65 MPa


@pytest.fixture(scope='module')
def fig_e():
    m.setup()
    fig = m.fig_E(None)   # res is ignored; only the sulfate loaders are used
    yield fig
    plt.close(fig)


@pytest.fixture(scope='module')
def fig_f():
    m.setup()
    fig = m.fig_F(None)
    yield fig
    plt.close(fig)


# ---------------------------------------------------------------- fig E
def test_fig_e_three_linear_panels(fig_e):
    assert len(fig_e.axes) == 3
    for ax in fig_e.axes:
        assert ax.get_yscale() == 'linear'
        assert ax.get_xlabel() == 'Pressure (MPa)'
    assert 'S/m' in fig_e.axes[0].get_ylabel()


def test_fig_e_series_counts_and_styles(fig_e):
    a, b, c = fig_e.axes
    lar = {ax: [ln for ln in ax.get_lines() if ln.get_linestyle() == '--' and ln.get_marker() == '^']
           for ax in (a, b, c)}
    ff = {ax: [ln for ln in ax.get_lines() if ln.get_linestyle() == '-' and ln.get_marker() == 'o']
          for ax in (a, b, c)}
    # L&K dashed + markers: 0.01 mol/kg in (a), 0.0005 mol/kg in (b), none in (c)
    assert [len(lar[ax]) for ax in (a, b, c)] == [1, 1, 0]
    # F&F solid + markers: MgSO4 100.9e-4 in (a); MgSO4/CaSO4/CoSO4/NiSO4 ~5e-4
    # in (b); MgSO4 0.488e-4 in (c)
    assert [len(ff[ax]) for ax in (a, b, c)] == [1, 4, 1]
    for ax in (a, b):
        assert np.max(lar[ax][0].get_xdata()) == pytest.approx(LAR_MAX_MPA)
    for ax, lines in ff.items():
        for ln in lines:
            assert np.max(ln.get_xdata()) == pytest.approx(FF_MAX_MPA, abs=0.1)


def test_fig_e_svg_labels(fig_e, tmp_path):
    with matplotlib.rc_context({'svg.fonttype': 'none'}):
        fig_e.savefig(tmp_path / 'fig_E.svg')
    svg = (tmp_path / 'fig_E.svg').read_text()
    assert '<text' in svg
    for frag in ('F&amp;F 1979', 'L&amp;K 1984', 'NiSO', 'CaSO', 'CoSO', 'MgSO',
                 '0.01 mol/kg', '0.0005 mol/kg', 'Larionov &amp; Kryukov (1984)'):
        assert frag in svg, frag


# ---------------------------------------------------------------- fig F
def test_fig_f_axes_and_hline(fig_f):
    (ax,) = fig_f.axes
    assert ax.get_yscale() == 'linear'
    assert '\\sigma_P' in ax.get_ylabel()
    ref = [ln for ln in ax.get_lines() if len(ln.get_ydata()) == 2
           and np.allclose(ln.get_ydata(), 1.0) and ln.get_xdata()[1] - ln.get_xdata()[0] > 0.9]
    assert len(ref) == 1   # the sigma ratio = 1 reference line
    assert ax.get_xlim()[1] > LAR_MAX_MPA   # full 0-800 MPa range


def test_fig_f_series(fig_f):
    (ax,) = fig_f.axes
    lines = ax.get_lines()
    lar = [ln for ln in lines if ln.get_linestyle() == '--' and ln.get_marker() == 'o']
    assert len(lar) == 6   # L&K 0.01 mol/kg isotherms, 298-423 K
    assert max(np.max(ln.get_xdata()) for ln in lar) == pytest.approx(LAR_MAX_MPA)
    # the 348 K isotherm drops its misprint 784.6 MPa cell, so it ends at 686.5
    assert min(np.max(ln.get_xdata()) for ln in lar) == pytest.approx(686.5)
    ff = [ln for ln in lines if ln.get_linestyle() == '-' and ln.get_marker() == 's']
    assert len(ff) == 4   # MgSO4, CaSO4, CoSO4, NiSO4 at ~5e-4 mol/kg, 25 C
    for ln in ff:
        assert np.max(ln.get_xdata()) == pytest.approx(FF_MAX_MPA, abs=0.1)
        assert 1.09 < np.max(ln.get_ydata()) < 1.11   # the braid tops near +10%
    f62 = [ln for ln in lines if ln.get_linestyle() == '--' and ln.get_marker() == 'D']
    assert len(f62) == 1   # Fisher 1962 grey dashed cross-check
    # all ratio curves start at 1 at the 0.1 MPa station
    for ln in lar + ff + f62:
        assert ln.get_ydata()[0] == pytest.approx(1.0)


def test_fig_f_svg_labels(fig_f, tmp_path):
    with matplotlib.rc_context({'svg.fonttype': 'none'}):
        fig_f.savefig(tmp_path / 'fig_F.svg')
    svg = (tmp_path / 'fig_F.svg').read_text()
    assert '<text' in svg
    for frag in ('150', '125', '100', '75', '50', '25',     # the six isotherm labels
                 'L&amp;K 1984', 'Fisher &amp; Fox 1979', 'Fisher 1962', 'mol/kg'):
        assert frag in svg, frag

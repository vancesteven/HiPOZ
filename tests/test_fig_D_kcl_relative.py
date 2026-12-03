"""Poster fig_D: KCl 0.70 mol/kg relative sigma vs P with Horne & Young (1967)
digitized isotherms overlaid (dash-dot, no markers, at their full extent: stations
to ~438 MPa; our runs still end at 200 MPa).

Built once from poster_facts.compute() (step CSVs only, nothing re-fitted),
exactly as make_poster_figures.main() builds it. The SVG check renders with
svg.fonttype='none' so the label text stays searchable (the shipped png/pdf
keep the poster rc)."""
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
import poster_facts as pf  # noqa: E402


@pytest.fixture(scope='module')
def fig_d():
    m.setup()
    res = pf.compute()
    fig = m.fig_D(res)
    yield fig
    plt.close(fig)


def _lines(fig):
    (ax,) = fig.axes
    return ax, ax.get_lines()


def test_single_axes_and_axis_dressing(fig_d):
    assert len(fig_d.axes) == 1
    ax, lines = _lines(fig_d)
    assert ax.get_ylabel() == r'$\sigma(P)\,/\,\sigma$(1 bar)'
    assert ax.get_xlabel() == 'Pressure (MPa)'
    assert ax.get_title() == 'KCl 0.70 mol/kg'
    assert list(ax.get_xticks()) == [0, 100, 200, 300, 400]
    assert ax.get_xlim()[1] > 438.4   # full H&Y extent (max station ~438.36 MPa) fits
    # the sigma(1 bar) = 1 reference line spans the axes
    ref = [ln for ln in lines if len(ln.get_ydata()) == 2
           and np.allclose(ln.get_ydata(), 1.0) and ln.get_xdata()[1] - ln.get_xdata()[0] > 0.9]
    assert len(ref) == 1


def test_horne_young_dashdot_full_extent(fig_d):
    ax, lines = _lines(fig_d)
    hy = [ln for ln in lines if ln.get_linestyle() == '-.']
    assert len(hy) == 4  # 0.30 mol/kg at 24.75/5.50 C, 1.03 mol/kg at 18.11/0.22 C
    for ln in hy:
        assert np.max(ln.get_xdata()) <= 440.0
        assert ln.get_marker() in ('', 'None', None)
        assert 1.0 <= np.min(ln.get_ydata()) and np.max(ln.get_ydata()) < 1.15
    # no clip any more: the 0.30 mol/kg family reaches its ~438 MPa top station
    # and the 1.00 mol/L family its ~392 MPa one
    assert max(np.max(ln.get_xdata()) for ln in hy) == pytest.approx(438.357255)
    assert min(np.max(ln.get_xdata()) for ln in hy) == pytest.approx(392.266)


def test_our_kcl_isotherms_present(fig_d):
    ax, lines = _lines(fig_d)
    # guide curves: solid, poster line width, 200-point polyfit evaluations
    ours = [ln for ln in lines if ln.get_linestyle() == '-'
            and ln.get_linewidth() == m.LW and len(ln.get_xdata()) == 200]
    assert len(ours) > 0
    assert len(ours) == 6  # the six Nov 2026 KCl 8 S/m standard runs
    for ln in ours:
        assert np.max(ln.get_xdata()) <= 201.0
    # the ratio curves stay inside the chosen y limits
    lo, hi = ax.get_ylim()
    assert all(lo < np.min(ln.get_ydata()) and np.max(ln.get_ydata()) < hi for ln in ours)


def test_svg_carries_horne_label(fig_d, tmp_path):
    with matplotlib.rc_context({'svg.fonttype': 'none'}):
        fig_d.savefig(tmp_path / 'fig_D.svg')
    svg = (tmp_path / 'fig_D.svg').read_text()
    assert '<text' in svg
    assert 'Horne &amp; Young 1967' in svg        # spelt out once, in the panel label
    # three compact end labels + the note's '(H&Y published mol/L; ...)' line
    assert svg.count('H&amp;Y') == 4
    for frag in ('0.30 mol/kg', '1.03 mol/kg', 'KCl 0.70 mol/kg'):
        assert frag in svg, frag

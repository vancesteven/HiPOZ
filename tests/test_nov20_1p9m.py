"""Nov 20-24 2026: seven NaCl 1.9 mol/kg isotherms, ONE K from the Nov 19 True Standard."""
import os
import sys

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'cortes2026'))
sys.path.insert(0, REPO)
import sigma_P_sources as S  # noqa: E402
import plot_sigma_P_main as M  # noqa: E402

RUNS = ['NaCl 1.9 m, Nov 20, 1.0 C', 'NaCl 1.9 m, Nov 20, 6.5 C',
        'NaCl 1.9 m, Nov 20-23, 11.1 C', 'NaCl 1.9 m, Nov 23, 15.7 C',
        'NaCl 1.9 m, Nov 23, 20.2 C', 'NaCl 1.9 m, Nov 24, 24.9 C',
        'NaCl 1.9 m, Nov 24, 29.6 C']
STD = 'Nov 19 KCl std (8 S/m bottle)'


def test_seven_runs_step_counts_and_one_K():
    st = pd.read_csv(S.STEPS_2026_CSV, parse_dates=['time'])
    n = [int((st.run == r).sum()) for r in RUNS]
    # 1.0 C run: 11 triplets, but the 10:47 and 10:52 150 MPa triplets are < 4 min
    # apart and merge into one 6-sweep step under the generic grouping rule
    assert n == [10, 9, 9, 9, 9, 9, 9] and sum(n) == 64
    assert [int(st[st.run == r].n.sum()) for r in RUNS] == [33, 27, 27, 27, 27, 27, 27]
    k = st[st.run.isin(RUNS)].K_cell
    assert k.nunique() == 1
    assert k.iloc[0] == pytest.approx(116.56, abs=1.0)


def test_284K_run_spans_weekend_and_all_sweeps_assigned_once():
    st = pd.read_csv(S.STEPS_2026_CSV, parse_dates=['time'])
    g = st[st.run == 'NaCl 1.9 m, Nov 20-23, 11.1 C']
    days = set(g.time.dt.strftime('%Y%m%d'))
    assert days == {'20261120', '20261123'}
    assert g[g.time.dt.strftime('%Y%m%d') == '20261123'].descent.astype(bool).all()
    sw = pd.read_csv(S.SWEEPS_2026_CSV, keep_default_na=False)
    s = sw[sw.run.isin(RUNS)]
    assert len(s) == 195
    assert not s.filename.duplicated().any()


def test_hierarchy_untouched_at_1p9m():
    assert S.sigma_ref_1bar('NaCl', 1.9, 25.0)[1] == 'McCleskey et al. (2012)'


@pytest.fixture(scope='module')
def main_data():
    return M.load_main()


def test_main_does_not_anchor_1p9m(main_data):
    d, table = main_data
    new = d[d.run.isin(RUNS)]
    assert set(new.run) == set(RUNS)
    assert (new.anchor_factor == 1.0).all()
    assert (new.anchor_source == STD).all()
    t = table.set_index('run')
    assert not t.loc[RUNS, 'applied'].any()
    assert t.loc['NaCl 0.9 m, Nov 16', 'applied']
    old = d[d.run == 'NaCl 0.9 m, Nov 16']
    assert old.anchor_factor.iloc[0] == pytest.approx(1.0, abs=0.002)
    # the anchored 0.9 m runs keep their factors (a real anchor was applied)
    assert (t.loc[[r for r in t.index if r not in RUNS], 'applied']).all()
    a = d[d.run == 'NaCl 0.9 m, Nov 18-19, 7.0 C']
    assert a.anchor_factor.iloc[0] == pytest.approx(t.loc['NaCl 0.9 m, Nov 18-19, 7.0 C', 'factor'])


def test_ratio_at_200_MPa_and_cooling_trend():
    ours = S.with_ratio(S.our_steps_2026(False))
    r200 = {}
    for r in RUNS:
        g = ours[ours.run == r]
        top = g.loc[g.P_MPa.idxmax()]
        assert top.P_MPa > 150
        assert 1.0 < top.ratio < 1.2, (r, top.ratio)
        r200[r] = top.ratio
    assert r200[RUNS[0]] > r200[RUNS[-1]]

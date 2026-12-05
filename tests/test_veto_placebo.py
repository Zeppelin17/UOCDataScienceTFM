import numpy as np
import pandas as pd

from tfm.veto_placebo import _draw_vetoes, summarize_placebos


def test_veto_draw_has_52_distinct_active_months_and_preserves_fixed_episode():
    active = np.arange(0, 662, 2)
    episode = np.array([202, 260])
    rng = np.random.default_rng(42)
    for forced in (np.array([], dtype=int), episode):
        for _ in range(10):
            selection = _draw_vetoes(active, 52, forced, rng)
            assert len(np.unique(selection)) == 52
            assert np.isin(selection, active).all()
            assert np.isin(forced, selection).all()


def test_percentile_excludes_ties_and_upper_tail_includes_them():
    draws = pd.DataFrame({
        "scenario": ["unconditional"] * 3 + ["fixed_1987"] * 3,
        "sharpe": [0.1, 0.6, 0.6, 0.3, 0.4, 0.5],
        "both_episode_vetoes": [False, True, False, True, True, True],
    })
    summary = summarize_placebos(draws, 0.6).set_index("scenario")
    assert summary.equal_or_higher.tolist() == [2, 0]
    np.testing.assert_allclose(summary.m1_percentile, [100 / 3, 100])
    assert summary.both_episode_vetoes.tolist() == [1, 3]

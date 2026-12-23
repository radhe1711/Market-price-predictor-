import numpy as np

from predictor import most_probable, simulate


def test_picks_the_path_theory_predicts():
    """For a driftless random walk the most probable path is flat, and the flat path's tube probability is known."""
    walks = np.random.default_rng(1).normal(0, 0.01, (10_300, 20)).cumsum(axis=1)
    paths, pool = walks[:300], walks[300:]
    best, prob, typical, width = most_probable(paths, pool)
    flat = (np.abs(pool).max(axis=1) < width).mean()
    assert 0.37 < flat < 0.55  # 0.371 is the continuous-time value; daily steps miss some exits
    assert typical < prob <= flat + 0.02
    assert np.abs(paths[best]).max() < width


def test_picks_the_crowded_path():
    crowd, lone = np.zeros((90, 5)), np.ones((10, 5))
    best, prob, _, _ = most_probable(np.array([lone[0], crowd[0]]), np.random.default_rng(0).permutation(np.vstack([crowd, lone])))
    assert best == 1 and 0.8 < prob <= 1


def test_simulation_has_no_drift_and_keeps_the_volatility():
    returns = np.random.default_rng(2).normal(0.002, 0.01, 1000)  # strong past trend that must not leak in
    ends = simulate(returns, 20, 10_000)[:, -1]
    assert abs(ends.mean()) < 0.003
    assert 0.8 < ends.std() / (0.01 * 20**0.5) < 1.2

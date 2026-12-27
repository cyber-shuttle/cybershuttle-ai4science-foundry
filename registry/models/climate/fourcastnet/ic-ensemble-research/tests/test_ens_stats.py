"""Unit tests for scripts/ens_stats.py. Run: python tests/test_ens_stats.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import ens_stats as es  # noqa: E402

rng = np.random.default_rng(0)


def test_lat_weights():
    w = es.lat_weights(720)
    assert w.shape == (720,)
    assert abs(w.mean() - 1.0) < 1e-12          # mean 1 over latitude
    assert abs(w[0]) < 1e-3 and abs(w[-1]) < 1e-3   # near zero at the poles
    assert abs(int(np.argmax(w)) - 360) <= 1          # largest at the equator
    # upstream uses pi ~ 3.1416, which makes the two pole weights a hair negative (about -1e-5);
    # kept on purpose for parity with utils/weighted_acc_rmse.py
    assert np.all(w >= -1e-4)


def test_rmse_and_acc_definitions():
    H, W = 24, 48
    w = es.lat_weights(H)
    a = rng.normal(size=(3, H, W))
    assert np.allclose(es.weighted_rmse(a, a, w), 0)
    assert np.allclose(es.weighted_acc(a, a, w), 1)
    assert np.allclose(es.weighted_acc(a, -a, w), -1)
    # constant offset b of one in every cell gives RMSE exactly 1 (weights have mean 1)
    assert np.allclose(es.weighted_rmse(a + 1.0, a, w), 1.0)
    b = rng.normal(size=(3, H, W))
    acc = es.weighted_acc(a, b, w)
    assert np.all(np.abs(acc) <= 1 + 1e-12)


def test_online_ensemble_matches_numpy():
    X = rng.normal(size=(7, 4, 6, 8)) * 3 + 5  # 7 members of a (4, 6, 8) field
    ens = es.OnlineEnsemble((4, 6, 8))
    for m in X:
        ens.update(m)
    assert np.allclose(ens.mean(), X.mean(axis=0))
    assert np.allclose(ens.var(), X.var(axis=0, ddof=1))
    one = es.OnlineEnsemble((2, 2, 2))
    one.update(np.ones((2, 2, 2)))
    assert np.all(np.isnan(one.var()))


def test_ensemble_scores_reliable_ensemble_gives_ratio_near_one():
    """If truth is drawn from the same distribution as the members, the adjusted ratio is ~1."""
    H, W, T, N = 36, 72, 3, 40
    w = es.lat_weights(H)
    sigma = np.array([1.0, 2.0, 3.0])[:, None, None]
    ens = es.OnlineEnsemble((T, H, W))
    for _ in range(N):
        ens.update(rng.normal(size=(T, H, W)) * sigma)
    truth = rng.normal(size=(T, H, W)) * sigma
    s = es.ensemble_scores(ens, truth, np.zeros((H, W)), std=2.0, w=w)
    assert np.allclose(s["spread"], 2.0 * sigma[:, 0, 0] * 1.0, rtol=0.05)  # std * sigma
    assert np.all(np.abs(s["spread_skill_adj"] - 1.0) < 0.15), s["spread_skill_adj"]
    for k in ("ens_mean_rmse", "ens_mean_acc", "spread", "spread_skill_raw", "spread_skill_adj"):
        assert s[k].shape == (T,)


def test_underdispersive_ensemble_gives_ratio_below_one():
    H, W, T, N = 36, 72, 2, 30
    w = es.lat_weights(H)
    ens = es.OnlineEnsemble((T, H, W))
    truth = rng.normal(size=(T, H, W))
    for _ in range(N):  # members hug a point far from the truth with a small scatter
        ens.update(0.2 * rng.normal(size=(T, H, W)))
    s = es.ensemble_scores(ens, truth, np.zeros((H, W)), std=1.0, w=w)
    assert np.all(s["spread_skill_adj"] < 0.5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

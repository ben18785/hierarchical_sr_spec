"""Unit tests of hsr.washout on synthetic arrays (no fits)."""
import numpy as np
import pytest
from scipy.special import logsumexp

from hsr import lookalike as la
from hsr import washout as wo

NS = [5, 10, 20, 50, 100, 200, 500]


def test_prior_arrays_renormalised_over_candidates():
    lp = wo.prior_arrays({"p": [-1.0, None, -3.0, -2.0]}, ["a", "b", "c", "d"], ["a", "b", "d"])["p"]
    assert np.isneginf(lp[1])
    assert np.isclose(logsumexp(lp[np.isfinite(lp)]), 0.0)
    assert np.isclose(lp[0] - lp[2], 1.0)


def test_washout_n_grid_and_censoring():
    ok = np.array([0, 0, 1, 0, 1, 1, 1], bool)
    assert wo.washout_n(NS, ok) == 100.0          # last failure at 50
    assert wo.washout_n(NS, np.ones(7, bool)) == 5.0
    assert np.isinf(wo.washout_n(NS, np.array([1, 1, 1, 1, 1, 1, 0], bool)))


def test_washout_n_interpolates_on_logit():
    lg = np.log(np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9]))
    n = wo.washout_n(NS, lg > np.log(0.5), lg)
    # logit 0.4 = -0.405, logit 0.6 = +0.405: half way between log 50 and log 100
    assert np.isclose(n, np.sqrt(50 * 100))


def test_posterior_paths_and_rival():
    # 3 sizes, 1 trajectory, 3 candidates; truth = 0
    L = np.array([[[0.0, 2.0, 1.0]], [[3.0, 2.0, 1.0]], [[6.0, 2.0, np.nan]]])
    lp = np.log(np.array([0.2, 0.5, 0.3]))
    logp, is_map, mode, runner = wo.posterior_paths(L, lp, np.array([0]))
    post0 = L[0, 0] + lp
    assert np.isclose(logp[0, 0], post0[0] - logsumexp(post0))
    assert not is_map[0, 0] and is_map[2, 0]
    # the NaN candidate is out of the set at the last size
    post2 = np.array([6.0, 2.0]) + lp[:2]
    assert np.isclose(logp[2, 0], post2[0] - logsumexp(post2))
    lf, mf, modef, runf = wo.posterior_paths(L, np.zeros(3), np.array([0]))
    assert wo.rival(mf[:, 0], modef[:, 0], runf[:, 0]) == 1
    # truth always the mode: the rival is the runner-up at the first size
    L2 = np.array([[[5.0, 2.0, 3.0]], [[6.0, 2.0, 1.0]]])
    lf, mf, modef, runf = wo.posterior_paths(L2, np.zeros(3), np.array([0]))
    assert wo.rival(mf[:, 0], modef[:, 0], runf[:, 0]) == 2


def test_posterior_paths_class_members():
    L = np.array([[[1.0, 1.0, 1.5]]])
    lp = np.zeros(3)
    members = np.array([[True, True, False]])
    logp, is_map, _, _ = wo.posterior_paths(L, lp, np.array([0]), members)
    assert np.isclose(np.exp(logp[0, 0]), 2 * np.e / (2 * np.e + np.exp(1.5)))
    assert is_map[0, 0]


def test_tempering_scales_log_odds():
    lp = np.log(np.array([0.7, 0.2, 0.1]))
    for tau in (0.25, 0.5, 1.5):
        t = la.temper(lp, tau)
        assert np.isclose(t[0] - t[2], tau * (lp[0] - lp[2]))
    assert np.allclose(la.temper(lp, 0), -np.log(3))


def test_equivalent_classes():
    # 2 sizes, 2 trajectories of one form, 4 candidates; truth 0; 1 matches the truth, 2 does not, 3 differs in k
    L = np.array([[[0.0, 0.1, 3.0, 0.0], [1.0, 1.2, 1.0, 1.0]],
                  [[2.0, 2.3, 1.0, 2.0], [3.0, 3.1, 3.0, 3.0]]])
    m = wo.equivalent_classes(L, np.array([0, 0]), np.array([0, 0]), [2, 2, 2, 3], 0.5)
    assert m[0].tolist() == [True, True, False, False]


def test_stratum_pools_bands():
    lp = np.array([-1.0, -2, -3, -4, -5, -6, -7, -8, -9, -10])
    real = np.ones(10, bool)
    novel = np.zeros(10, bool)
    novel[-1] = True
    pools = wo.stratum_pools([str(i) for i in range(10)], lp, real, novel,
                             {"low": {"q": [0.0, 0.2]}, "high": {"q": [0.8, 1.0]}})
    assert set(pools["low"]["indices"]) == {8, 9} or set(pools["low"]["indices"]) == {9}
    assert pools["low"]["novel"] == 1
    assert 0 in pools["high"]["indices"]


def test_screen_keeps_truth_and_close_candidates():
    cfg = {"screen": {"margin": 10, "max_keep": 50}, "taus": [0, 1, 1.5], "priors": ["p"], "ns_small": [5, 50]}
    design = {"config": cfg, "candidates": ["a", "b", "c", "d"],
              "priors": {"p": [np.log(0.25)] * 4},
              "true_forms": [{"index": 3}],
              "trajectories": [{"form": 0, "x": [0.0], "y": [0.0]}]}
    # truth (3) fits badly here but is always kept; c (2) is 50 nats behind and dropped
    L = np.array([[[0.0, -1.0, -50.0, -30.0]], [[0.0, -1.0, -50.0, -30.0]]])
    s = wo.screen(design, L)
    assert s["keep"]["0"] == [0, 1, 3]
    assert s["diag"]["0"]["max_excluded_log_post"] == pytest.approx(-50 - np.log1p(np.exp(-1) + np.exp(-30) + np.exp(-50)),
                                                                     abs=1e-6)
    assert wo.large_union(s) == [0, 1, 3]


def test_conventional_lookalike_picks_highest_prior_lookalike():
    L = np.array([[0.0, -1.0, -5.0, 0.5], [np.nan, 0.0, 0.0, 0.0]])
    lp = np.log(np.array([0.1, 0.2, 0.6, 0.1]))
    c = wo.conventional_lookalike(np.where(np.isnan(L), -np.inf, L), lp, np.array([0, 0]), 2.0)
    assert c[0] == 1            # 2 is not a look-alike (5 nats behind); 1 beats 3 on the prior
    assert c[1] == -1           # truth's fit failed


def test_pair_n():
    d = np.array([-3.0, -1.0, 1.0, 3.0, 5.0, 7.0, 9.0])
    assert wo.pair_n(NS, d, 0.0) == pytest.approx(np.sqrt(10 * 20))
    assert wo.pair_n(NS, d, -10.0) == 5.0
    assert np.isinf(wo.pair_n(NS, d, 10.0))
    # prior log-odds 4 against the truth: crossing between 50 (3) and 100 (5)
    assert wo.pair_n(NS, d, 4.0) == pytest.approx(np.sqrt(50 * 100))

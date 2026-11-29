"""hsr.mechprior: the literature-run extract, mechanism training counts and the
lambda mixture."""
import numpy as np
import pytest

from hsr import mechprior as mp


def _loso_fold(weighting):
    parts = {"a": ["f1", "f2", "f1"], "b": ["f3"]}
    if weighting == "equal":
        train = parts["a"] + parts["b"] * 3
    else:
        train = parts["a"] + parts["b"]
    return {"support": ["f1", "f2", "f3", "f4"],
            "folds": [{"train": train, "test": ["f1", "f4", "f4"], "test_models": []}],
            "test_corpus": f"c (left out; {weighting})", "train_sizes": {"a": 3, "b": 1}}


@pytest.mark.parametrize("weighting", ["equal", "pooled"])
def test_train_parts_rebuilds_sources(weighting):
    parts = dict(mp.train_parts(_loso_fold(weighting)))
    assert parts["a"] == ["f1", "f2", "f1"]
    assert parts["b"] == ["f3"] * (3 if weighting == "equal" else 1)


def test_train_parts_rejects_inconsistent_lists():
    F = _loso_fold("equal")
    F["folds"][0]["train"][-1] = "f2"
    with pytest.raises(ValueError):
        mp.train_parts(F)


def test_extract_run_groups_pairs_and_novelty():
    F = _loso_fold("pooled")
    rec = mp.extract_run(F, {"p": [-1.0, -2.0, -3.0, None]}, "loso")
    assert rec["source"] == "c" and rec["weighting"] == "pooled"
    assert rec["test"] == [["f1", "c", 0, 1], ["f4", "c", 1, 2]]
    assert rec["keys"] == ["f1", "f4"] and rec["lit"]["p"] == [-1.0, None]
    assert dict(rec["train"]["a"]) == {"f1": 2, "f2": 1}


def test_class_equal_counts_and_scaling():
    docs = [{"class": "x", "freq": {"k1": 30, "k2": 10}}, {"class": "y", "freq": {"k3": 10}}]
    c = mp.class_equal_counts(docs)
    assert c == {"k1": 30, "k2": 10, "k3": 40}
    s = mp.scale_counts(c, 8)
    assert s == {"k1": 3, "k2": 1, "k3": 4}
    assert mp.expand({"b": 1, "a": 2}) == ["a", "a", "b"]


def test_mixture_is_a_proper_convex_combination():
    l_lit = np.log(np.array([0.5, 0.3, 0.2]))
    l_mech = np.log(np.array([0.1, 0.1, 0.8]))
    for lam in mp.LAMBDAS:
        p = np.exp(mp.mix(l_lit, l_mech, lam))
        assert np.isclose(p.sum(), 1.0)
        assert np.allclose(p, (1 - lam) * np.exp(l_lit) + lam * np.exp(l_mech))
    assert np.allclose(mp.mix(l_lit, l_mech, 0.0), l_lit)


def test_select_lambda_finds_the_mixing_optimum():
    # forms drawn 80/20 from two disjoint components: the best mixture weight of the second is 0.2
    l_lit = np.log(np.array([0.5, 1e-9]))
    l_mech = np.log(np.array([1e-9, 0.5]))
    pairs = np.array([80.0, 20.0])
    lam, obj, f = mp.select_lambda({"s": (l_lit, l_mech, pairs)})
    assert abs(lam - 0.2) < 0.01
    assert obj >= f(0.0) and obj >= f(0.5)


def test_curve_weights_pairs():
    l_lit = np.array([-1.0, -10.0])
    l_mech = np.array([-10.0, -1.0])
    w = np.array([3.0, 1.0])
    out = mp.curve(l_lit, l_mech, w, {"all": np.array([True, True]), "none": np.array([False, False])}, (0.0,))
    assert np.isclose(out["all"][0], (3 * -1.0 + 1 * -10.0) / 4)
    assert out["none"] == [None]

"""Unit tests of hsr.datatest (small; the experiment runs on GitHub Actions)."""
import numpy as np
import pytest

from hsr import datatest as dt


def test_split_masks():
    x = [1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    fold, hi, lo = dt.split_masks(x, 5, 0.2)
    assert fold[0] == fold[1] == 0          # replicates share a fold
    assert sum(hi) == 2 and hi[-1] and hi[-2]
    assert lo[0] and lo[1] and lo[2] and not lo[3]


def test_set_ids():
    cfg = {"families": {"a": {"provenance": ["x", "y"], "subfield": "eco"},
                        "b": {"provenance": ["z"], "subfield": "eco"}}}
    by_fam, sets = dt.set_ids(cfg)
    assert by_fam["a"] == {"L0": "L0", "L1": "L1-x+y", "L2": "L2-eco"}
    assert sets["L2-eco"]["drop_sources"] == ["x", "y", "z"]
    assert sets["L2-eco"]["drop_label"] == "eco"


def test_renorm_and_bma():
    lt = dt.renorm(np.log([1.0, 3.0]))
    assert np.isclose(np.exp(lt).sum(), 1)
    # held-out BMA with equal train evidence: log of the prior-weighted mixture
    v = dt.bma_heldout(lt, np.zeros(2), np.array([0.0, -np.inf]))
    assert np.isclose(v, np.log(0.25))


def test_adjud_metrics_flat_bf_zero():
    Z = np.array([0.0, -1.0, -3.0])
    lt = dt.renorm(np.zeros(3))
    m = dt.adjud_metrics(lt, Z, {}, 0, None)
    assert np.isclose(m["log_bf_flat"], 0.0)
    assert np.isclose(m["logp_kstar"], -np.log(3))


def test_evidence_block_linear():
    from hsr.lookalike import compile_key
    cs = compile_key("c0*x1")
    x = np.linspace(0.1, 2, 12)
    rng = np.random.default_rng(0)
    y = 1.5 * x + 0.01 * rng.standard_normal(12)
    X = np.stack([x, x])[..., None]
    Y = np.stack([y, y])
    held = x > 1.6
    Mtr = np.stack([np.ones(12), ~held]).astype(float)
    Mte = np.stack([np.zeros(12), held]).astype(float)
    Z, E, S = dt.evidence_block(cs, X, Y, Mtr, Mte, n_starts=4, n_draws=32)
    assert np.all(np.isfinite(Z))
    assert np.isnan(E[0]) and np.isfinite(E[1]) and E[1] > 0     # good predictions: density > 1 per point
    assert S[1] < 1e-2


@pytest.mark.parametrize("s", ["2.5*x1/(0.7 + x1)", "x1*3.2 + 1.0"])
def test_float_to_key(s):
    st, key = dt.float_to_key(s)
    assert st == "ok" and "c0" in key and "x1" in key

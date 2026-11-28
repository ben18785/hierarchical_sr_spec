"""Property-tilted priors (hsr.propprior): properties of known forms, the
normalising constant and the fit of beta."""
import numpy as np
import pytest

from hsr import propprior as pp
from hsr import treecode as tc

A, X = ("a",), ("x",)
MM = ("/", ("*", A, X), ("+", A, X))                       # c0 x / (c1 + x)
EXPGROW = ("exp", ("*", A, X))                             # exp(c x)
POLE = ("/", A, ("-", A, X))                               # c0 / (c1 - x): a pole on x > 0
RICKER = ("/", ("*", A, X), ("exp", ("*", A, X)))           # c0 x exp(-c1 x)
LOG = ("log", X)
CONST = A


@pytest.fixture(scope="module")
def phi():
    P = pp.PhiComputer()
    names = P.names
    return lambda t: dict(zip(names, P(t)))


def test_michaelis_menten_positive_monotone_saturating(phi):
    f = phi(MM)
    for k in ("varies", "finite", "positive", "monotone", "saturating", "lim0", "zero0", "liminf", "polygrowth"):
        assert f[k] == 1.0, k
    assert f["unimodal"] == 0.0


def test_exponential_growth_is_unbounded(phi):
    f = phi(EXPGROW)
    assert f["liminf"] == 0.0 and f["polygrowth"] == 0.0 and f["saturating"] == 0.0
    assert f["monotone"] == 1.0 and f["positive"] == 1.0
    assert f["lim0"] == 1.0 and f["zero0"] == 0.0        # exp(0) = 1
    # with random signs, half the draws are decays: bounded with a finite limit
    assert 0.3 < f["liminf_s"] < 0.7


def test_pole_and_hump_and_log(phi):
    assert phi(POLE)["finite"] == 0.0
    assert phi(POLE)["positive"] == 0.0
    r = phi(RICKER)
    assert r["unimodal"] == 1.0 and r["monotone"] == 0.0 and r["zero0"] == 1.0 and r["liminf"] == 1.0
    lg = phi(LOG)
    assert lg["positive"] == 0.0 and lg["lim0"] == 0.0 and lg["monotone"] == 1.0
    c = phi(CONST)
    assert c["varies"] == 0.0 and c["finite"] == 1.0 and c["monotone"] == 0.0


def test_phi_bounded_cached_and_outside_space():
    P = pp.PhiComputer()
    v = P(MM)
    assert v.shape == (20,) and np.all((v >= 0) & (v <= 1))
    assert P(MM) is P.cache[pp.tree_key(MM)]
    assert np.all(P(None) == 0)
    big = A
    for _ in range(P.cfg.max_nodes):
        big = ("+", big, A)
    assert np.all(P(big) == 0)
    assert pp.PhiComputer(pp.PhiConfig(signed=False))(MM).shape == (10,)


def _tiny():
    """A finite 'prior' over five trees, with their properties."""
    trees = [MM, EXPGROW, POLE, RICKER, LOG]
    p = np.array([0.4, 0.25, 0.15, 0.15, 0.05])
    Phi = pp.PhiComputer(pp.PhiConfig(signed=False)).many(trees)
    return p, Phi


def test_z_exact_and_proper_on_tiny_case():
    p, Phi = _tiny()
    beta = np.array([0.5, -1.0, 2.0, 0.3, -0.7, 1.5, 0.0, 0.4, -0.2, 0.9])
    # exact Z with the probabilities as multiplicities
    z_exact = float(np.log(np.sum(p * np.exp(Phi @ beta))))
    assert np.isclose(pp.log_z(beta, Phi, p * 1000), z_exact)
    lt = pp.tilt_logp(np.log(p), Phi, beta, z_exact)
    assert np.isclose(np.exp(lt).sum(), 1.0)                       # proper
    assert np.allclose(pp.tilt_logp(np.log(p), Phi, np.zeros(10), 0.0), np.log(p))
    # bounds from 0 <= phi <= 1
    assert -np.abs(beta).sum() <= z_exact <= np.abs(beta).sum()


def test_z_monte_carlo_within_error():
    p, Phi = _tiny()
    beta = np.linspace(-1, 1.5, 10)
    z_exact = float(np.log(np.sum(p * np.exp(Phi @ beta))))
    rng = np.random.default_rng(3)
    idx = rng.choice(len(p), size=4000, p=p)
    u, c = np.unique(idx, return_counts=True)
    st = pp.z_stats(beta, Phi[u], c)
    assert abs(st["log_z"] - z_exact) < 4 * st["se"] + 1e-12
    assert 0 < st["ess"] <= 4000 and st["n"] == 4000
    # beta = 0: log Z = 0 exactly, no Monte Carlo error
    st0 = pp.z_stats(np.zeros(10), Phi[u], c)
    assert st0["log_z"] == pytest.approx(0.0, abs=1e-12) and st0["se"] == pytest.approx(0.0, abs=1e-12)


def test_fit_beta_recovers_a_tilt():
    """Data drawn from a tilted tiny prior: the fitted beta (with the exact
    prior as 'samples') reproduces the data's mean phi (moment matching)."""
    rng = np.random.default_rng(0)
    K, d = 40, 3
    Phi = rng.random((K, d))
    p = rng.dirichlet(np.ones(K))
    beta_true = np.array([1.0, -2.0, 0.5])
    q = p * np.exp(Phi @ beta_true)
    q /= q.sum()
    data = rng.choice(K, size=20000, p=q)
    g = {"lp": np.log(p)[data], "phi": Phi[data], "Phi": Phi, "counts": p * 1e6}
    beta, val = pp.fit_beta([g], ridge=0.0)
    lz, mu, _ = pp.tilted_moments(beta, Phi, p * 1e6)
    assert np.allclose(mu, Phi[data].mean(axis=0), atol=1e-6)
    assert np.allclose(beta, beta_true, atol=0.15)
    # beta = 0 is the base prior's mean log P, and the fit can only improve on it
    v0 = pp.objective(np.zeros(d), [g])[0]
    assert np.isclose(v0, np.log(p)[data].mean()) and val >= v0
    # the gradient vanishes at the optimum and the Hessian is negative definite
    _, grad, H = pp.objective(beta, [g])
    assert np.max(np.abs(grad)) < 1e-6 and np.all(np.linalg.eigvalsh(H) < 0)


def test_ridge_shrinks_and_infinite_lp_ignored():
    rng = np.random.default_rng(1)
    Phi = rng.random((30, 2))
    data = rng.integers(0, 30, 200)
    lp = np.full(200, -3.0)
    lp[:5] = -np.inf
    g = {"lp": lp, "phi": Phi[data], "Phi": Phi, "counts": np.ones(30)}
    b0, _ = pp.fit_beta([g], ridge=0.0)
    b1, _ = pp.fit_beta([g], ridge=1.0)
    assert np.linalg.norm(b1) < np.linalg.norm(b0)
    assert np.isfinite(pp.objective(b0, [g])[0])


def test_evaluate_counts_leaves_in_preorder():
    t = ("-", A, ("*", A, X))                                      # c0 - c1 x
    C = np.array([[2.0, 3.0]])
    x = np.array([1.0, 2.0])
    v, bad = pp.evaluate(t, C, x, np.arange(2))
    assert np.allclose(v, [[-1.0, -4.0]]) and not bad[0]
    assert tc.to_string(t) == "((a0)-(((a1)*(x0))))"

"""hsr.equivtrees: rearrangements, canonical classes and the constrained prior."""
import math

import numpy as np
import pytest

from hsr import equivtrees as eq
from hsr import treecode as tc
from hsr.adaptor import TreeAdaptor
from hsr.pyp import ContextSpec, TreeHPY

P = eq.unprefix

TRAIN = [P("* a / x + a x"), P("+ a * a x"), P("* a exp * a x"), P("* a pow x a"), P("/ a + a x"),
         P("+ a * a / x + a x"), P("* a / pow x a + a pow x a"), P("- a * a x")] * 3


def test_rearrangements_are_identities():
    t = P("* a / x + a x")
    members, complete = eq.rearrangements(t, cap=5000)
    assert complete
    flat = {eq.prefix(eq.unlabel(u)) for u in members}
    assert "* / x + a x a" in flat           # commutativity of *
    assert "/ * a x + a x" in flat           # a * (x / B) = (a * x) / B
    assert "* a * x inv + a x" in flat       # A / B = A * inv(B)
    assert "* a / x + x a" in flat
    ls = eq.label(t)
    assert all(eq.same_expression(u, ls) for u in members)
    assert all(tc.size(eq.unlabel(u)) <= tc.size(t) + 2 for u in members)


def test_rearrangements_cap():
    t = P("+ * a x + * a pow x a + * a exp x + a x")
    members, complete = eq.rearrangements(t, cap=50)
    assert len(members) == 50 and not complete


@pytest.mark.parametrize("pre", ["- x - a x", "/ x / a x", "+ a - x a", "inv / a x", "- + a x a", "/ * a x a"])
def test_local_rewrites_exact(pre):
    t = eq.label(P(pre))
    for u in eq._neighbours(t):
        assert eq.same_expression(u, t), (pre, u)


def test_insertions():
    ins = {eq.prefix(u) for u in eq.insertions(P("* a x"))}
    assert "* * a a x" in ins and "* exp a x" in ins and "* a * a x" in ins and "/ a x" in ins


def test_classifier():
    pytest.importorskip("fnprior")
    C = eq.Classifier(cpu_limit=20)
    assert C.is_canonical(P("+ a x"))
    assert not C.is_canonical(P("+ x a"))
    assert C.rstar(P("+ x a")) == ("ok", "+ a x")
    assert C.rstar(P("* a * a x")) == ("ok", "* a x")
    assert C.rstar(P("+ a a"))[0] == "nox"
    assert C.rstar(P("- x x"))[0] == "invalid"
    # an integer exponent is coded as a constant: x*x is in the power-law class
    assert C.rstar(P("* a * x x")) == ("ok", "* a pow x a")
    # the child-process backstop gives the same answers
    W = eq.Classifier(cpu_limit=20, wall=120)
    for pre in ("+ x a", "* a * a x", "+ a a", "* a / x + a x"):
        assert W.rstar(P(pre)) == C.rstar(P(pre))
    W.worker.close()


def _hang(t, cpu_limit, max_nodes):
    import time
    time.sleep(30)


def test_worker_backstop(monkeypatch):
    monkeypatch.setattr(eq, "form_of", _hang)
    w = eq._Worker(wall=1)
    assert w(P("+ a x"), 10, 60) == ("timeout", None, None)
    w.close()


def test_learn_forbidden():
    canon = [P("+ a x")]
    nonc = {P("+ x a"): 30, P("exp a"): 5}
    forb = eq.learn_forbidden(canon, nonc, min_count=20)
    assert ("R", "+", "x", "a") in forb and ("L", "+", None, "x") in forb
    assert ("L", "exp", None, "a") not in forb              # too rare to forbid
    assert ("L", None, None, "+") not in forb               # seen in a canonical tree


def _priors():
    h = TreeHPY(ContextSpec(n=2), seed=0).fit(TRAIN, None, 4, 2)
    a = TreeAdaptor(ContextSpec(n=2), mode="all", seed=0).fit(TRAIN, None, 4, 2)
    return [eq.Prior.from_model("hpy2", h), eq.Prior.from_model("tree_ad", a)]


@pytest.mark.parametrize("i", [0, 1])
def test_constrained_without_constraints_is_the_prior(i):
    pr = _priors()[i]
    cp = eq.ConstrainedPrior(pr, set())
    for t in TRAIN[:8] + [P("+ x a"), P("* exp x sin x")]:
        assert cp.logp(t) == pytest.approx(pr.logp(t), abs=1e-9)


@pytest.mark.parametrize("i", [0, 1])
def test_constrained_prior_is_proper(i):
    pr = _priors()[i]
    forb = {("R", "+", "x", "a"), ("R", "*", "x", "a"), ("L", "exp", None, "a"), ("L", "inv", None, "inv")}
    cp = eq.ConstrainedPrior(pr, forb)
    term = cp.termination(0)
    assert term["p_finite"] == pytest.approx(1.0, abs=1e-6)
    assert term["total_min"] == pytest.approx(1.0, abs=1e-9) and term["total_max"] == pytest.approx(1.0, abs=1e-9)
    assert cp.logp(P("+ x a")) == -math.inf
    assert cp.logp(P("+ a x")) >= pr.logp(P("+ a x")) - 1e-12   # mass moved, not lost
    # total over all trees of at most 5 nodes is at most one; forbidden trees get nothing
    small = _all_trees(5)
    lps = [cp.logp(t) for t in small]
    assert sum(math.exp(v) for v in lps) <= 1 + 1e-9
    bad = [t for t, v in zip(small, lps) if any(c in forb for c in eq.configs(t))]
    assert bad and all(cp.logp(t) == -math.inf for t in bad)


def test_constrained_logp_matches_node_dist():
    """P'(T) of the recursion equals the product of the constrained node choices (HPY)."""
    pr = _priors()[0]
    forb = {("R", "+", "x", "a"), ("L", "exp", None, "a")}
    cp = eq.ConstrainedPrior(pr, forb)
    nd = cp.node_dist(0)
    t = P("+ a * a exp x")
    lp = sum(math.log(nd(pos)[1] * nd(pos)[2][tc.V.index(s)]) for pos, s in tc.events(t))
    v = [math.log(cp._p(k, tc.ROOT, t)) for k in range(len(pr.snaps))]
    assert v[0] == pytest.approx(lp, abs=1e-9)


def _all_trees(m):
    out = []

    def gen(n):
        if n == 1:
            return [(s,) for s in tc.LEAVES]
        res = [(u, c) for u in tc.UNARY for c in gen(n - 1)]
        for k in range(1, n - 1):
            res += [(b, l, r) for b in tc.BINARY for l in gen(k) for r in gen(n - 1 - k)]
        return res
    for n in range(1, m + 1):
        out += gen(n)
    return out


def test_sample_and_logmeanexp():
    pr = _priors()[0]
    S = pr.sample(50, seed=1)
    assert sum(s is not None for s in S) > 40
    assert eq.logmeanexp([0.0, -np.inf]) == pytest.approx(math.log(0.5))

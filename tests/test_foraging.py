"""Foraging (functional-response) mechanism class of hsr.mechanisms: closed
forms derived from the time budget, checked exactly against the textbook
functional responses, and the generator's settings, speed-ups and shards."""
import json
import os

import numpy as np
import sympy as sp

from hsr import mechanisms as M
from hsr.mechanisms import X, foraging_chain, foraging_flux, foraging_form

DATA = os.path.join(os.path.dirname(__file__), "..", "hsr", "data")
a, h1, c, r, d = sp.symbols("a h1 c r d", positive=True)
Th, tau = sp.symbols("T_h tau", positive=True)   # handling time 1/h1, interference time 1/r


def _flux(mech, obs_power=0):
    return foraging_flux(M.ForagingMechanism(mech, obs_power=obs_power))


def _same(f, g):
    return sp.simplify(sp.cancel(f - g)) == 0


def test_holling_type_ii_from_time_budget():
    # search -> handle at rate a x (attack rate a, prey density x), handle -> search at rate 1/T_h:
    # the fraction of time searching is 1/(1 + a T_h x), so the intake is a x/(1 + a T_h x)
    f = _flux(foraging_chain(1, q_enc=1)).subs(h1, 1 / Th)
    assert _same(f, a * X / (1 + a * Th * X))
    rec = foraging_form(M.ForagingMechanism(foraging_chain(1, q_enc=1)))
    assert rec["key"] == "c0*x1/(c1 + x1)"
    assert rec["num_support"] == [1] and rec["den_support"] == [0, 1]


def test_holling_type_iii():
    f = _flux(foraging_chain(1, q_enc=2)).subs(h1, 1 / Th)
    assert _same(f, a * X ** 2 / (1 + a * Th * X ** 2))
    assert foraging_form(M.ForagingMechanism(foraging_chain(1, q_enc=2)))["key"] == "c0*x1**2/(c1 + x1**2)"


def test_beddington_deangelis():
    # interference while searching at rate c (= c' P, P fixed), recovery at rate 1/tau
    f = _flux(foraging_chain(1, q_enc=1, interference="searching")).subs({h1: 1 / Th, r: 1 / tau})
    assert _same(f, a * X / (1 + a * Th * X + c * tau))
    # x1 = predator density P: interference rate c P; prey density absorbed into a
    f = _flux(foraging_chain(1, q_enc=0, interference="searching", q_int=1)).subs({h1: 1 / Th, r: 1 / tau})
    assert _same(f, a / (1 + a * Th + c * tau * X))


def test_crowley_martin():
    # interference in every state, the time budget frozen while interfering: the two factors separate
    f = _flux(foraging_chain(1, q_enc=1, interference="all")).subs({h1: 1 / Th, r: 1 / tau})
    assert _same(f, a * X / ((1 + a * Th * X) * (1 + c * tau)))
    f = _flux(foraging_chain(1, q_enc=0, interference="all", q_int=1)).subs({h1: 1 / Th, r: 1 / tau})
    assert _same(f, a / ((1 + a * Th) * (1 + c * tau * X)))


def test_ratio_dependent_arditi_ginzburg():
    # x1 = predator density, encounter rate a N / P with N fixed (absorbed): (a/x)/(1 + a T_h / x)
    f = _flux(foraging_chain(1, q_enc=-1)).subs(h1, 1 / Th)
    assert _same(f, (a / X) / (1 + a * Th / X))
    # total intake of the predator population, P f(P)
    f = _flux(foraging_chain(1, q_enc=-1), obs_power=1).subs(h1, 1 / Th)
    assert _same(f, a / (1 + a * Th / X))


def test_erlang_handling_and_prey_escape():
    # two handling stages at rates h1, h2: mean handling time 1/h1 + 1/h2
    h2 = sp.Symbol("h2", positive=True)
    f = _flux(foraging_chain(2, q_enc=1))
    assert _same(f, a * X / (1 + a * X * (1 / h1 + 1 / h2)))
    # escape from the first stage at rate e: a fraction h1/(h1 + e) of attacks succeed
    e = sp.Symbol("e", positive=True)
    f = _flux(foraging_chain(1, q_enc=1, escape=True))
    assert _same(f, a * X * h1 / (h1 + e + a * X))


def test_gut_capacity_one_is_a_three_state_cycle():
    # search -(a x)-> handle -(h1)-> full -(d)-> search: intake 1/(1/(a x) + 1/h1 + 1/d)
    f = _flux(foraging_chain(1, q_enc=1, gut=1))
    assert _same(f, 1 / (1 / (a * X) + 1 / h1 + 1 / d))


def test_gut_capacity_two_raises_the_degree():
    rec = foraging_form(M.ForagingMechanism(foraging_chain(1, q_enc=1, gut=2)))
    assert rec["num_support"] == [1, 2] and rec["den_support"] == [0, 1, 2]
    rec = foraging_form(M.ForagingMechanism(foraging_chain(1, q_enc=1, gut=2, hunger=True)))
    assert rec["num_support"] == [1, 2] and rec["den_support"] == [0, 1, 2]


def test_numeric_flux_equals_symbolic():
    # small mechanisms only: the generic symbolic solve is slow beyond a few states
    rng = np.random.default_rng(11)
    mechs = [M.random_mechanism(rng, max_states=3, max_extra=1) for _ in range(4)]
    mechs += [foraging_chain(2, 1, escape=True, alt_prey=True), foraging_chain(1, -1, interference="all", q_int=1),
              foraging_chain(1, 2, gut=1, interference="searching")]
    for mech in mechs:
        vals = {n: int(rng.integers(2, 50)) for *_, n in mech.edges}
        sym = mech.flux().subs({sp.Symbol(n, positive=True): v for n, v in vals.items()})
        assert sp.cancel(sym - mech.flux(vals)) == 0


def test_enzyme_generator_unchanged_by_the_exact_solvers():
    # the first mechanisms of the committed corpora are reproduced exactly
    for cls in ("enzyme", "temperature"):
        recs, _ = M.generate_class(cls, 40, seed=0)
        with open(os.path.join(DATA, f"corpus_mech_{cls}.json")) as fh:
            ref = json.load(fh)["per_model"]
        assert {r["id"]: [r["key"]] for r in recs} == {k: v for k, v in ref.items() if int(k[len(cls):]) < 40}


def test_generator_settings_shards_and_merge():
    gen = {"max_handling": 2, "p_gut": 0.0, "p_interf": 0.0}
    a1 = M.corpus_summary("foraging", 30, 3, gen=gen)
    a2 = M.corpus_summary("foraging", 30, 3, gen=gen)
    assert a1 == a2 and a1["generator"] == gen
    b = M.corpus_summary("foraging", 30, 4, gen=gen)
    m = M.merge_summaries([a1, b])
    assert m["n_mechanisms"] == 60 and m["seeds"] == [3, 4]
    assert sum(m["freq"].values()) + sum(m["dropped"].values()) == 60
    # no gut, no interference, at most two handling stages: only first- and second-order rationals
    assert all(k.count("**3") == 0 for k in m["freq"])


def test_settings_reach_the_thermal_enzyme_core():
    rng1, rng2 = np.random.default_rng(5), np.random.default_rng(5)
    t1 = M.random_thermal_mechanism(rng1, enzyme={"p_rev": 0.0, "p_second": 0.0, "p_deadend": 0.0})
    t2 = M.random_thermal_mechanism(rng2)
    assert len(t1.mech.edges) <= len(t2.mech.edges)

"""Learning curves (hsr.learncurve; workflow/scripts/learncurve_steps.py)."""
import importlib.util
import json
import os

import numpy as np
import pytest
import yaml

from hsr import grammar_compare as gc
from hsr import learncurve as lc
from hsr import temporal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _steps():
    spec = importlib.util.spec_from_file_location("learncurve_steps",
                                                  os.path.join(ROOT, "workflow", "scripts", "learncurve_steps.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg():
    with open(os.path.join(ROOT, "config", "config.yaml")) as fh:
        c = yaml.safe_load(fh)
    return {**c["learncurve"], "variants": c["hpyv"]["variants"]}


def _corpus(path, per_model):
    path.write_text(json.dumps({"per_model": per_model}))
    return str(path)


@pytest.fixture
def toy(tmp_path):
    cand = tmp_path / "cand.json"
    cand.write_text(json.dumps({"keys": ["c0*x1", "x1**2"]}))
    sources = {
        "a": _corpus(tmp_path / "a.json", {f"a{i}": (["c0*x1/(c1 + x1)"] if i % 2 else ["c0*exp(c1*x1)", "c0*x1"])
                                           for i in range(10)}),
        "b": _corpus(tmp_path / "b.json", {"b0": ["c0*x1**c1"], "b1": ["c0 + c1*x1"], "b2": []}),
        "u": _corpus(tmp_path / "u.json", {"u0": ["sqrt(x1)"], "u1": ["c0*log(x1)"]}),
    }
    holdouts = {"h": _corpus(tmp_path / "h.json", {"p0": ["c0*x1/(c1 + x1)", "c0*tanh(x1)"], "p1": ["c0*x1"]})}
    dates = {"years": {"a": {f"a{i}": 2000 + 2 * i for i in range(9)}, "b": {"b0": 2001, "b1": 2020}},
             "undated_sources": ["u"]}
    D = lc.build_design({}, dates, sources=sources, holdouts=holdouts, candidates=str(cand))
    cfg = {"seed": 0, "fractions": [0.25, 0.5, 1.0], "reps": 2, "temporal_cutoff": 2010,
           "tests": {"holdout": ["equal", "pooled"], "temporal": ["equal"], "loso": ["equal"]},
           "loso_sources": [], "sources_axis": {"k": [1], "weightings": ["equal"]}, "sources": ["a", "b", "u"],
           "priors": ["sym0"], "sweeps": 2, "keep": 1, "flat_nats": 0.25, "jobs": 2,
           "cost": {"overhead": 1, "sym0": 0.001}, "mem_mb": {"sym0": 100},
           "variants": {"sym0": {"n": 0, "drop_L": [], "drop_R": []}}}
    return D, cfg, sources, holdouts, dates, str(cand)


# --------------------------------------------------------------- subsampling
def test_subsample_is_nested_deterministic_and_keeps_at_least_one():
    pool = list(range(0, 200, 2))
    prev = None
    for f in (0.1, 0.25, 0.5, 0.75, 1.0):
        s = lc.subsample(pool, 200, f, 0, 1, "src")
        assert s == sorted(s) and set(s) <= set(pool)
        assert len(s) == (len(pool) if f == 1 else max(1, round(f * len(pool))))
        assert s == lc.subsample(pool, 200, f, 0, 1, "src")
        if prev is not None:
            assert set(prev) <= set(s)
        prev = s
    assert lc.subsample([5], 10, 0.01, 0, 0, "x") == [5]
    assert lc.subsample(pool, 200, 0.5, 0, 1, "src") != lc.subsample(pool, 200, 0.5, 0, 2, "src")


def test_sources_left_out_nested_in_k():
    prev = set()
    for k in range(0, 12, 2):
        s = set(lc.sources_left_out(0, 1, k))
        assert len(s) == k and prev <= s
        prev = s
    assert lc.sources_left_out(0, 0, 4) == lc.sources_left_out(0, 0, 4)


def test_weight_matches_grammar_compare():
    parts = {"a": [1, 2, 3, 4, 5, 6], "b": [7], "c": [8, 9], "d": []}
    for w in ("equal", "pooled"):
        keys, labels = lc.weight(parts, w)
        assert keys == gc.weight_sources(parts, w)
        assert (keys, labels) == temporal.weight_labelled(parts, w)


# --------------------------------------------------------------- fits / sets
def test_configured_experiment():
    cfg = _cfg()
    fits = lc.enumerate_fits(cfg)
    n = len(cfg["fractions"]) * cfg["reps"]
    t = cfg["tests"]
    n_loso = len(cfg["loso_sources"] or lc.SOURCE_ORDER)
    n_k = len([k for k in cfg["sources_axis"]["k"] if k]) * cfg["reps"] * len(cfg["sources_axis"]["weightings"])
    assert len(fits) == n * (len(t["holdout"]) + len(t["temporal"]) + n_loso * len(t["loso"])) + n_k
    assert tuple(lc.SOURCE_ORDER) == tuple(gc.SOURCES) and tuple(lc.HOLDOUT_ORDER) == tuple(gc.HOLDOUT_SOURCES)
    assert set(cfg["priors"]) - {"fnprior_kn"} <= set(cfg["variants"])
    assert set(cfg["priors"]) <= set(cfg["mem_mb"]) and set(cfg["priors"]) <= set(cfg["cost"])
    assert 1.0 in cfg["fractions"] and 0.5 in cfg["fractions"]


def test_training_and_test_sets(toy):
    D, cfg, *_ = toy
    sup = D["support"]
    fits = {f["id"]: f for f in lc.enumerate_fits(cfg)}
    # models without a form are left out of the design
    assert D["sources"]["b"]["models"] == ["b0", "b1"] and D["sources"]["u"]["years"] is None
    # full hold-out fit: every pair once (pooled), test = the hold-out pairs
    k, lab = lc.training_set(D, fits["holdout_pooled_f100_r0"], cfg)
    assert len(k) == 15 + 2 + 2 and lab.count("a") == 15
    t, tl = lc.test_set(D, fits["holdout_pooled_f100_r0"], cfg)
    assert [sup[i] for i in t] == ["c0*tanh(x1)", "c0*x1/(c1 + x1)", "c0*x1"] and set(tl) == {"h"}
    # a quarter of each source's models, at least one
    p = lc.training_parts(D, fits["holdout_pooled_f025_r0"], cfg)
    assert {n: len(v) > 0 for n, v in p.items()} == {"a": True, "b": True, "u": True}
    # leave one source out
    f = fits["loso-b_equal_f100_r1"]
    assert "b" not in lc.training_parts(D, f, cfg)
    assert [sup[i] for i in lc.test_set(D, f, cfg)[0]] == ["c0*x1**c1", "c0 + c1*x1"]
    # temporal: models dated before the cutoff, undated sources whole; test = dated >= cutoff
    f = fits["temporal2010_equal_f100_r0"]
    p = lc.training_parts(D, f, cfg)
    assert len(p["a"]) == 2 + 1 + 2 + 1 + 2 and [sup[i] for i in p["b"]] == ["c0*x1**c1"] and len(p["u"]) == 2
    t, tl = lc.test_set(D, f, cfg)
    assert tl == ["a"] * 6 + ["b"]          # a5..a8 (a9 undated: dropped), b1
    # sources axis: k sources left out at fraction 1
    f = fits["holdout_equal_k01_r0"]
    assert len(f["left_out"]) == 1 and f["left_out"][0] not in lc.training_parts(D, f, cfg)
    assert lc.full_fit(f)["left_out"] == [] and lc.full_fit(fits["loso-a_equal_f025_r1"])["left_out"] == ["a"]


def test_design_reproduces_the_existing_folds():
    """On the committed corpora, the fraction-1 fits are exactly the hold-out, temporal and LOSO folds."""
    with open(os.path.join(ROOT, "hsr", "data", "model_dates.json")) as fh:
        dates = json.load(fh)
    D = lc.build_design({}, dates)
    cfg = {**_cfg(), "sources": list(gc.SOURCES)}
    fits = {f["id"]: f for f in lc.enumerate_fits(cfg)}
    sup = D["support"]
    for w in ("equal", "pooled"):
        F = gc.make_holdout({}, gc.HOLDOUT_SOURCES, w)
        assert F["support"] == sup
        k, _ = lc.training_set(D, fits[f"holdout_{w}_f100_r0"], cfg)
        assert [sup[i] for i in k] == F["folds"][0]["train"]
        assert [sup[i] for i in lc.test_set(D, fits[f"holdout_{w}_f100_r0"], cfg)[0]] == F["folds"][0]["test"]
    y = cfg["temporal_cutoff"]
    T = temporal.make_temporal({}, dates, y, "equal")["folds"][0]
    k, lab = lc.training_set(D, fits[f"temporal{y}_equal_f100_r0"], cfg)
    assert [sup[i] for i in k] == T["train"] and lab == T["train_labels"]
    assert [sup[i] for i in lc.test_set(D, fits[f"temporal{y}_equal_f100_r0"], cfg)[0]] == T["test"]
    L = gc.make_loso({}, "jws", "equal")["folds"][0]
    k, _ = lc.training_set(D, fits["loso-jws_equal_f100_r0"], cfg)
    assert [sup[i] for i in k] == L["train"]
    assert [sup[i] for i in lc.test_set(D, fits["loso-jws_equal_f100_r0"], cfg)[0]] == L["test"]


def test_plan_covers_every_target_once(toy):
    D, cfg, *_ = toy
    plan = lc.plan_jobs(D, cfg, 3)
    t = [x for p in plan for x in p["targets"]]
    assert len(t) == len(set(t)) == len(lc.enumerate_fits(cfg)) * len(cfg["priors"])
    assert plan == lc.plan_jobs(D, cfg, 3)


# ------------------------------------------------------------------ metrics
def test_pair_metrics_sub_and_full():
    lp = {0: -1.0, 1: -2.0, 2: -10.0, 3: float("nan")}
    m = lc.pair_metrics(lp, [0, 1, 1, 2, 3], seen_sub={0}, seen_full={0, 1})
    assert m["all"] == pytest.approx(np.mean([-1, -2, -2, -10])) and m["n_unscored"] == 1
    assert m["seen_sub"] == -1 and m["novel_sub"] == pytest.approx(-14 / 3) and m["n_novel_sub"] == 3
    assert m["seen_full"] == pytest.approx(-5 / 3) and m["novel_full"] == -10 and m["n_novel_full"] == 1


def test_saturating_fit_and_verdict():
    x = np.repeat([0.1, 0.25, 0.5, 0.75, 1.0], 3)
    y = -5 - 2 * x ** -0.7
    s = lc.saturating_fit(x, y)
    assert s["a"] == pytest.approx(-5, abs=0.05) and s["c"] == pytest.approx(0.7, abs=0.02)
    assert s["gain_next_doubling"] == pytest.approx(2 * (1 - 2 ** -0.7), abs=0.02)
    assert lc.saturating_fit([1, 1, 2], [0, 0, 1]) is None
    assert lc.doubling_slope([1.0, 1.2, 1.1], [0.0, 0.1, 0.2])[0] == pytest.approx(1.0)
    assert lc.verdict(1.0, 0.1, 0.25) == "rising" and lc.verdict(1.0, 0.6, 0.25) == "flat"
    assert lc.verdict(0.1, 0.01, 0.25) == "flat" and lc.verdict(-1.0, 0.1, 0.25) == "falling"
    assert lc.verdict(None, None, 0.25) == "n/a"


# ---------------------------------------------------------- end to end (toy)
def test_score_report_plot_end_to_end(toy, tmp_path):
    pytest.importorskip("fnprior")
    D, cfg, *_ = toy
    steps = _steps()
    dp = tmp_path / "design.json"
    dp.write_text(json.dumps(D))
    spec = importlib.util.spec_from_file_location("hpyv_trees", os.path.join(ROOT, "workflow", "scripts",
                                                                            "hpyv_trees.py"))
    ht = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ht)
    tp = tmp_path / "trees.json"
    ht.main(str(tp), str(dp))
    root = tmp_path / "scores"
    cj = json.dumps(cfg)
    for f in lc.enumerate_fits(cfg):
        steps.score(str(dp), str(tp), lc.score_path(f["id"], "sym0", str(root)), f["id"], "sym0", cj)
    lp, dg = steps.load_score(lc.score_path("holdout_equal_f100_r0", "sym0", str(root)))
    assert all(np.isfinite(v) and v < 0 for v in lp.values())
    assert abs(dg["termination"][0]["p_finite"] - 1) < 1e-6
    md, js = tmp_path / "lc.md", tmp_path / "lc.json"
    steps.report(str(dp), str(md), str(js), cj, str(tmp_path / "RUN_ID"), str(root))
    R = json.loads(js.read_text())
    assert R["n_scores"] == R["n_expected"]
    c = R["curves"]["holdout_equal"]["priors"]["sym0"]
    assert [p["n"] for p in c["all"]["points"]] == [2, 2, 2]
    assert set(R["curves"]) == {"holdout_equal", "holdout_pooled", "temporal2010_equal", "loso_equal",
                                "sources_equal"}
    assert R["curves"]["sources_equal"]["x"] == [2, 3]
    # the 'full' novel set does not depend on the fraction
    nf = {R["fits"][f"holdout_equal_f{p}_r0"]["prior"]["sym0"]["n_novel_full"] for p in ("025", "050", "100")}
    assert len(nf) == 1
    assert "Verdict" in md.read_text()
    pytest.importorskip("matplotlib")
    steps.plot(str(js), str(tmp_path / "lc.pdf"))
    assert (tmp_path / "lc.pdf").stat().st_size > 0 and (tmp_path / "lc.png").exists()

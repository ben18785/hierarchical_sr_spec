"""Subfield-conditioned priors (hsr.subfield; workflow/scripts/subfield_steps.py, subfield_report.py)."""
import importlib.util
import json
import lzma
import math
import os
from collections import Counter

import numpy as np
import pytest
import yaml

from hsr import blend
from hsr import learncurve as lc
from hsr import subfield as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGN = os.path.join(ROOT, "results", "subfield", "design.json.xz")


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "workflow", "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg():
    with open(os.path.join(ROOT, "config", "config.yaml")) as fh:
        c = yaml.safe_load(fh)
    return {**c["subfield"], "variants": {p: c["hpyv"]["variants"][p] for p in c["subfield"]["priors"]
                                          if p in c["hpyv"]["variants"]}}


# ------------------------------------------------------------------ labels
def test_config_labels_every_source_and_known_models():
    cfg = _cfg()
    assert set(cfg["labels"]) == set(lc.SOURCE_ORDER) | set(lc.HOLDOUT_ORDER)
    meta = sf.load_meta(os.path.join(ROOT, "hsr", "data", "sources"))
    L = cfg["labels"]
    assert sf.model_label("michaelis_menten", L["biocat"], meta) == "biochemistry"
    assert sf.model_label("holling_II", L["biocat"], meta) == "ecology"
    assert sf.model_label("pk1_oral", L["biocat"], meta) == "pharmacology"
    assert sf.model_label("q10", L["biocat"], meta) == "thermal"
    assert sf.model_label("drc::LL.4", L["curvelib"], meta) == "pharmacology"
    assert sf.model_label("nlraa::SStemp3", L["curvelib"], meta) == "thermal"     # longest prefix wins
    assert sf.model_label("nlraa::SSricker", L["curvelib"], meta) == "ecology"
    assert sf.model_label("stats::SSlogis", L["curvelib"], meta) == sf.MIXED
    assert sf.model_label("stats::SSmicmen", L["curvelib"], meta) == "biochemistry"
    assert sf.model_label("cran:PK", L["rnls"], meta) == "pharmacology"
    assert sf.model_label("cran:vegan", L["rnls"], meta) == "ecology"
    assert sf.model_label("DoseFinding:betaMod", L["ecocurves"], meta) == "pharmacology"
    assert sf.model_label("sars:asymp", L["ecocurves"], meta) == "ecology"
    assert sf.model_label("Baranyi1994", L["ecocurves"], meta) == "ecology"
    assert sf.model_label("anything", L["sabiork"], meta) == "biochemistry"
    for n, r in L.items():
        assert r.get("why"), n


def test_label_rules_reject_unknown_labels():
    with pytest.raises(ValueError):
        sf.label_models(["m"], {"label": "astronomy"}, {"domain": {}, "task_view": {}, "package": {}}, ["ecology"])
    with pytest.raises(ValueError):
        sf.model_label("m", {"by": "domain", "map": {}}, {"domain": {}})       # no rule matches, no fallback


# --------------------------------------------------------------- committed design
@pytest.mark.skipif(not os.path.exists(DESIGN), reason="no committed design")
def test_committed_design_is_consistent():
    cfg = _cfg()
    with lzma.open(DESIGN, "rt") as fh:
        D = json.load(fh)
    sub = set(D["subfields"])
    for grp in ("sources", "holdouts"):
        for n, S in D[grp].items():
            assert len(S["labels"]) == len(S["models"]) == len(S["forms"])
            assert set(S["labels"]) <= sub | {sf.MIXED}
    # every scored form has a tree code; every test pair is scored
    assert all(D["trees"][k] for k in D["score_forms"])
    for tid, T in D["tests"].items():
        assert len(T["pairs"]) == len(T["labels"]) == len(T["seen"]) == len(T["sources"])
        assert set(T["pairs"]) <= set(D["score_forms"])
    # the hold-out pairs are the three hold-out sources only
    assert set(D["tests"]["holdout"]["sources"]) == set(lc.HOLDOUT_ORDER)
    fits = sf.enumerate_fits(D, cfg)
    byid = {f["id"]: f for f in fits}
    for f in fits:
        if f["kind"] != "sub":
            continue
        parts = sf.sub_parts(D, f["subfield"], f["test"], cfg)
        if f["test"].startswith("loso-"):
            assert f["test"][5:] not in parts                     # P_f never sees the left-out source
        if f["test"].startswith("temporal"):
            for n, v in parts.items():
                S = D["sources"][n]
                ok = [j for j, lab in enumerate(S["labels"]) if lab == f["subfield"] and
                      (S["years"] is None or (S["years"][j] is not None and S["years"][j] < cfg["temporal_cutoff"]))]
                assert len(v) == sum(len(S["forms"][j]) for j in ok)
        if f.get("alias"):
            assert byid[f["alias"]]["test"] == "holdout"
            assert sf.sub_parts(D, f["subfield"], "holdout", cfg) == parts


@pytest.mark.skipif(not os.path.exists(DESIGN), reason="no committed design")
def test_committed_subfield_lists_are_sublists_of_the_pooled_models():
    """P_f's training models of subfield f are exactly the f-labelled models of the training sources."""
    cfg = _cfg()
    with lzma.open(DESIGN, "rt") as fh:
        D = json.load(fh)
    tot = Counter()
    for f in D["subfields"]:
        parts = sf.sub_parts(D, f, "holdout", cfg)
        tot.update({n: len(v) for n, v in parts.items()})
    for n, S in D["sources"].items():
        n_lab = sum(len(ks) for ks, lab in zip(S["forms"], S["labels"]) if lab != sf.MIXED)
        assert tot[n] == n_lab


# ------------------------------------------------------------------ toy design
FORMS = ["c0*x1", "c0*x1/(c1 + x1)", "c0*exp(c1*x1)", "c0*x1**c1", "c0*log(x1)", "c0/(c1 + x1)", "sqrt(x1)"]
TREES = {"c0*x1": "* a x", "c0*x1/(c1 + x1)": "* a / x + a x", "c0*exp(c1*x1)": "* a exp * a x",
         "c0*x1**c1": "* a pow x a", "c0*log(x1)": "* a log x", "c0/(c1 + x1)": "/ a + a x", "sqrt(x1)": "sqrt x"}


def _toy_cfg():
    return {"subfields": ["x", "y"], "names": {"x": "x field", "y": "y field"},
            "labels": {"a": {"label": "x", "why": "toy"},
                       "b": {"by": "id_prefix", "default": "mixed", "map": {"p::": "y", "q::": "x"}, "why": "toy"},
                       "c": {"label": "y", "why": "toy"}, "h": {"label": "y", "why": "toy"}},
            "pooled_runs": {"loso": "loso_{source}_{weighting}", "holdout": "holdout_{weighting}",
                            "temporal": "temporal_{cutoff}_{weighting}"},
            "temporal_cutoff": 2010, "priors": ["hpy2"], "weightings": ["equal", "pooled"],
            "replicates": {"r0": {"seed": 0, "shuffle": False, "weightings": ["equal", "pooled"],
                                  "tests": ["loso", "holdout", "temporal"]},
                           "r1": {"seed": 1, "shuffle": True, "weightings": ["equal"], "tests": ["loso", "holdout"]}},
            "min_sources": 1, "sweeps": 2, "keep": 1, "jobs": 2,
            "cost": {"overhead": 1, "hpy2": 0.001}, "mem_mb": {"hpy2": 100}, "variants": {"hpy2": {"n": 2}}}


def _toy_lc_design():
    i = {s: k for k, s in enumerate(FORMS)}
    return {"support": FORMS, "undated_sources": ["b"], "folds": [],
            "sources": {
                "a": {"models": [f"a{j}" for j in range(4)], "forms": [[0, 1], [1], [2], [0]],
                      "years": [2000, 2005, 2012, 2015]},
                "b": {"models": ["p::m1", "q::m2", "r::m3"], "forms": [[3], [1, 4], [5]], "years": None},
                "c": {"models": ["c0", "c1", "c2"], "forms": [[5], [6, 0], [3]], "years": [2001, 2011, 2003]}},
            "holdouts": {"h": {"models": ["h0", "h1"], "forms": [[i["c0*x1/(c1 + x1)"]], [i["sqrt(x1)"], 3]]}}}


def _parts(L, left=(), cutoff=None):
    parts = {}
    for n, S in L["sources"].items():
        if n in left:
            continue
        keep = [j for j in range(len(S["models"]))
                if cutoff is None or S["years"] is None or (S["years"][j] is not None and S["years"][j] < cutoff)]
        parts[n] = [k for j in keep for k in S["forms"][j]]
    return parts


def _extract(L, parts, w, test, test_labels):
    keys, labels = lc.weight(parts, w)
    names = sorted(set(labels))
    return {"support": L["support"], "trees": [TREES[s] for s in L["support"]], "train": keys,
            "train_labels": [names.index(s) for s in labels], "label_names": names, "test": test,
            "test_labels": test_labels, "test_source": "t"}


@pytest.fixture
def toy(tmp_path):
    cfg = _toy_cfg()
    L = _toy_lc_design()
    ext = {}
    for w in cfg["weightings"]:
        for s in L["sources"]:
            test = [k for ks in L["sources"][s]["forms"] for k in ks]
            ext[f"loso_{s}_{w}"] = _extract(L, _parts(L, left=[s]), w, test, None)
        ht = [k for ks in L["holdouts"]["h"]["forms"] for k in ks]
        ext[f"holdout_{w}"] = _extract(L, _parts(L), w, ht, ["h"] * len(ht))
        tk, tl = lc.test_set(L, {"test": "temporal"}, {"temporal_cutoff": 2010})
        ext[f"temporal_2010_{w}"] = _extract(L, _parts(L, cutoff=2010), w, tk, tl)
    meta = {"domain": {}, "task_view": {}, "package": {}}
    D = sf.build_design(L, ext, cfg, meta)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for r, I in ext.items():
        with lzma.open(inputs / f"{r}.json.xz", "wt") as fh:
            json.dump(I, fh)
    dpath = tmp_path / "design.json.xz"
    with lzma.open(dpath, "wt") as fh:
        json.dump(D, fh)
    return D, cfg, ext, str(inputs), str(dpath), tmp_path


def test_toy_design_labels_and_tests(toy):
    D, cfg, ext, *_ = toy
    assert D["sources"]["b"]["labels"] == ["y", "x", sf.MIXED]
    T = D["tests"]["loso-b"]
    assert T["labels"] == ["y", "x", "x", sf.MIXED]
    assert D["tests"]["holdout"]["labels"] == ["y"] * 3
    # temporal: models of a and c from 2010 on (b is undated, trained on, never tested)
    assert set(D["tests"]["temporal2010"]["sources"]) == {"a", "c"}


def test_toy_fits_aliases_and_training_lists(toy):
    D, cfg, ext, *_ = toy
    fits = {f["id"]: f for f in sf.enumerate_fits(D, cfg)}
    # source c has no x models: its x fit is the hold-out x fit
    assert fits["sub-x_loso-c_equal_r0"]["alias"] == "sub-x_holdout_equal_r0"
    assert fits["sub-y_loso-c_equal_r0"]["alias"] is None
    keys, labels = sf.training_list(D, fits["sub-y_holdout_pooled_r0"], cfg)
    assert keys == ["c0*x1**c1", "c0/(c1 + x1)", "sqrt(x1)", "c0*x1", "c0*x1**c1"]     # b's p:: model, then c's
    assert labels == ["b", "c", "c", "c", "c"]
    keys, labels = sf.training_list(D, fits["sub-y_holdout_equal_r0"], cfg)
    assert Counter(labels) == {"b": 4, "c": 4}            # equal weighting replicates b to the size of c
    k0 = sf.training_list(D, fits["sub-y_holdout_equal_r0"], cfg)[0]
    k1 = sf.training_list(D, fits["sub-y_holdout_equal_r1"], cfg)[0]
    assert Counter(k0) == Counter(k1) and sf.training_list(D, fits["sub-y_holdout_equal_r1"], cfg)[0] == k1
    # pooled fits train on the committed list exactly
    I = ext["loso_a_equal"]
    kp, lp = sf.training_list(D, fits["pool_loso-a_equal_r0"], cfg, I)
    assert kp == [I["support"][i] for i in I["train"]]
    # temporal subfield fits keep pre-cutoff and undated models only
    parts = sf.sub_parts(D, "x", "temporal2010", cfg)
    sup = D["support"]
    assert {n: [sup[k] for k in v] for n, v in parts.items()} == {
        "a": ["c0*x1", "c0*x1/(c1 + x1)", "c0*x1/(c1 + x1)"], "b": ["c0*x1/(c1 + x1)", "c0*log(x1)"]}


def test_mix_is_a_proper_convex_combination():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(10))
    q = rng.dirichlet(np.ones(10))
    for w in (0.0, 0.3, 1.0):
        m = sf.mix(np.log(p), np.log(q), w)
        assert math.isclose(np.exp(m).sum(), 1.0, rel_tol=1e-12)
        assert np.allclose(np.exp(m), w * p + (1 - w) * q)
    assert np.allclose(sf.mix(np.array([np.nan]), np.log([0.5]), 0.5), np.log(0.25))   # unscorable P_f = 0


def _group(name, labels, lp, lsub, seen=None):
    return sf.Group(name, labels, seen if seen is not None else [True] * len(labels), lp, lsub)


def test_selection_prefers_an_informative_subfield_prior_and_is_nested():
    grid = blend.w_grid()
    G = []
    for j in range(4):
        lab = ["x"] * 5 + ["y"] * 5
        lp = np.full(10, -5.0)
        good = np.full(10, -3.0)           # the right subfield prior is better on every pair
        bad = np.full(10, -9.0)
        lx = np.where(np.array(lab) == "x", good, bad)
        ly = np.where(np.array(lab) == "y", good, bad)
        G.append(_group(f"s{j}", lab, lp, {"x": lx, "y": ly}))
    sel = sf.Selector(G, ["x", "y"], grid, 2)
    W = sel.select()
    assert W["w"] == 1.0 and W["w_f"] == {"x": 1.0, "y": 1.0}
    assert W["w_wrong"] == 0.0                 # wrong labels only hurt: w re-chosen goes to 0
    m = sf.group_metrics(G[0], ["x", "y"], sel.select(exclude="s0"))
    assert math.isclose(m["cond"]["all"], -3.0) and math.isclose(m["pooled"]["all"], -5.0)
    assert math.isclose(m["wrong"]["all"], -9.0) and math.isclose(m["wrong_rechosen"]["all"], -5.0)


def test_selection_falls_back_to_shared_w_with_too_few_sources():
    grid = blend.w_grid()
    G = [_group("s0", ["x", "x"], np.array([-5.0, -5.0]), {"x": np.array([-4.0, -4.0])}),
         _group("s1", ["y", "y"], np.array([-5.0, -5.0]), {"y": np.array([-6.0, -6.0])})]
    W = sf.Selector(G, ["x", "y"], grid, 2).select()
    assert W["w_f"] == {"x": None, "y": None}
    assert W["w_f_used"] == {"x": W["w"], "y": W["w"]}
    # nested: leaving s0 out leaves only s1, where P_f is worse, so w = 0
    assert sf.Selector(G, ["x", "y"], grid, 2).select(exclude="s0")["w"] == 0.0


def test_mixed_pairs_are_scored_by_the_pooled_prior():
    g = _group("s", ["x", sf.MIXED], np.array([-5.0, -7.0]), {"x": np.array([-1.0, -1.0])})
    v = g.cond({"x": 0.5})
    assert math.isclose(v[1], -7.0) and math.isclose(v[0], np.logaddexp(np.log(0.5) - 1, np.log(0.5) - 5))
    assert math.isclose(g.wrong(0.5, ["x"])[0], -5.0)      # no other subfield prior: P_pooled


def test_summarise_equal_and_pooled_means():
    rows = {"a": {"n": 1, "n_seen": 1, "n_novel": 0, "pooled": {"all": -1.0, "seen": -1.0, "novel": None}},
            "b": {"n": 3, "n_seen": 2, "n_novel": 1, "pooled": {"all": -3.0, "seen": -2.0, "novel": -5.0}}}
    s = sf.summarise(rows)["pooled"]
    assert math.isclose(s["all_equal"], -2.0) and math.isclose(s["all_pooled"], -2.5)
    assert math.isclose(s["novel_equal"], -5.0)


def test_plan_jobs_assigns_every_real_fit_once(toy):
    D, cfg, *_ = toy
    plan = sf.plan_jobs(D, cfg, 2)
    t = [x for j in plan for x in j["targets"]]
    assert len(t) == len(set(t)) == len(sf.real_fits(D, cfg)) * len(cfg["priors"])


def test_score_and_report_end_to_end(toy):
    """A real (tiny) hpy2 fit is proper and scores every form; the report runs on a full set of score files."""
    D, cfg, ext, inputs, dpath, tmp = toy
    steps = _mod("subfield_steps")
    cj = json.dumps(cfg)
    root = tmp / "scores"
    for fit in sf.real_fits(D, cfg):
        steps.score(dpath, inputs, sf.score_path(fit["id"], "hpy2", str(root)), fit["id"], "hpy2", cj)
    z = np.load(sf.score_path("sub-y_holdout_equal_r0", "hpy2", str(root)))
    assert np.isfinite(z["logp"]).all() and len(z["logp"]) == len(D["score_forms"])
    diag = json.loads(str(z["diag"]))
    assert all(abs(t["p_finite"] - 1) < 1e-6 for t in diag["termination"])
    with pytest.raises(ValueError):
        steps.score(dpath, inputs, str(tmp / "x.npz"), "sub-x_loso-c_equal_r0", "hpy2", cj)   # an alias
    (tmp / "RUN_ID").write_text("123\n")
    rep = _mod("subfield_report")
    md, js = str(tmp / "subfield.md"), str(tmp / "subfield.json")
    rep.report(dpath, md, js, cj, str(tmp / "RUN_ID"), str(root))
    text = open(md).read()
    assert "Verdict" in text and "## Checks" in text and "Missing score files" not in text
    J = json.load(open(js))
    r = J["results"]["r0/equal/hpy2"]
    # at w = 0 the conditioned prior is the pooled prior; the nested LOSO rows cover every source
    assert set(r["loso"]["rows"]) == set(D["sources"])
    assert r["holdout"]["summary"]["pooled"]["all_pooled"] is not None

"""Learning curves of the tree priors: is novel-form performance limited by
the amount of training data?

Every prior is retrained on subsets of the training data and scored on a
fixed test set. Two axes:

  fraction  a fraction f of the models of every training source, subsampled
            within each source (nested: for one replicate, the models kept at
            f are a subset of those kept at any larger f);
  sources   k of the twelve training sources left out (all their models),
            the rest kept whole (nested in k for one replicate).

Tests (``tests`` in the config section ``learncurve``):

  holdout   the hold-out sources (``grammar_compare.HOLDOUT_SOURCES``);
  loso      leave one source out: train on (a subsample of) the other
            sources, test on every model-form pair of the left-out source;
  temporal  train on (a subsample of) the models dated before the cutoff
            (plus the undated sources, as ``hsr.temporal``), test on the
            models dated from the cutoff on.

Seen / novel is reported two ways: relative to the subsample's own training
set (``sub``) and relative to the full training set of the same test
(``full``: fraction 1 and no source left out), so that the ``full`` novel set
is the same for every point of a curve.

The design (``build_design``) holds the generalised forms of every model of
every source as indices into one support; it is built locally (it needs the
generalised map and the model dates) and committed. Everything else
(``enumerate_fits``, ``training_set``, ``test_set``) is a pure function of
the design and the config, so the GitHub Actions jobs rebuild each fit's
training set from the committed design. This module imports only numpy and
the standard library at module level (the scoring runs in the fnprior
environment).
"""
from __future__ import annotations

import json
import math
import random
import zlib

SOURCE_ORDER = ("biomodels", "sabiork", "cellml", "curvelib", "biocat", "biomodels_nc", "thermal", "ecocurves",
                "modeldb", "nlmixr2lib", "allodb", "jws")      # = grammar_compare.SOURCES
HOLDOUT_ORDER = ("rnls", "ratelaws", "ecocat2")                  # = grammar_compare.HOLDOUT_SOURCES


# ----------------------------------------------------------------- design
def build_design(gen_map: dict, dates: dict, sources: dict | None = None, holdouts: dict | None = None,
                 candidates: str | None = None) -> dict:
    """Committed design: support, and for every training and hold-out source
    its models (corpus order; models without a parseable form left out), each
    model's distinct generalised forms (support indices) and, for dated
    sources, the model's year (None if undated)."""
    from . import grammar_compare as gc
    from .temporal import model_items
    sources = sources or gc.SOURCES
    holdouts = holdouts or gc.HOLDOUT_SOURCES
    candidates = candidates or gc.CANDIDATES
    if set(sources) & set(holdouts):
        raise ValueError("hold-out sources also in training")
    undated = set(dates.get("undated_sources", []))
    per = {n: model_items(p, gen_map) for n, p in sources.items()}
    hper = {n: model_items(p, gen_map) for n, p in holdouts.items()}
    with open(candidates) as fh:
        cand = json.load(fh)["keys"]
    support = sorted({gen_map.get(c, c) for c in cand} - {None}
                     | {k for d in list(per.values()) + list(hper.values()) for ks in d.values() for k in ks})
    idx = {k: i for i, k in enumerate(support)}
    out = {"support": support, "sources": {}, "holdouts": {}, "undated_sources": sorted(undated),
           "folds": []}           # "folds": [] so that hpyv_trees.py codes the support of a design
    for n, d in per.items():
        if n not in undated and n not in dates["years"]:
            raise ValueError(f"no dates for source {n} (and not declared undated)")
        ys = None if n in undated else dates["years"][n]
        out["sources"][n] = {"models": list(d), "forms": [[idx[k] for k in ks] for ks in d.values()],
                             "years": None if ys is None else [ys.get(m) for m in d]}
    for n, d in hper.items():
        out["holdouts"][n] = {"models": list(d), "forms": [[idx[k] for k in ks] for ks in d.values()]}
    return out


# ------------------------------------------------------------------- fits
def _pct(f):
    return f"{int(round(100 * f)):03d}"


def enumerate_fits(cfg: dict, sources=None) -> list:
    """Every fit of the experiment (config section ``learncurve``; training
    sources: ``sources``, else cfg ``sources``, else SOURCE_ORDER)."""
    sources = list(sources or cfg.get("sources") or SOURCE_ORDER)
    fr, reps = cfg["fractions"], cfg["reps"]
    tests = cfg["tests"]
    fits = []

    def add(test, w, f, r, left_out=(), loso=None, k=None, fid=None):
        fits.append({"id": fid, "test": test, "weighting": w, "fraction": float(f), "rep": int(r),
                     "left_out": sorted(left_out), "loso": loso, "k": k})

    for w in tests.get("holdout", []):
        for f in fr:
            for r in range(reps):
                add("holdout", w, f, r, fid=f"holdout_{w}_f{_pct(f)}_r{r}")
    for w in tests.get("temporal", []):
        y = cfg["temporal_cutoff"]
        for f in fr:
            for r in range(reps):
                add("temporal", w, f, r, fid=f"temporal{y}_{w}_f{_pct(f)}_r{r}")
    loso_src = cfg.get("loso_sources") or sources
    for w in tests.get("loso", []):
        for s in loso_src:
            for f in fr:
                for r in range(reps):
                    add("loso", w, f, r, left_out=[s], loso=s, fid=f"loso-{s}_{w}_f{_pct(f)}_r{r}")
    sk = cfg.get("sources_axis") or {}
    for w in sk.get("weightings", []):
        for k in sk["k"]:
            if k == 0:
                continue          # the k = 0 point is the fraction-1 hold-out fit
            for r in range(reps):
                add("holdout", w, 1.0, r, left_out=sources_left_out(cfg["seed"], r, k, sources), k=k,
                    fid=f"holdout_{w}_k{k:02d}_r{r}")
    ids = [f["id"] for f in fits]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate fit ids")
    return fits


def sources_left_out(seed, rep, k, sources=SOURCE_ORDER):
    """The k sources left out in replicate rep (the first k of one permutation per replicate: nested in k)."""
    perm = random.Random(1_000_003 * int(seed) + int(rep)).sample(range(len(sources)), len(sources))
    return sorted(sources[i] for i in perm[:k])


def _perm(seed, rep, name, n):
    import numpy as np
    return np.random.default_rng([int(seed), int(rep), zlib.crc32(name.encode())]).permutation(n)


def subsample(pool, n_models, f, seed, rep, name):
    """Models kept (corpus positions, sorted) from ``pool`` (corpus positions
    of the eligible models of one source of n_models models): the first
    max(1, round(f |pool|)) of the pool in the order of one permutation per
    (replicate, source), so subsamples are nested in f. f = 1 keeps all."""
    import numpy as np
    pool = list(pool)
    if f >= 1 or not pool:
        return sorted(pool)
    rank = np.empty(n_models, int)
    rank[_perm(seed, rep, name, n_models)] = np.arange(n_models)
    m = max(1, int(round(f * len(pool))))
    return sorted(sorted(pool, key=lambda i: rank[i])[:m])


def _eligible(design, name, fit, cutoff):
    """Corpus positions of the models of one source that may be trained on in this fit."""
    S = design["sources"][name]
    n = len(S["models"])
    if fit["test"] != "temporal" or S["years"] is None:
        return list(range(n))
    return [i for i, y in enumerate(S["years"]) if y is not None and y < cutoff]


def weight(parts: dict, weighting: str):
    """grammar_compare.weight_sources with the source label of every entry (as hsr.temporal.weight_labelled)."""
    parts = {n: v for n, v in parts.items() if v}
    if weighting == "equal":
        big = max(len(v) for v in parts.values())
        reps = {n: max(1, round(big / len(v))) for n, v in parts.items()}
    elif weighting == "pooled":
        reps = {n: 1 for n in parts}
    else:
        raise ValueError(weighting)
    keys, labels = [], []
    for n, v in parts.items():
        keys += v * reps[n]
        labels += [n] * (len(v) * reps[n])
    return keys, labels


def training_parts(design, fit, cfg) -> dict:
    """{source: training forms (support indices, model-form pairs, corpus order)} of one fit, before weighting."""
    cutoff = cfg.get("temporal_cutoff")
    parts = {}
    for name in design["sources"]:
        if name in fit["left_out"]:
            continue
        S = design["sources"][name]
        keep = subsample(_eligible(design, name, fit, cutoff), len(S["models"]), fit["fraction"], cfg["seed"],
                         fit["rep"], name)
        parts[name] = [k for i in keep for k in S["forms"][i]]
    return parts


def training_set(design, fit, cfg):
    """(support indices, source labels) of one fit's training list, weighted."""
    return weight(training_parts(design, fit, cfg), fit["weighting"])


def full_fit(fit):
    """The fit whose training set defines 'full' seen/novel: fraction 1, the test's own left-out source only."""
    return {**fit, "fraction": 1.0, "rep": 0, "left_out": [fit["loso"]] if fit["loso"] else [], "k": None}


def test_set(design, fit, cfg):
    """(support indices, test-source labels) of one fit's test pairs."""
    keys, labels = [], []
    if fit["test"] == "holdout":
        for n, H in design["holdouts"].items():
            for ks in H["forms"]:
                keys += ks
                labels += [n] * len(ks)
    elif fit["test"] == "loso":
        for ks in design["sources"][fit["loso"]]["forms"]:
            keys += ks
            labels += [fit["loso"]] * len(ks)
    elif fit["test"] == "temporal":
        cutoff = cfg["temporal_cutoff"]
        for n, S in design["sources"].items():
            if S["years"] is None:
                continue
            for ks, y in zip(S["forms"], S["years"]):
                if y is not None and y >= cutoff:
                    keys += ks
                    labels += [n] * len(ks)
    else:
        raise ValueError(fit["test"])
    return keys, labels


def fit_size(design, fit, cfg):
    """(training models, training pairs before weighting, training list length after weighting)."""
    cutoff = cfg.get("temporal_cutoff")
    nm = 0
    for name in design["sources"]:
        if name in fit["left_out"]:
            continue
        S = design["sources"][name]
        nm += len(subsample(_eligible(design, name, fit, cutoff), len(S["models"]), fit["fraction"],
                            cfg["seed"], fit["rep"], name))
    parts = training_parts(design, fit, cfg)
    return nm, sum(len(v) for v in parts.values()), len(weight(parts, fit["weighting"])[0])


# ---------------------------------------------------------------- shards
def plan_jobs(design, cfg, n_jobs=None) -> list:
    """Longest-processing-time assignment of every (fit, prior) score target
    to n_jobs Actions jobs, by estimated cost (cfg cost: seconds per training
    tree after weighting, per prior, plus a fixed overhead). Deterministic."""
    n_jobs = n_jobs or cfg["jobs"]
    items = []
    for fit in enumerate_fits(cfg):
        n = fit_size(design, fit, cfg)[2]
        for p in cfg["priors"]:
            items.append((cfg["cost"][p] * n + cfg["cost"]["overhead"], score_path(fit["id"], p)))
    items.sort(key=lambda t: (-t[0], t[1]))
    load = [0.0] * n_jobs
    jobs = [[] for _ in range(n_jobs)]
    for c, path in items:
        j = min(range(n_jobs), key=lambda i: (load[i], i))
        load[j] += c
        jobs[j].append(path)
    return [{"targets": sorted(t), "cost": l} for t, l in zip(jobs, load)]


def score_path(fit_id, prior, root="results/learncurve/scores"):
    return f"{root}/{fit_id}/{prior}.npz"


# ------------------------------------------------------------- metrics
def pair_metrics(logp: dict, test_keys, seen_sub: set, seen_full: set):
    """Mean raw log P over the test pairs: all, seen / novel relative to the
    subsample (sub) and to the full training set (full). logp: {support
    index: log P or nan}. Unscorable pairs (nan) are left out and counted."""
    import numpy as np
    v = np.array([logp.get(k, np.nan) for k in test_keys], float)
    ok = np.isfinite(v)
    ss = np.array([k in seen_sub for k in test_keys], bool)
    sf = np.array([k in seen_full for k in test_keys], bool)

    def m(mask):
        mask = mask & ok
        return (float(v[mask].mean()) if mask.any() else None), int(mask.sum())
    out = {}
    for name, mask in (("all", np.ones(len(v), bool)), ("seen_sub", ss), ("novel_sub", ~ss),
                       ("seen_full", sf), ("novel_full", ~sf)):
        out[name], out[f"n_{name}"] = m(mask)
    out["n_unscored"] = int((~ok).sum())
    return out


def mean_se(xs):
    import numpy as np
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return None, None, 0
    a = np.array(xs, float)
    return float(a.mean()), (float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else None), len(a)


def doubling_slope(y_hi, y_lo):
    """Paired difference (per replicate) between two points one doubling apart: mean and standard error."""
    d = [a - b for a, b in zip(y_hi, y_lo) if a is not None and b is not None]
    return mean_se(d)


def saturating_fit(x, y):
    """Least-squares fit of y = a + b x^(-c), c in [0.05, 5] (b of either
    sign: rising or falling to the asymptote a), to replicate points. Returns
    {a, b, c, gain_to_asymptote (a - yhat(max x)), gain_next_doubling
    (yhat(2 max x) - yhat(max x)), rss} or None. c is profiled on a grid and
    (a, b) solved by linear least squares at each c, so the fit is
    deterministic and needs no starting values."""
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    if len(np.unique(x)) < 3:
        return None
    best = None
    for c in np.exp(np.linspace(np.log(0.05), np.log(5.0), 400)):
        X = np.column_stack([np.ones_like(x), x ** (-c)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((X @ coef - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, coef, c)
    rss, (a, b), c = best
    xm = x.max()
    yh = lambda t: a + b * t ** (-c)                      # noqa: E731
    return {"a": float(a), "b": float(b), "c": float(c), "rss": rss,
            "gain_to_asymptote": float(a - yh(xm)), "gain_next_doubling": float(yh(2 * xm) - yh(xm))}


def verdict(slope, se, flat):
    """'rising' / 'falling' if the last-doubling change exceeds ``flat`` nats
    and two standard errors; otherwise 'flat'."""
    if slope is None:
        return "n/a"
    se = se or 0.0
    if slope > flat and slope > 2 * se:
        return "rising"
    if slope < -flat and slope < -2 * se:
        return "falling"
    return "flat"

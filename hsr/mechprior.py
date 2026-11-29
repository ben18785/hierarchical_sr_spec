"""Mechanism-derived prior component P_mech and its mixture with the literature prior.

Literature-trained priors give little mass to forms that simple mechanisms
produce but the literature rarely writes down (cubic and quartic enzyme
denominators, three or more exponentials, ratios of exp(c/T) terms). This
module builds a proper prior P_mech from large corpora of random mechanisms
(hsr.mechanisms) and evaluates the mixture

    P_lambda(f) = (1 - lambda) P_lit(f) + lambda P_mech(f),

which is proper whenever P_lit and P_mech are (both are distributions over
the one space of coded trees, docs/prior_models.tex; hsr.blend).

P_mech, two variants:
  A  a smoothed tree prior (hsr.pyp TreeHPY, variants hpy2 and hpy3_depth of
     config hpyv) trained only on the mechanism forms, the classes pooled with
     equal weight (each class's model-form pairs replicated to the size of the
     largest class, as in hsr.grammar_compare.weight_sources). The
     Pitman-Yor back-off gives mass to trees near the generated ones, and
     every tree keeps positive probability through the uniform top-level base.
  B  hpy2_src (the source-hierarchical prior) trained jointly on the
     literature sources of a run and one further source, "mechanisms" (the
     class-pooled mechanism forms, scaled to the size of the run's largest
     training source after weighting). It is refit per run, with a reference
     refit of hpy2_src without the mechanism source on exactly the same
     literature training list, so that the comparison is not confounded by
     Monte Carlo noise.

The literature runs (leave-one-source-out, hold-out sources, temporal splits)
were fitted earlier (workflow/Snakefile); ``extract_bundle`` stores what this
analysis needs from them (training counts, test pairs, novelty, tree codes and
the literature priors' log P of every test form) in one compact, committed
file, so that the fits here (GitHub Actions) need no corpus rebuild.
"""
from __future__ import annotations

import gzip
import json
import os
from collections import Counter

import numpy as np

from . import blend

LAMBDAS = (0.0, 0.01, 0.03, 0.1, 0.3, 0.5)


# ------------------------------------------------------------------ bundle
def _scores(run_dir, priors):
    """{prior: log P over the run's support} from fnprior.json and hpyv[t]_<v>.json."""
    out = {}
    for name in os.listdir(run_dir):
        if not (name == "fnprior.json" or name.startswith("hpyv_") or name.startswith("hpyvt_")):
            continue
        with open(os.path.join(run_dir, name)) as fh:
            d = json.load(fh)["logprior"]
        for p, per_fold in d.items():
            if p in priors:
                if len(per_fold) != 1:
                    raise ValueError(f"{run_dir}/{name}: expected one fold")
                out[p] = per_fold[0]
    missing = set(priors) - set(out)
    if missing:
        raise ValueError(f"{run_dir}: no scores for {sorted(missing)}")
    return out


def train_parts(F):
    """[(source, train keys)] of a run's single fold: from train_labels
    (temporal runs) or by splitting the training list by ``train_sizes`` and
    the source weighting (as hsr.grammar_compare.weight_sources builds it)."""
    fold = F["folds"][0]
    if "train_labels" in fold:
        parts = {}
        for k, s in zip(fold["train"], fold["train_labels"]):
            parts.setdefault(s, []).append(k)
        return list(parts.items())
    sizes = F["train_sizes"]
    test = F.get("test_corpus") or ""
    weighting = F.get("weighting") or ("equal" if "; equal)" in test else "pooled")
    big = max(sizes.values())
    out, pos, train = [], 0, fold["train"]
    for name, n in sizes.items():
        if not n:
            continue
        reps = max(1, round(big / n)) if weighting == "equal" else 1
        seg = train[pos:pos + n * reps]
        if len(seg) != n * reps or seg != seg[:n] * reps:
            raise ValueError("cannot split the training list by source")
        out.append((name, seg))
        pos += n * reps
    if pos != len(train):
        raise ValueError("training list longer than its sources")
    return out


def extract_run(F, scores, kind):
    """Compact record of one literature run (see extract_bundle). ``scores``:
    {prior: log P over F["support"]}."""
    fold = F["folds"][0]
    test = fold["test"]
    train = set(fold["train"])
    if kind == "temporal":
        novel = [bool(x) for x in fold["novel"]]
        labels = fold["test_sources"]
    else:
        novel = [k not in train for k in test]
        labels = fold.get("test_sources") or [F["test_corpus"].split(" ")[0]] * len(test)
    idx = {s: i for i, s in enumerate(F["support"])}
    keys = sorted(set(test))
    groups = Counter(zip(test, labels, novel))
    test_corpus = F.get("test_corpus") or ""
    rec = {"kind": kind, "weighting": F.get("weighting") or ("equal" if "; equal)" in test_corpus else "pooled"),
           "cutoff": F.get("cutoff"), "test_corpus": test_corpus,
           "train": {s: sorted(Counter(v).items()) for s, v in train_parts(F)},
           "test": [[k, lab, int(nv), c] for (k, lab, nv), c in sorted(groups.items())],
           "keys": keys,
           "lit": {p: [None if v[idx[k]] is None else round(float(v[idx[k]]), 6) for k in keys]
                   for p, v in scores.items()}}
    if kind == "loso":
        rec["source"] = test_corpus.split(" ")[0]
    return rec


def extract_bundle(runs, trees_files, priors, out):
    """runs: {name: (kind, run_dir)}; trees_files: hpyv_trees.py outputs
    covering every key of the runs. Writes a gzipped JSON with one shared key
    table (index -> key, tree prefix) and per run: training counts per source,
    test groups [key, label, novel, pairs], distinct test keys and the
    literature priors' raw log P of each."""
    trees = {}
    for p in trees_files:
        with open(p) as fh:
            for k, t in json.load(fh)["trees"].items():
                if k in trees and trees[k] != t:
                    raise ValueError(f"tree files disagree on {k}")
                trees[k] = t
    res = {}
    for name, (kind, d) in runs.items():
        with open(os.path.join(d, "folds.json")) as fh:
            F = json.load(fh)
        res[name] = extract_run(F, _scores(d, priors), kind)
    used = set()
    for r in res.values():
        used |= set(r["keys"])
        for v in r["train"].values():
            used |= {k for k, _ in v}
    missing = sorted(k for k in used if k not in trees)
    if missing:
        raise ValueError(f"{len(missing)} keys without a tree, e.g. {missing[:3]}")
    keys = sorted(used)
    ix = {k: i for i, k in enumerate(keys)}
    for r in res.values():
        r["train"] = {s: [[ix[k], c] for k, c in v] for s, v in r["train"].items()}
        r["test"] = [[ix[k], lab, nv, c] for k, lab, nv, c in r["test"]]
        r["keys"] = [ix[k] for k in r["keys"]]
    doc = {"priors": list(priors), "keys": keys, "trees": [trees[k] for k in keys], "runs": res}
    with gzip.open(out, "wt") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    return doc


def load_bundle(path):
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


# ------------------------------------------------------- mechanism corpora
def class_equal_counts(corpora):
    """{key: count} of the class-pooled mechanism forms with equal class
    weight: each class's model-form pairs replicated round(largest / size)
    times (hsr.grammar_compare.weight_sources, equal)."""
    sizes = {d["class"]: sum(d["freq"].values()) for d in corpora}
    big = max(sizes.values())
    out = Counter()
    for d in corpora:
        reps = max(1, round(big / sizes[d["class"]]))
        for k, v in d["freq"].items():
            out[k] += v * reps
    return out


def scale_counts(counts, total):
    """Counts rescaled to sum to about ``total`` (each kept form at least 1)."""
    s = sum(counts.values())
    return Counter({k: max(1, int(round(v * total / s))) for k, v in counts.items()})


def expand(counts):
    return [k for k, c in sorted(counts.items()) for _ in range(c)]


def run_train(bundle, run):
    """(keys, labels) of a literature run's training list, grouped by source
    and key (use ``shuffled`` before fitting)."""
    keys, labels = [], []
    for s in sorted(bundle["runs"][run]["train"]):
        for i, c in bundle["runs"][run]["train"][s]:
            keys += [bundle["keys"][i]] * c
            labels += [s] * c
    return keys, labels


def shuffled(keys, labels, seed=0):
    """The training list in a fixed random order. The Gibbs samplers seat
    customers in data order before their sweeps, and a list grouped by key
    gave systematically worse fits (hpy2_src refits on sorted lists scored
    0.5-2 nats per pair below the original fits, most on large trees; first
    mechprior run), so every training list is permuted with a fixed seed."""
    perm = np.random.default_rng(seed).permutation(len(keys))
    return [keys[i] for i in perm], [labels[i] for i in perm]


def largest_source(bundle, run):
    return max(sum(c for _, c in v) for v in bundle["runs"][run]["train"].values())


# --------------------------------------------------------------- mixtures
def mix(l_lit, l_mech, lam):
    """log((1 - lam) P_lit + lam P_mech) per form."""
    return blend.mix2(np.asarray(l_mech, float), np.asarray(l_lit, float), lam)


def mean(x):
    x = np.asarray(x, float)
    return float(np.mean(x)) if len(x) else None


def curve(l_lit, l_mech, w, masks, lambdas=LAMBDAS):
    """{subset: [weighted mean log P_lambda per pair for each lambda]}.
    ``w``: pairs per entry; ``masks``: {subset: bool array}."""
    out = {}
    for name, m in masks.items():
        if not m.any():
            out[name] = [None] * len(lambdas)
            continue
        out[name] = [float(np.average(mix(l_lit[m], l_mech[m], lam), weights=w[m])) for lam in lambdas]
    return out


def select_lambda(groups, grid=None):
    """lambda maximising the mean over groups (LOSO sources) of the mean log
    P_lambda per pair. ``groups``: {source: (l_lit, l_mech, pairs)}; pairs
    weight the entries within a source (each source counts equally). Grid:
    hsr.blend.w_grid (concave objective; the grid maximum is the optimum to
    within its spacing)."""
    grid = blend.w_grid() if grid is None else np.asarray(grid, float)

    def obj(lam):
        return float(np.mean([np.average(mix(a, b, lam), weights=w) for a, b, w in groups.values()]))
    vals = np.array([obj(x) for x in grid])
    i = int(np.nanargmax(vals))
    return float(grid[i]), float(vals[i]), obj

"""Subfield-conditioned priors: does telling the prior the user's subfield help?

A user fitting a model names a subfield f (e.g. "ecology") and gets

    P_cond(T | f) = w_f P_f(T) + (1 - w_f) P_pooled(T),

where P_pooled is a tree prior trained on every training source and P_f the
same prior class trained only on the models labelled f. Both components are
proper distributions over the one shared space of coded trees, so P_cond is
proper for every w_f in [0, 1] (hsr.blend). w is chosen by leave one source
out (LOSO): when source s is left out, P_f and P_pooled are both retrained
without s, and w is chosen on the other sources only (nested), so the score
of s never sees s.

Labels (config ``subfield.labels``) are per source, or per model from the
source's own metadata for mixed catalogues; models labelled ``mixed`` train
P_pooled only and are scored under P_pooled.

The design (``build_design``) is built locally and committed. P_pooled of
every test is retrained on the committed extract of the run it reproduces
(results/propprior/inputs), so its scores equal the committed ones; P_f is
trained on the models of f taken from the design, ordered and weighted as
the committed runs (sources in training-source order, models in corpus order,
``learncurve.weight``). Everything else is a pure function of the design and
the config. This module imports only numpy and the standard library at
module level.
"""
from __future__ import annotations

import csv
import json
import math
import os
import zlib

from . import learncurve as lc

MIXED = "mixed"
SOURCE_ORDER = lc.SOURCE_ORDER
HOLDOUT_ORDER = lc.HOLDOUT_ORDER


# ------------------------------------------------------------------ labels
def load_meta(sources_dir: str) -> dict:
    """Per-model metadata used by the labelling rules (hsr/data/sources)."""
    meta = {"domain": {}, "task_view": {}, "package": {}}
    p = os.path.join(sources_dir, "bio_catalogue.csv")
    if os.path.exists(p):
        with open(p) as fh:
            for r in csv.DictReader(fh, delimiter="|"):
                meta["domain"][r["id"]] = r["domain"]
    p = os.path.join(sources_dir, "rnls_packages.tsv")
    if os.path.exists(p):
        with open(p) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                meta["task_view"]["cran:" + r["package"]] = r["views"]
    p = os.path.join(sources_dir, "ecocurves_curves.csv")
    if os.path.exists(p):
        with open(p) as fh:
            for r in csv.DictReader(fh, delimiter="|"):
                meta["package"].setdefault(r["model"], set()).add(r["package"])
    return meta


def model_label(model: str, rule: dict, meta: dict) -> str:
    """Subfield of one model under one source's labelling rule."""
    fallback = rule.get("label", rule.get("default"))
    by = rule.get("by")
    mp = rule.get("map") or {}
    lab = None
    if by is None:
        lab = None
    elif by == "domain":
        lab = mp.get(meta["domain"].get(model))
    elif by == "task_view":
        views = [v.strip() for v in (meta["task_view"].get(model) or "").split(",") if v.strip()]
        labs = {mp.get(v) for v in views}
        lab = labs.pop() if len(labs) == 1 else (MIXED if len(labs) > 1 else None)
    elif by == "id_prefix":
        best = max((p for p in mp if model.startswith(p)), key=len, default=None)
        lab = mp.get(best)
    elif by == "package":
        pk = meta["package"].get(model) or set()
        labs = {mp.get(p) for p in pk}
        lab = labs.pop() if len(labs) == 1 else None
    else:
        raise ValueError(f"unknown labelling rule {by}")
    lab = lab if lab is not None else fallback
    if lab is None:
        raise ValueError(f"no label for model {model}")
    return lab


def label_models(models, rule, meta, subfields) -> list:
    labs = [model_label(m, rule, meta) for m in models]
    bad = sorted(set(labs) - set(subfields) - {MIXED})
    if bad:
        raise ValueError(f"labels {bad} not among the subfields {subfields}")
    return labs


# ------------------------------------------------------------------ design
def _expand(S, idx=None):
    """(form indices, labels, model positions) of every model-form pair of a design source (or a subset of models)."""
    keys, labs, pos = [], [], []
    for i, (ks, lab) in enumerate(zip(S["forms"], S["labels"])):
        if idx is not None and i not in idx:
            continue
        keys += ks
        labs += [lab] * len(ks)
        pos += [i] * len(ks)
    return keys, labs, pos


def _pair_labels(names, ext_strings, design, kind, cfg, cutoff=None):
    """Labels of an extract's test pairs (one test-source label per pair): a
    whole-labelled source takes its label; a per-model-labelled source's pairs
    must equal the design's expansion of that source (same strings, same
    order), whose model labels they then take."""
    sup = design["support"]
    out = [None] * len(ext_strings)
    by_src = {}
    for i, n in enumerate(names):
        by_src.setdefault(n, []).append(i)
    for n, ii in by_src.items():
        rule = cfg["labels"][n]
        S = design["sources"].get(n) or design["holdouts"][n]
        if "by" not in rule:
            for i in ii:
                out[i] = rule["label"]
            continue
        sel = None
        if kind == "temporal":
            sel = {j for j, y in enumerate(S.get("years") or []) if y is not None and y >= cutoff}
        keys, labs, _ = _expand(S, sel)
        if [sup[k] for k in keys] != [ext_strings[i] for i in ii]:
            raise ValueError(f"test pairs of {n} differ from the design: cannot label them per model")
        for i, lab in zip(ii, labs):
            out[i] = lab
    return out


def build_design(lc_design: dict, extracts: dict, cfg: dict, meta: dict) -> dict:
    """Committed design of the subfield experiment.

    lc_design: results/learncurve/design.json (per-model forms and years);
    extracts: {run name: propprior input} of every run in ``pooled_runs``.
    """
    subf = list(cfg["subfields"])
    sup0 = lc_design["support"]
    trees = {}
    for I in extracts.values():
        for s, t in zip(I["support"], I["trees"]):
            if s in trees and trees[s] != t:
                raise ValueError(f"tree codes differ between extracts for {s}")
            trees.setdefault(s, t)
    need = set()
    for S in list(lc_design["sources"].values()) + list(lc_design["holdouts"].values()):
        for ks in S["forms"]:
            need |= {sup0[k] for k in ks}
    for I in extracts.values():
        need |= {I["support"][i] for i in I["test"]}
    missing = sorted(need - set(trees))
    if missing:
        raise ValueError(f"{len(missing)} forms without a tree code in the extracts")
    support = sorted(need)
    ix = {s: i for i, s in enumerate(support)}
    D = {"support": support, "trees": [trees[s] for s in support], "subfields": subf,
         "undated_sources": list(lc_design["undated_sources"]), "sources": {}, "holdouts": {}, "tests": {},
         "pooled_runs": {}}
    for grp in ("sources", "holdouts"):
        for n, S in lc_design[grp].items():
            labs = label_models(S["models"], cfg["labels"][n], meta, subf)
            D[grp][n] = {"models": S["models"], "forms": [[ix[sup0[k]] for k in ks] for ks in S["forms"]],
                         "labels": labs}
            if grp == "sources":
                D[grp][n]["years"] = S["years"]
    cutoff = cfg["temporal_cutoff"]
    for w in cfg["weightings"]:
        for tid, run in test_runs(cfg, w, list(lc_design["sources"])).items():
            I = extracts[run]
            sizes = {nm: 0 for nm in I["label_names"]}
            for j in I["train_labels"]:
                sizes[I["label_names"][j]] += 1
            D["pooled_runs"][f"{tid}_{w}"] = {"run": run, "n_train": len(I["train"]), "train_blocks": sizes}
            strs = [I["support"][i] for i in I["test"]]
            if tid == "holdout":
                keep = [i for i, n in enumerate(I["test_labels"]) if n in lc_design["holdouts"]]
                names = [I["test_labels"][i] for i in keep]
                kind = "holdout"
            elif tid.startswith("loso-"):
                keep = list(range(len(strs)))
                names = [tid[5:]] * len(strs)
                kind = "loso"
            else:
                keep = list(range(len(strs)))
                names = list(I["test_labels"])
                kind = "temporal"
            strs = [strs[i] for i in keep]
            train = {I["support"][i] for i in I["train"]}
            T = {"pairs": [ix[s] for s in strs], "sources": names, "seen": [s in train for s in strs]}
            if tid in D["tests"]:          # the other weighting: same test pairs and the same seen set
                if any(D["tests"][tid][k] != T[k] for k in T):
                    raise ValueError(f"test {tid} differs between weightings")
                continue
            T["labels"] = _pair_labels(names, strs, D, kind, cfg, cutoff)
            D["tests"][tid] = T
    D["score_forms"] = sorted({k for T in D["tests"].values() for k in T["pairs"]})
    return D


def test_runs(cfg, weighting, sources=SOURCE_ORDER):
    """{test id: committed run name} of one training weighting."""
    pr = cfg["pooled_runs"]
    out = {"holdout": pr["holdout"].format(weighting=weighting)}
    out[f"temporal{cfg['temporal_cutoff']}"] = pr["temporal"].format(cutoff=cfg["temporal_cutoff"],
                                                                      weighting=weighting)
    for s in sources:
        out[f"loso-{s}"] = pr["loso"].format(source=s, weighting=weighting)
    return out


# -------------------------------------------------------------------- fits
def _test_ids(kind, D, cfg):
    if kind == "holdout":
        return ["holdout"]
    if kind == "temporal":
        return [f"temporal{cfg['temporal_cutoff']}"]
    if kind == "loso":
        return [f"loso-{s}" for s in D["sources"]]
    raise ValueError(kind)


def sub_parts(D, f, tid, cfg) -> dict:
    """{source: forms (design support indices, corpus order)} of the models of subfield f in one test's training set."""
    left = tid[5:] if tid.startswith("loso-") else None
    temporal = tid.startswith("temporal")
    cutoff = cfg["temporal_cutoff"]
    parts = {}
    for n, S in D["sources"].items():
        if n == left:
            continue
        keys = []
        for i, (ks, lab) in enumerate(zip(S["forms"], S["labels"])):
            if lab != f:
                continue
            if temporal and S["years"] is not None and (S["years"][i] is None or S["years"][i] >= cutoff):
                continue
            keys += ks
        parts[n] = keys
    return {n: v for n, v in parts.items() if v}


def fit_id(kind, tid, weighting, rep):
    return f"{kind}_{tid}_{weighting}_{rep}"


def enumerate_fits(D, cfg) -> list:
    """Every fit: P_pooled ('pool') and P_f ('sub-<f>') for every test, weighting and replicate.
    A P_f of a LOSO test whose left-out source has no models of f is the hold-out P_f (``alias``), if fitted."""
    fits = []
    for rep, R in cfg["replicates"].items():
        for w in R["weightings"]:
            tids = [t for kind in R["tests"] for t in _test_ids(kind, D, cfg)]
            for tid in tids:
                fits.append({"id": fit_id("pool", tid, w, rep), "kind": "pool", "test": tid, "weighting": w,
                             "rep": rep, "run": D["pooled_runs"][f"{tid}_{w}"]["run"], "subfield": None})
                for f in D["subfields"]:
                    parts = sub_parts(D, f, tid, cfg)
                    if not parts:
                        continue
                    alias = None
                    if tid.startswith("loso-") and "holdout" in tids and sub_parts(D, f, "holdout", cfg) == parts:
                        alias = fit_id(f"sub-{f}", "holdout", w, rep)
                    fits.append({"id": fit_id(f"sub-{f}", tid, w, rep), "kind": "sub", "test": tid, "weighting": w,
                                 "rep": rep, "subfield": f, "alias": alias})
    ids = [f["id"] for f in fits]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate fit ids")
    return fits


def real_fits(D, cfg):
    return [f for f in enumerate_fits(D, cfg) if not f.get("alias")]


def resolve(fits_by_id, fid):
    """The fit whose scores a fit id uses (follows an alias), or None if no such fit."""
    f = fits_by_id.get(fid)
    if f is None:
        return None
    return f.get("alias") or fid


def training_list(D, fit, cfg, extract=None):
    """(form strings, source labels) of one fit's training list, in training order.
    Pooled fits: the committed extract's list (``extract``); subfield fits: sub_parts
    weighted as the committed runs. Replicates with ``shuffle`` permute the list."""
    if fit["kind"] == "pool":
        if extract is None:
            raise ValueError("a pooled fit needs its committed extract")
        keys = [extract["support"][i] for i in extract["train"]]
        labels = [extract["label_names"][j] for j in extract["train_labels"]]
    else:
        parts = sub_parts(D, fit["subfield"], fit["test"], cfg)
        idx, labels = lc.weight(parts, fit["weighting"])
        keys = [D["support"][k] for k in idx]
    R = cfg["replicates"][fit["rep"]]
    if R.get("shuffle"):
        import numpy as np
        base = fit["id"].rsplit("_", 1)[0]
        perm = np.random.default_rng([int(R["seed"]), zlib.crc32(base.encode())]).permutation(len(keys))
        keys = [keys[i] for i in perm]
        labels = [labels[i] for i in perm]
    return keys, labels


def train_length(D, fit, cfg):
    if fit["kind"] == "pool":
        return D["pooled_runs"][f"{fit['test']}_{fit['weighting']}"]["n_train"]
    return len(lc.weight(sub_parts(D, fit["subfield"], fit["test"], cfg), fit["weighting"])[0])


def score_path(fid, prior, root="results/subfield/scores"):
    return f"{root}/{fid}/{prior}.npz"


def plan_jobs(D, cfg, n_jobs=None) -> list:
    """Longest-processing-time assignment of every (real fit, prior) score target to n_jobs jobs."""
    n_jobs = n_jobs or cfg["jobs"]
    items = []
    for fit in real_fits(D, cfg):
        n = train_length(D, fit, cfg)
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


# ------------------------------------------------------------------ scoring
def mix(l_sub, l_pool, w):
    """log(w P_f + (1 - w) P_pooled) per pair (nan in P_f counts as zero probability)."""
    import numpy as np
    a = np.where(np.isfinite(l_sub), l_sub, -np.inf)
    b = np.asarray(l_pool, float)
    if w <= 0:
        return b.copy()
    if w >= 1:
        return a.copy()
    with np.errstate(divide="ignore"):
        return np.logaddexp(math.log(w) + a, math.log1p(-w) + b)


class Group:
    """One test source's pairs under one (prior, weighting, replicate): log P_pooled and log P_g of every subfield g."""

    def __init__(self, name, labels, seen, l_pool, l_sub: dict):
        import numpy as np
        l_pool = np.asarray(l_pool, float)
        ok = np.isfinite(l_pool)
        self.name = name
        self.n_unscored = int((~ok).sum())
        self.labels = [lab for lab, o in zip(labels, ok) if o]
        self.seen = np.asarray(seen, bool)[ok]
        self.l_pool = l_pool[ok]
        self.l_sub = {g: np.asarray(v, float)[ok] for g, v in l_sub.items() if v is not None}
        self.lab = np.array(self.labels, object)

    def n(self):
        return len(self.l_pool)

    def has(self, f):
        return f in self.l_sub

    def cond(self, wmap):
        """log P_cond per pair: pairs of subfield f with a P_f mix at wmap[f]; others P_pooled."""
        import numpy as np
        out = self.l_pool.copy()
        for f, w in wmap.items():
            m = self.lab == f
            if m.any() and self.has(f):
                out[m] = mix(self.l_sub[f][m], self.l_pool[m], w)
        return out

    def wrong(self, w, subfields):
        """Mean over wrong subfields g != f (with a P_g) of log(w P_g + (1 - w) P_pooled), per pair;
        pairs without a label (mixed) or without any wrong P_g: P_pooled."""
        import numpy as np
        out = self.l_pool.copy()
        for f in subfields:
            m = self.lab == f
            if not m.any():
                continue
            alts = [g for g in subfields if g != f and self.has(g)]
            if alts:
                out[m] = np.mean([mix(self.l_sub[g][m], self.l_pool[m], w) for g in alts], axis=0)
        return out

    def masks(self):
        return {"all": None, "seen": self.seen, "novel": ~self.seen}


def _mean(v, m=None):
    import numpy as np
    v = v if m is None else v[m]
    return float(v.mean()) if len(v) else None


def curve(g, fn, grid, subset=None):
    """Mean per pair of fn(g, w) at every grid w (restricted to pairs labelled ``subset``); nan if no pairs."""
    import numpy as np
    m = None if subset is None else (g.lab == subset)
    if m is not None and not m.any():
        return np.full(len(grid), np.nan)
    out = np.empty(len(grid))
    for i, w in enumerate(grid):
        v = fn(g, w)
        out[i] = (v if m is None else v[m]).mean() if len(v) else np.nan
    return out


def pick(curves: dict, grid, names):
    """(w maximising the mean over the named groups (each counts equally) of their curves, the maximum).
    The objective is concave in w (a mean of logs of functions linear in w), so the grid maximum is global
    up to the grid spacing."""
    import numpy as np
    rows = [curves[n] for n in names if n in curves and np.isfinite(curves[n]).all()]
    if not rows:
        return None, None
    obj = np.mean(rows, axis=0)
    i = int(np.argmax(obj))
    return float(grid[i]), float(obj[i])


def shared_fn(subfields):
    return lambda g, w: g.cond({f: w for f in subfields})


def subfield_fn(f):
    return lambda g, w: g.cond({f: w})


def wrong_fn(subfields):
    return lambda g, w: g.wrong(w, subfields)


class Selector:
    """Weight selection on a set of LOSO groups. Curves are computed once; the
    nested choice for a left-out group drops that group's curve."""

    def __init__(self, groups, subfields, grid, min_sources):
        self.groups = {g.name: g for g in groups}
        self.subfields = list(subfields)
        self.grid = grid
        self.min_sources = min_sources
        self.c_shared = {g.name: curve(g, shared_fn(subfields), grid) for g in groups}
        self.c_wrong = {g.name: curve(g, wrong_fn(subfields), grid) for g in groups}
        self.c_sub = {f: {g.name: curve(g, subfield_fn(f), grid, subset=f) for g in groups if g.has(f)}
                      for f in subfields}

    def select(self, exclude=None):
        """Shared w, per-subfield w_f (the shared w when fewer than ``min_sources``
        groups have pairs of f and a P_f) and the wrong-label w, chosen without
        the group named ``exclude``."""
        import numpy as np
        names = [n for n in self.groups if n != exclude]
        w, obj = pick(self.c_shared, self.grid, names)
        wf = {}
        for f in self.subfields:
            nf = [n for n in names if n in self.c_sub[f] and np.isfinite(self.c_sub[f][n]).all()]
            wf[f] = pick(self.c_sub[f], self.grid, nf)[0] if len(nf) >= self.min_sources else None
        ww, _ = pick(self.c_wrong, self.grid, names)
        return {"w": w, "objective": obj, "w_f": wf, "w_wrong": ww,
                "w_f_used": {f: (v if v is not None else w) for f, v in wf.items()}}

    def shared_curve(self, names=None):
        import numpy as np
        names = list(self.groups) if names is None else names
        return np.mean([self.c_shared[n] for n in names], axis=0)


def select_weights(groups, subfields, grid, min_sources, exclude=None):
    return Selector(groups, subfields, grid, min_sources).select(exclude)


def group_metrics(g, subfields, wsel):
    """Per-pair means (all / seen / novel) of every variant for one group at the weights wsel."""
    sh = {f: wsel["w"] for f in subfields}
    variants = {
        "pooled": g.l_pool,
        "cond": g.cond(sh),
        "cond_wf": g.cond(wsel["w_f_used"]),
        "sub_only": g.cond({f: 1.0 for f in subfields}),
        "wrong": g.wrong(wsel["w"], subfields),
        "wrong_rechosen": g.wrong(wsel["w_wrong"], subfields),
    }
    out = {"n": g.n(), "n_unscored": g.n_unscored, "n_seen": int(g.seen.sum()), "n_novel": int((~g.seen).sum()),
           "n_labelled": int(sum(lab != MIXED for lab in g.labels)),
           "n_conditioned": int(sum(g.has(lab) for lab in g.labels if lab != MIXED)),
           "labels": {lab: int(sum(x == lab for x in g.labels)) for lab in sorted(set(g.labels))}}
    for name, v in variants.items():
        out[name] = {k: _mean(v, m) for k, m in g.masks().items()}
    return out


def summarise(rows: dict, weights=None):
    """Mean over groups (equal) and over pairs (pooled) of every variant and mask. rows: {name: group_metrics}."""
    import numpy as np
    out = {}
    names = list(rows)
    if not names:
        return out
    variants = [k for k in rows[names[0]] if isinstance(rows[names[0]][k], dict) and "all" in rows[names[0]][k]]
    nkey = {"all": "n", "seen": "n_seen", "novel": "n_novel"}
    for v in variants:
        out[v] = {}
        for m in ("all", "seen", "novel"):
            xs = [(rows[n][v][m], rows[n][nkey[m]]) for n in names if rows[n][v][m] is not None and rows[n][nkey[m]]]
            out[v][f"{m}_equal"] = float(np.mean([x for x, _ in xs])) if xs else None
            tot = sum(k for _, k in xs)
            out[v][f"{m}_pooled"] = float(sum(x * k for x, k in xs) / tot) if tot else None
    return out

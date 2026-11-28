"""Property-tilted priors (hsr.propprior): run inputs, forward samples, report.

    python propprior_steps.py input folds.json trees.json sources.json out.json.xz
    python propprior_steps.py sample input.json.xz variant.json out.json.gz sweeps keep n_samples phi_cfg.json
    python propprior_steps.py report out.md out.json spec.json

input   (local, hsr env; committed) everything the Actions jobs and the report
        need from one comparison run: the support keys and their tree codes, the
        training list (support indices, in order, with source labels), the test
        pairs (support indices, novel flags, test-source labels) and the test
        source the priors are evaluated at.
sample  (GitHub Actions, fnprior env) train one tree prior on the run's
        training forms exactly as hpyv_score.py / fnprior_score.py do, score
        every support form (raw log P(tree)), draw two independent sets of
        forward samples from the prior predictive at the test source (A: for
        fitting beta, B: for the reported log Z), and compute phi of every
        support form and every distinct sampled tree.
report  (local, hsr env) fit beta by leave-one-source-out, score the hold-out
        sources, mechanism classes and temporal hold-outs, rescore the
        look-alike test; writes propprior.md / propprior.json.
"""
import gzip
import json
import lzma
import os
import sys
import tempfile
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from hsr import propprior as pp  # noqa: E402
from hsr import treecode as tc  # noqa: E402


def _load(path):
    op = lzma.open if path.endswith(".xz") else gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return json.load(fh)


def _dump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    op = lzma.open if path.endswith(".xz") else gzip.open if path.endswith(".gz") else open
    with op(path, "wt") as fh:
        json.dump(obj, fh, separators=(",", ":"))


# ------------------------------------------------------------------- input
def labels_from_sizes(F, fold):
    """Source labels of a leave-one-source-out (or hold-out) training list
    rebuilt from the fold's train_sizes alone: the list is each source's forms
    (in train_sizes order) repeated reps times (hsr.grammar_compare.weight_sources).
    Used when sources.json comes from a later corpus build than the run; the
    block structure (every block a repetition of its first copy) is checked."""
    test = F.get("test_corpus") or ""
    weighting = "equal" if "; equal)" in test else "pooled"
    sizes = F["train_sizes"]
    big = max(sizes.values())
    reps = {n: (max(1, round(big / v)) if weighting == "equal" else 1) for n, v in sizes.items()}
    tr = fold["train"]
    if sum(v * reps[n] for n, v in sizes.items()) != len(tr):
        raise ValueError("train_sizes do not add up to the training list")
    labels, pos = [], 0
    for n, v in sizes.items():
        block = tr[pos:pos + v * reps[n]]
        if block != block[:v] * reps[n]:
            raise ValueError(f"block of {n} is not {reps[n]} copies of one list")
        labels += [n] * len(block)
        pos += len(block)
    return labels, test.split(" ")[0]


def make_input(folds_path, trees_path, sources_path, out):
    from hpyv_score import train_sources
    with open(folds_path) as fh:
        F = json.load(fh)
    with open(trees_path) as fh:
        T = json.load(fh)["trees"]
    with open(sources_path) as fh:
        sources = json.load(fh)
    if len(F["folds"]) != 1:
        raise ValueError("expected one fold")
    fold = F["folds"][0]
    support = F["support"]
    idx = {k: i for i, k in enumerate(support)}
    try:
        labels, test_src = train_sources(F, fold, sources)
    except ValueError:
        labels, test_src = labels_from_sizes(F, fold)
    names = sorted(set(labels))
    li = {n: i for i, n in enumerate(names)}
    missing = sorted(set(fold["train"]) - set(idx))
    if missing:
        raise ValueError(f"{len(missing)} training keys not in the support")
    if "novel" in fold:
        novel = [bool(x) for x in fold["novel"]]
    else:
        train = set(fold["train"])
        novel = [k not in train for k in fold["test"]]
    test_corpus = F.get("test_corpus") or ""
    weighting = F.get("weighting") or ("equal" if test_corpus.endswith("; equal)") else "pooled")
    d = {"support": support, "trees": [" ".join(T[k]) if T.get(k) else None for k in support],
         "train": [idx[k] for k in fold["train"]], "train_labels": [li[s] for s in labels], "label_names": names,
         "test_source": test_src, "test": [idx[k] for k in fold["test"]], "novel": novel,
         "test_labels": fold.get("test_sources"), "weighting": weighting, "cutoff": F.get("cutoff"),
         "test_corpus": test_corpus, "source": test_corpus.split(" ")[0]}
    _dump(d, out)
    print(f"{out}: {len(support)} support forms, {len(d['train'])} training forms, {len(d['test'])} test pairs, "
          f"test source {test_src}")


# ------------------------------------------------------------------ sample
def _from_code(s):
    return tc.from_prefix(s.split(" ")) if s else None


def make_samples(input_path, variant_path, out, sweeps, keep, n_samples, phi_cfg_path):
    from hpyv_calib import fnprior_dist
    from hpyv_score import SPEC_ARGS

    from hsr import treecheck
    from hsr.adaptor import TreeAdaptor
    from hsr.fnprior_tools import score, train
    from hsr.pyp import ContextSpec, TreeHPY
    sweeps, keep, n_samples = int(sweeps), int(keep), int(n_samples)
    I = _load(input_path)
    with open(variant_path) as fh:
        var = json.load(fh)
    with open(phi_cfg_path) as fh:
        phic = json.load(fh)
    name = var["name"]
    support = I["support"]
    trees = [_from_code(s) for s in I["trees"]]
    train_keys = [support[i] for i in I["train"]]
    labels = [I["label_names"][j] for j in I["train_labels"]]
    src = I["test_source"]
    t0 = time.time()
    if name.startswith("fnprior"):
        with tempfile.TemporaryDirectory() as tmp:
            kp = train(train_keys, name.endswith("_tuned"), 2, tmp, "pp")
            lp = score(kp, support)
        nd, _ = fnprior_dist(kp)
        dists = [nd]
    else:
        spec = ContextSpec(**{k: var[k] for k in SPEC_ARGS if k in var})
        pairs = [(trees[i], s) for i, s in zip(I["train"], labels) if trees[i] is not None]
        tr, srcs = [p[0] for p in pairs], [p[1] for p in pairs]
        if var.get("model", "hpy") == "adaptor":
            m = TreeAdaptor(spec, mode=var["mode"], seed=0).fit(tr, srcs, sweeps, keep)
            logp_s = lambda s, t: float(np.log(s.p_tree(tc.ROOT, src, t)))       # noqa: E731
            dists = [(lambda s: (lambda pos: s.node_dist(pos, src)))(s) for s in m.samples]
            keyf = lambda pos: (spec.key(pos, src), m.adapted(pos))               # noqa: E731
        else:
            m = TreeHPY(spec, seed=0).fit(tr, srcs, sweeps, keep)
            logp_s = lambda s, t: m.logp_sample(s, t, src)                         # noqa: E731
            dists = [m.cond_dist(s, src) for s in m.samples]
            keyf = lambda pos: spec.key(pos, src)                                  # noqa: E731
        lp = []
        for t in trees:
            if t is None:
                lp.append(None)
                continue
            v = np.array([logp_s(s, t) for s in m.samples])
            v = float(np.logaddexp.reduce(v) - np.log(len(v)))
            lp.append(v if np.isfinite(v) else None)
        # memoise each snapshot's node distribution by position key
        def memo(d):
            cache = {}

            def f(pos):
                k = keyf(pos)
                if k not in cache:
                    cache[k] = d(pos)
                return cache[k]
            return f
        dists = [memo(d) for d in dists]
    fit_s = time.time() - t0
    P = pp.PhiComputer(pp.PhiConfig.from_dict(phic))
    phi_support = [None if t is None else [round(float(v), 6) for v in P(t)] for t in trees]
    sets = {}
    t1 = time.time()
    for si, nm in enumerate(("A", "B")):
        rng = np.random.default_rng(1000 + si)
        cnt = Counter()
        for i in range(n_samples):
            t = treecheck.sample_tree(dists[i % len(dists)], rng, cap=P.cfg.max_nodes)
            cnt[pp.tree_key(t) if t is not None else ""] += 1
        keys = sorted(cnt)
        phi = [[0.0] * len(P.names) if k == "" else [round(float(v), 6) for v in P(_from_code(k))] for k in keys]
        sets[nm] = {"keys": keys, "counts": [cnt[k] for k in keys], "phi": phi, "n_none": cnt.get("", 0)}
    res = {"variant": var, "prior": name, "input": input_path, "test_source": src, "sweeps": sweeps, "keep": keep,
           "n_samples": n_samples, "phi_config": P.cfg.as_dict(), "props": list(P.names),
           "fit_seconds": fit_s, "sample_seconds": time.time() - t1, "logp_support": lp,
           "phi_support": phi_support, "samples": sets}
    _dump(res, out)
    print(f"{name} on {input_path}: fit {fit_s:.0f}s, samples {res['sample_seconds']:.0f}s, "
          f"distinct A {len(sets['A']['keys'])}, none A {sets['A']['n_none']}", flush=True)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "input":
        make_input(*args)
    elif cmd == "sample":
        make_samples(*args)
    elif cmd == "report":
        from propprior_report import report
        report(*args)
    else:
        raise SystemExit(f"unknown command {cmd}")

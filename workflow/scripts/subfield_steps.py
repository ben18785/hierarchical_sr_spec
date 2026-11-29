"""Snakemake entry points for the subfield-conditioned prior (hsr.subfield).

    python subfield_steps.py design lc_design.json inputs_dir sources_dir out.json.xz cfg_json   (hsr env; local)
    python subfield_steps.py targets design.json.xz config.yaml job n_jobs                     (any python + pyyaml)
    python subfield_steps.py score design.json.xz inputs_dir out.npz fit_id prior cfg_json     (fnprior env; Actions)
    python subfield_steps.py report design.json.xz out.md out.json cfg_json run_id scores_root  (hsr env; local)

cfg_json: the config section ``subfield`` plus ``variants`` (the hpyv variant
settings of the tree priors), as one JSON string.
"""
import json
import lzma
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from hsr import subfield as sf  # noqa: E402

SPEC_ARGS = ("n", "drop_L", "drop_R", "graph", "depth_cap", "source")


def _load(path):
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "rt") as fh:
        return json.load(fh)


def _dump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "wt") as fh:
        json.dump(obj, fh, separators=(",", ":"))


def _runs(cfg):
    return sorted({r for w in cfg["weightings"] for r in sf.test_runs(cfg, w).values()})


# ------------------------------------------------------------------ design
def design(lc_design_path, inputs_dir, sources_dir, out, cfg_json):
    cfg = json.loads(cfg_json)
    L = _load(lc_design_path)
    ext = {r: _load(os.path.join(inputs_dir, f"{r}.json.xz")) for r in _runs(cfg)}
    D = sf.build_design(L, ext, cfg, sf.load_meta(sources_dir))
    _dump(D, out)
    from collections import Counter
    for grp in ("sources", "holdouts"):
        for n, S in D[grp].items():
            c = Counter(lab for lab, ks in zip(S["labels"], S["forms"]) for _ in ks)
            print(f"{n}: {dict(c)}")
    print(f"{len(D['support'])} forms, {len(D['score_forms'])} scored, {len(sf.real_fits(D, cfg))} fits", flush=True)


def _cfg_from_yaml(path):
    import yaml
    with open(path) as fh:
        c = yaml.safe_load(fh)
    return {**c["subfield"], "variants": c["hpyv"]["variants"]}


def targets(design_path, config_path, job, n_jobs):
    D = _load(design_path)
    cfg = _cfg_from_yaml(config_path)
    print(" ".join(sf.plan_jobs(D, cfg, int(n_jobs))[int(job)]["targets"]))


# ------------------------------------------------------------------- score
def _peak_mb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if sys.platform.startswith("linux") else r / 2 ** 20


def score(design_path, inputs_dir, out, fid, prior, cfg_json):
    """Train one prior on one fit's training list (as propprior_steps.make_samples /
    hpyv_score.py: same calls, sampler seed of the replicate), score every scored form."""
    from hsr import treecheck
    from hsr import treecode as tc
    cfg = json.loads(cfg_json)
    D = _load(design_path)
    fits = {f["id"]: f for f in sf.enumerate_fits(D, cfg)}
    fit = fits[fid]
    if fit.get("alias"):
        raise ValueError(f"{fid} is an alias of {fit['alias']}")
    ext = _load(os.path.join(inputs_dir, f"{fit['run']}.json.xz")) if fit["kind"] == "pool" else None
    keys, labels = sf.training_list(D, fit, cfg, ext)
    trees = {s: t for s, t in zip(D["support"], D["trees"])}
    if ext is not None:
        trees.update({s: t for s, t in zip(ext["support"], ext["trees"]) if s not in trees})
    seed = int(cfg["replicates"][fit["rep"]]["seed"])
    sweeps, keep = int(cfg["sweeps"]), int(cfg["keep"])
    test = D["score_forms"]
    test_keys = [D["support"][k] for k in test]
    t0 = time.time()
    diag = {"fit": fit, "prior": prior, "seed": seed, "n_train": len(keys), "n_train_distinct": len(set(keys)),
            "n_test_forms": len(test)}
    src = "test"
    if prior.startswith("fnprior"):
        from hpyv_calib import fnprior_dist

        from hsr.fnprior_tools import score as fn_score
        from hsr.fnprior_tools import train as fn_train
        with tempfile.TemporaryDirectory() as tmp:
            kp = fn_train(keys, prior.endswith("_tuned"), 2, tmp, "sf")
            diag["fit_seconds"] = time.time() - t0
            lp = fn_score(kp, test_keys)
        nd, key = fnprior_dist(kp)
        diag["termination"] = [treecheck.termination(nd, key)]
    else:
        from hsr.adaptor import TreeAdaptor
        from hsr.pyp import ContextSpec, TreeHPY
        var = cfg["variants"][prior]
        spec = ContextSpec(**{k: var[k] for k in SPEC_ARGS if k in var})
        cache = {}

        def tr(s):
            if s not in cache:
                v = trees.get(s)
                cache[s] = tc.from_prefix(v.split(" ")) if v else None
            return cache[s]
        pairs = [(tr(k), s) for k, s in zip(keys, labels) if tr(k) is not None]
        diag["n_train_trees"] = len(pairs)
        trs, srcs = [p[0] for p in pairs], [p[1] for p in pairs]
        if var.get("model", "hpy") == "adaptor":
            m = TreeAdaptor(spec, mode=var["mode"], seed=seed).fit(trs, srcs, sweeps, keep)
            logp_s = lambda s, t: float(np.log(s.p_tree(tc.ROOT, src, t)))       # noqa: E731
            node_dist = lambda s: (lambda pos: s.node_dist(pos, src))             # noqa: E731
            key = lambda pos: (spec.key(pos, src), m.adapted(pos))                 # noqa: E731
        else:
            m = TreeHPY(spec, seed=seed).fit(trs, srcs, sweeps, keep)
            logp_s = lambda s, t: m.logp_sample(s, t, src)                        # noqa: E731
            node_dist = lambda s: m.cond_dist(s, src)                               # noqa: E731
            key = lambda pos: spec.key(pos, src)                                    # noqa: E731
        diag["fit_seconds"] = time.time() - t0
        snaps = m.samples
        lp = []
        for s in test_keys:
            t = tr(s)
            if t is None:
                lp.append(None)
                continue
            v = np.array([logp_s(sn, t) for sn in snaps])
            v = float(np.logaddexp.reduce(v) - np.log(len(v)))
            lp.append(v if np.isfinite(v) else None)
        # properness of the predictive: symbol distributions sum to one, P(finite tree)
        diag["termination"] = [treecheck.termination(node_dist(s), key) for s in (snaps[0], snaps[-1])]
    diag["seconds"] = time.time() - t0
    diag["peak_mb"] = _peak_mb()
    arr = np.array([np.nan if v is None else v for v in lp], float)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, idx=np.array(test, np.int64), logp=arr, diag=np.array(json.dumps(diag)))
    print(fid, prior, f"{len(keys)} training pairs, {diag['seconds']:.0f}s, {diag['peak_mb']:.0f} MB, "
          f"P(finite) {min(t['p_finite'] for t in diag['termination']):.6f}", flush=True)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "design":
        design(*args)
    elif cmd == "targets":
        targets(*args)
    elif cmd == "score":
        score(*args)
    elif cmd == "report":
        from subfield_report import report
        report(*args)
    else:
        raise SystemExit(f"unknown command {cmd}")

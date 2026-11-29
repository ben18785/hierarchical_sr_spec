"""Snakemake entry points for the mechanism-derived prior component
(workflow/rules/mechprior.smk; hsr.mechprior; hsr environment).

    python mechprior_steps.py bundle out.json.gz --trees t.json ... --runs name=kind:dir ... --priors p ...
    python mechprior_steps.py merge out.json shard.json ...
    python mechprior_steps.py keys out.json bundle.json.gz corpus.json ...
    python mechprior_steps.py trees_all out.json bundle.json.gz trees_mech.json
    python mechprior_steps.py folds out.json fit bundle.json.gz trees_all.json cfg.json corpus.json ...
        (also writes support.json, the scored keys in order, next to out.json)

Fit names (folds): A_<setting> (P_mech variant A: trained on the corpora of one
generator setting, scored on every key), B_<run> / Bref_<run> (variant B:
hpy2_src on the run's literature training list with / without the mechanism
source), lit_<mechtest run> (the literature priors trained on every training
source, scored on the mechanism-class test forms). Runs mechtest_<weighting>
are the mechanism-class tests: the training list of holdout_<weighting>, the
test forms of the test settings.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hsr import mechanisms  # noqa: E402
from hsr import mechprior as mp  # noqa: E402


def _opts(argv):
    pos, opts, key = [], {}, None
    for a in argv:
        if a.startswith("--"):
            key = a[2:]
            opts[key] = []
        elif key is None:
            pos.append(a)
        else:
            opts[key].append(a)
    return pos, opts


def bundle(out, *argv):
    _, o = _opts(argv)
    runs = {}
    for s in o["runs"]:
        name, rest = s.split("=", 1)
        kind, d = rest.split(":", 1)
        runs[name] = (kind, d)
    doc = mp.extract_bundle(runs, o["trees"], o["priors"], out)
    print(f"{len(doc['runs'])} runs, {len(doc['keys'])} keys", flush=True)


def merge(out, *shards):
    docs = []
    for p in shards:
        with open(p) as fh:
            docs.append(json.load(fh))
    with open(out, "w") as fh:
        json.dump(mechanisms.merge_summaries(docs), fh, indent=1)


def _corpora(paths):
    out = []
    for p in paths:
        with open(p) as fh:
            d = json.load(fh)
        d["setting"] = os.path.basename(p)[:-len(f"_{d['class']}.json")]
        out.append(d)
    return out


def keys(out, bundle_path, *corpora):
    """Mechanism keys not in the bundle, in the folds format hpyv_trees.py reads."""
    B = mp.load_bundle(bundle_path)
    known = set(B["keys"])
    new = sorted({k for d in _corpora(corpora) for k in d["freq"]} - known)
    with open(out, "w") as fh:
        json.dump({"support": new, "folds": []}, fh)
    print(f"{len(new)} mechanism keys to code", flush=True)


def trees_all(out, bundle_path, trees_mech):
    B = mp.load_bundle(bundle_path)
    trees = dict(zip(B["keys"], B["trees"]))
    with open(trees_mech) as fh:
        for k, t in json.load(fh)["trees"].items():
            if k in trees and trees[k] != t:
                raise ValueError(k)
            trees[k] = t
    with open(out, "w") as fh:
        json.dump({"trees": trees}, fh)


def mechtest_keys(cfg, corpora):
    return sorted({k for d in corpora if d["setting"] in cfg["test"] for k in d["freq"]})


def folds(out, fit, bundle_path, trees_path, cfg_path, *corpus_paths):
    B = mp.load_bundle(bundle_path)
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    with open(trees_path) as fh:
        trees = json.load(fh)["trees"]
    corpora = _corpora(corpus_paths)
    coded = lambda ks: [k for k in ks if trees.get(k) is not None]  # noqa: E731
    base = [d for d in corpora if d["setting"] == cfg["train"]]
    if fit.startswith("A_"):
        setting = fit[2:]
        train_c = mp.class_equal_counts([d for d in corpora if d["setting"] == setting])
        train, labels = mp.shuffled(mp.expand(train_c), ["mechanisms"] * sum(train_c.values()))
        support = coded(sorted(set(B["keys"]) | {k for d in corpora for k in d["freq"]}))
        F = {"support": support, "folds": [{"train": train, "train_labels": labels, "test": [],
                                            "test_source": "test"}],
             "fit": fit, "setting": setting, "class_pairs": {d["class"]: sum(d["freq"].values()) for d in corpora
                                                              if d["setting"] == setting}}
    else:
        kind, run = fit.split("_", 1)
        lit_run = run.replace("mechtest_", "holdout_") if run.startswith("mechtest_") else run
        train, labels = mp.run_train(B, lit_run)
        if run.startswith("mechtest_"):
            support = coded(mechtest_keys(cfg, corpora))
        else:
            support = coded([B["keys"][i] for i in B["runs"][run]["keys"]])
        info = {}
        if kind == "B":
            total = mp.largest_source(B, lit_run)
            mc = mp.scale_counts(mp.class_equal_counts(base), total)
            mk = mp.expand(mc)
            train, labels = train + mk, labels + ["mechanisms"] * len(mk)
            info = {"mechanism_pairs": len(mk), "largest_source_pairs": total}
        elif kind not in ("Bref", "lit"):
            raise ValueError(fit)
        train, labels = mp.shuffled(train, labels)
        F = {"support": support, "folds": [{"train": train, "train_labels": labels, "test": [],
                                            "test_source": "test"}], "fit": fit, "run": run, **info}
    with open(out, "w") as fh:
        json.dump(F, fh)
    with open(os.path.join(os.path.dirname(out), "support.json"), "w") as fh:
        json.dump({k: v for k, v in F.items() if k != "folds"} | {"n_train": len(F["folds"][0]["train"])}, fh)
    print(f"{fit}: {len(F['folds'][0]['train'])} training pairs, {len(F['support'])} forms scored", flush=True)


if __name__ == "__main__":
    {"bundle": bundle, "merge": merge, "keys": keys, "trees_all": trees_all,
     "folds": folds}[sys.argv[1]](*sys.argv[2:])

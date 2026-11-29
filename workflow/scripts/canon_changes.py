"""Effect of a change of canonicalisation on the corpora (results/grammar/canon_changes.md).

    python canon_changes.py keys   OLD_DIR NEW_DIR OLD_GEN NEW_GEN keys.json
    python canon_changes.py shard  keys.json I N out.json CPU FIT_CPU WALL_FACTOR FIT_TOP
    python canon_changes.py report OLD_DIR NEW_DIR OLD_GEN NEW_GEN keys.json out.md out.json SHARD...

OLD_DIR / NEW_DIR hold corpus_*.json (and corpus.json) before and after a
rebuild; OLD_GEN / NEW_GEN are the matching corpus_generalised.json files
(BioModels curated keys keep their literals; their generalised forms are what
the priors see). Per source: distinct forms before and after, keys that
disappeared or appeared, models whose forms changed, and forms merged (old
keys that the new canonicalisation maps to one key, via
hsr.canonical.reduce_key). Redundant forms are counted with the Jacobian-rank
test of workflow/scripts/holdout_report.py (as it is) and with the
row-equilibrated test of hsr.canonical.is_redundant. Changed pairs are
checked numerically: the new form is fitted to curves of the old one and
conversely, at random positive constants.

Steps (rules canon_keys, canon_shard, canon_changes; heavy shards run on
GitHub Actions, .github/workflows/canon_changes.yml):

  keys    every distinct form, old and new, over all sources (no sympy), with
          the number of models using each old form
  shard   the sympy work of one shard (keys[I::N]): for every key the two
          redundancy tests; for every old key its final form (reduce_key) and,
          if that differs, the constants and redundancy of the final form and,
          for the FIT_TOP most used old forms, the numerical fit check. Each
          step runs under a CPU-time limit (CPU s; FIT_CPU s for the fits) in
          a child process that is killed after WALL_FACTOR times that limit of
          wall-clock time (a backstop for sympy work in C that the CPU-time
          signal cannot interrupt). Status per step: ok, timeout (CPU limit),
          hang (killed by the backstop) or error.
  report  merges the shards (cheap; no sympy) into the tables. A key whose
          final form timed out is counted as unchanged and one whose
          redundancy test timed out as not redundant; both are counted and
          listed.
"""
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

TRAIN = ["biomodels", "sabiork", "cellml", "curvelib", "biocat", "biomodels_nc", "thermal", "ecocurves", "modeldb",
         "nlmixr2lib", "allodb", "jws"]
HOLDOUT = ["rnls", "ratelaws", "ecocat2"]


def _path(d, name):
    return os.path.join(d, "corpus.json" if name == "biomodels" else f"corpus_{name}.json")


def _load(d, name, gen=None):
    """{model: set of forms}; BioModels keys mapped through the generalised map."""
    with open(_path(d, name)) as fh:
        pm = json.load(fh)["per_model"]
    out = {}
    for m, ks in pm.items():
        if gen is not None:
            ks = [gen.get(k) for k in ks]
        out[m] = {k for k in ks if k}
    return out


def _load_all(old_dir, new_dir, old_gen_path, new_gen_path):
    with open(old_gen_path) as fh:
        old_gen = json.load(fh)["map"]
    with open(new_gen_path) as fh:
        new_gen = json.load(fh)["map"]
    out = {}
    for name in TRAIN + HOLDOUT:
        out[name] = (_load(old_dir, name, old_gen if name == "biomodels" else None),
                     _load(new_dir, name, new_gen if name == "biomodels" else None))
    return out


# ------------------------------------------------------- per-key sympy work
def _redundant_pair(key):
    """(report test, equilibrated test)."""
    from holdout_report import redundant
    from hsr.candidates import skeleton_from_key
    from hsr.canonical import is_redundant
    rep = bool(redundant(key))
    try:
        eq = bool(is_redundant(skeleton_from_key(key).expr))
    except Exception:
        eq = False
    return rep, eq


def _reduce(key):
    from hsr.canonical import reduce_key
    return reduce_key(key)


FIT_STARTS = 192      # LM starts per curve
FIT_RETRY = 384       # more starts for a curve whose best fit misfits by more than FIT_GOOD
FIT_GOOD = 1e-8


def _n_consts(key):
    from hsr.candidates import skeleton_from_key
    from hsr.canonical import consts_of
    try:
        return len(consts_of(skeleton_from_key(key).expr))
    except Exception:
        return None


def _starts(rng, S, k):
    """LM starts: a third positive, a third N(0, 2), a third positive with random signs (constants are real)."""
    n1 = S // 3
    n3 = S - 2 * n1
    return np.vstack([np.abs(rng.normal(1.0, 1.0, (n1, k))) + 0.05, rng.normal(0.0, 2.0, (n1, k)),
                      (np.abs(rng.normal(1.0, 1.0, (n3, k))) + 0.05) * rng.choice([-1.0, 1.0], (n3, k))])


def _best_fit(b, x, y, rng, S, max_iter=2000):
    from hsr.likelihood import _lm
    X = np.broadcast_to(x[None, :, None], (S, len(x), 1))
    Y = np.broadcast_to(y[None, :], (S, len(x)))
    with np.errstate(all="ignore"):
        phib, _, _ = _lm(b, X, Y, np.ones((S, len(x))), _starts(rng, S, b.k), np.full(S, float(len(x))), 3.0,
                         False, max_iter, 1e-15)
        rms = np.sqrt(np.mean((b.f(X, phib) - Y) ** 2, axis=1))
    return float(np.nanmin(rms) / (np.std(y) + 1e-12)) if np.any(np.isfinite(rms)) else float("inf")


def _fit_residual(src_key, dst_key, sign="positive", seed=0, n_tries=2, S=FIT_STARTS, retry=FIT_RETRY,
                  good=FIT_GOOD):
    """Worst relative RMS misfit of dst fitted (multi-start Levenberg-Marquardt) to curves of src at random
    constants, uniform on [0.5, 1.5] (sign "positive") or with random signs ("mixed"); None if no curve
    could be drawn. A curve whose best fit misfits by more than ``good`` is refitted from ``retry`` more
    starts."""
    from hsr.candidates import skeleton_from_key
    from hsr.likelihood import CompiledSkeleton
    rng = np.random.default_rng(seed)
    try:
        a, b = CompiledSkeleton(skeleton_from_key(src_key)), CompiledSkeleton(skeleton_from_key(dst_key))
    except Exception:
        return None
    x = np.linspace(0.3, 3.0, 40)
    worst, n_ok = 0.0, 0
    for _ in range(100):
        if n_ok == n_tries:
            break
        phi = rng.uniform(0.5, 1.5, a.k)
        if sign == "mixed":
            phi = phi * rng.choice([-1.0, 1.0], a.k)
        with np.errstate(all="ignore"):
            y = a.f(x[None, :, None], phi[None, :])[0]
        if not np.all(np.isfinite(y)) or np.ptp(y) < 1e-3 or np.abs(y).max() > 1e6:
            continue
        r = _best_fit(b, x, y, rng, S)
        if r > good and retry:
            r = min(r, _best_fit(b, x, y, rng, retry))
        worst = max(worst, r)
        n_ok += 1
    return worst if n_ok else None


def _fits(k, v):
    """{sign: [new fitted to old, old fitted to new]} for sign positive and mixed."""
    return {s: [_fit_residual(k, v, s), _fit_residual(v, k, s)] for s in ("positive", "mixed")}


STEPS = {"red": _redundant_pair, "reduce": _reduce, "consts": _n_consts, "fits": _fits}


def _limited(step, args, cpu):
    """(status, value) of STEPS[step](*args) under a CPU-time limit (run in the child)."""
    from hsr.corpus import _Timeout, cpu_time_limit
    try:
        with cpu_time_limit(cpu):
            return "ok", STEPS[step](*args)
    except _Timeout:
        return "timeout", None
    except (Exception, RecursionError) as e:
        return "error", f"{type(e).__name__}: {e}"[:200]


class Worker:
    """``_limited`` in a child process, killed after ``wall_factor`` times the
    CPU limit of wall-clock time (status "hang"), as hsr.equivtrees._Worker."""

    def __init__(self, wall_factor):
        self.wall_factor = float(wall_factor)
        self.pool = None

    def __call__(self, step, args, cpu):
        import multiprocessing as mp
        if self.pool is None:
            self.pool = mp.get_context("fork").Pool(1)
        res = self.pool.apply_async(_limited, (step, args, cpu))
        try:
            return tuple(res.get(timeout=self.wall_factor * cpu))
        except mp.TimeoutError:
            self.pool.terminate()
            self.pool = None
            return "hang", None

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None


def key_work(run, key, old, fit, cpu, fit_cpu):
    """Every per-key result of one key; ``run(step, args, cpu)`` -> (status, value)."""
    out = {}
    st, val = run("red", (key,), cpu)
    out["red_status"] = st
    out["red"] = list(val) if st == "ok" else [False, False]
    if not old:
        return out
    st, v = run("reduce", (key,), cpu)
    out["reduce_status"] = st
    v = v if st == "ok" and v else key
    out["final"] = v
    if v == key:
        return out
    st, val = run("red", (v,), cpu)
    out["final_red_status"] = st
    out["final_red"] = list(val) if st == "ok" else [False, False]
    out["consts"] = [run("consts", (key,), cpu)[1], run("consts", (v,), cpu)[1]]
    if fit:
        st, val = run("fits", (key, v), fit_cpu)
        out["fits_status"] = st
        out["fits"] = val if st == "ok" else None
    return out


# ------------------------------------------------------------------- steps
def keys(old_dir, new_dir, old_gen_path, new_gen_path, out):
    data = _load_all(old_dir, new_dir, old_gen_path, new_gen_path)
    models = Counter()
    new = set()
    for old_pm, new_pm in data.values():
        models.update(k for ks in old_pm.values() for k in ks)
        new |= {k for ks in new_pm.values() for k in ks}
    rank = {k: i for i, k in enumerate(sorted(models, key=lambda k: (-models[k], k)))}
    ks = sorted(set(models) | new, key=lambda k: (len(k), k))      # shards by key[i::n]: long keys spread out
    with open(out, "w") as fh:
        json.dump({"keys": [{"key": k, "old": k in models, "new": k in new, "models": models.get(k, 0),
                             "rank": rank.get(k)} for k in ks]}, fh, indent=0)
    print(len(ks), "keys;", len(models), "old,", len(new), "new", flush=True)


def shard(keys_path, i, n, out, cpu, fit_cpu, wall_factor, fit_top):
    i, n, cpu, fit_cpu, fit_top = int(i), int(n), float(cpu), float(fit_cpu), int(fit_top)
    with open(keys_path) as fh:
        mine = json.load(fh)["keys"][i::n]
    W = Worker(wall_factor)
    res = {}
    t0 = time.time()
    try:
        for j, e in enumerate(mine):
            t1 = time.time()
            fit = e["old"] and e["rank"] is not None and e["rank"] < fit_top
            r = key_work(W, e["key"], e["old"], fit, cpu, fit_cpu)
            r["seconds"] = round(time.time() - t1, 2)
            res[e["key"]] = r
            bad = {s: r[s] for s in r if s.endswith("_status") and r[s] != "ok"}
            if bad or j % 50 == 0:
                print(f"{j}/{len(mine)} {time.time() - t0:.0f}s {r['seconds']}s {bad or ''} {e['key'][:120]}",
                      flush=True)
    finally:
        W.close()
    with open(out, "w") as fh:
        json.dump({"shard": f"{i}of{n}", "cpu_limit": cpu, "fit_cpu_limit": fit_cpu,
                   "wall_factor": float(wall_factor), "fit_top": fit_top, "results": res}, fh, indent=0)


def report(old_dir, new_dir, old_gen_path, new_gen_path, keys_path, out_md, out_json, *shards, n_check=40):
    data = _load_all(old_dir, new_dir, old_gen_path, new_gen_path)
    R, meta = {}, None
    for p in shards:
        with open(p) as fh:
            d = json.load(fh)
        meta = {k: d[k] for k in ("cpu_limit", "fit_cpu_limit", "wall_factor", "fit_top")}
        R.update(d["results"])
    with open(keys_path) as fh:
        expected = {e["key"] for e in json.load(fh)["keys"]}
    missing = sorted(expected - set(R))

    def f(r):
        return "-" if r is None else f"{r:.1e}"

    def red(k):
        if k in R:
            return tuple(R[k]["red"])
        return False, False

    def final(k):
        return R.get(k, {}).get("final", k)

    examples, all_old, all_new = {}, {}, {}
    per_source = {}
    for name in TRAIN + HOLDOUT:
        old, new = data[name]
        f_old = Counter(k for ks in old.values() for k in ks)
        f_new = Counter(k for ks in new.values() for k in ks)
        mapping = {k: final(k) for k in f_old}
        pre = defaultdict(set)
        for k, v in mapping.items():
            pre[v].add(k)
        merged = {v: ks for v, ks in pre.items() if len(ks) > 1}
        changed = {k: v for k, v in mapping.items() if v != k}
        models_changed = sum(1 for m in set(old) | set(new) if old.get(m, set()) != new.get(m, set()))
        mapped_in_new = sum(1 for v in set(mapping.values()) if v in f_new)
        r_old = [red(k) for k in f_old]
        r_new = [red(k) for k in f_new]
        per_source[name] = dict(
            old_forms=len(f_old), new_forms=len(f_new),
            gone=len(set(f_old) - set(f_new)), appeared=len(set(f_new) - set(f_old)),
            changed_by_reduce=len(changed), merged_groups=len(merged),
            merged_old_keys=sum(len(ks) for ks in merged.values()),
            models=len(set(old) | set(new)), models_changed=models_changed,
            mapped_forms=len(set(mapping.values())), mapped_in_new=mapped_in_new,
            red_report_old=sum(a for a, _ in r_old), red_report_new=sum(a for a, _ in r_new),
            red_eq_old=sum(b for _, b in r_old), red_eq_new=sum(b for _, b in r_new),
            pairs_old=sum(f_old.values()), pairs_new=sum(f_new.values()))
        for k, v in changed.items():
            ex = examples.setdefault((k, v), {"models": 0, "sources": set()})
            ex["models"] += f_old[k]
            ex["sources"].add(name)
        per_source[name]["_top_red_old"] = sorted(((n, k) for k, n in f_old.items() if red(k)[0]), reverse=True)[:12]
        per_source[name]["_top_red_new"] = [(n, k, red(k)[1]) for n, k in
                                            sorted(((n, k) for k, n in f_new.items() if red(k)[0]), reverse=True)[:15]]
        for k in f_old:
            all_old.setdefault(k, set()).add(name)
        for k in f_new:
            all_new.setdefault(k, set()).add(name)

    def union_red(names, which, new):
        pool = all_new if new else all_old
        ks = [k for k, srcs in pool.items() if srcs & set(names)]
        idx = 0 if which == "report" else 1
        return sum(red(k)[idx] for k in ks), len(ks)

    # numerical check of the most used changes (fits precomputed in the shards)
    top = sorted(examples.items(), key=lambda kv: (-kv[1]["models"], kv[0]))
    checks = []
    for (k, v), ex in top[:n_check]:
        r = R.get(k, {})
        fits = r.get("fits") or {}
        fwd, bwd = fits.get("positive", [None, None])
        mfwd, mbwd = fits.get("mixed", [None, None])
        cons = r.get("consts", [None, None])
        fr = r.get("final_red", [False, False])
        checks.append({"old": k, "new": v, "models": ex["models"], "sources": sorted(ex["sources"]),
                       "consts_old": cons[0], "consts_new": cons[1],
                       "new_fits_old": fwd, "old_fits_new": bwd, "new_fits_old_mixed": mfwd,
                       "old_fits_new_mixed": mbwd, "fits_status": r.get("fits_status", "not run"),
                       "new_redundant": fr[0], "new_redundant_eq": fr[1]})

    fit_scope = ("every old form" if meta["fit_top"] >= len(all_old)
                 else f"the {meta['fit_top']} most used old forms")
    # distribution of the fit check over every changed key that has one
    bins = [("< 1e-8", 0, 1e-8), ("1e-8 to 1e-6", 1e-8, 1e-6), ("1e-6 to 1e-4", 1e-6, 1e-4),
            ("1e-4 to 1e-2", 1e-4, 1e-2), (">= 1e-2", 1e-2, np.inf)]
    dist = {}
    misfits = []
    changed_all = sorted({k for (k, v) in examples})
    for sign in ("positive", "mixed"):
        c = Counter()
        for k in changed_all:
            fits = (R.get(k, {}).get("fits") or {}).get(sign)
            if R.get(k, {}).get("fits_status") not in ("ok",):
                c[R.get(k, {}).get("fits_status", "not run")] += 1
                continue
            vals = [x for x in fits if x is not None]
            if not vals:
                c["no curve"] += 1
                continue
            w = max(vals)
            for lab, lo, hi in bins:
                if lo <= w < hi:
                    c[lab] += 1
            if w >= 1e-6:
                misfits.append({"old": k, "new": R[k]["final"], "sign": sign, "fits": fits,
                                "models": sum(ex["models"] for (kk, _), ex in examples.items() if kk == k)})
        dist[sign] = dict(c)
    misfits.sort(key=lambda m: (-m["models"], m["old"], m["sign"]))

    # time outs, by step and status
    status = defaultdict(Counter)
    slow = defaultdict(list)
    for k, r in R.items():
        for s, v in r.items():
            if s.endswith("_status"):
                status[s[:-7]][v] += 1
                if v != "ok":
                    slow[s[:-7]].append({"key": k, "status": v, "old": k in all_old, "new": k in all_new})
    n_red_to = sum(1 for k, r in R.items() if r["red_status"] != "ok")
    n_red_to_old = sum(1 for k in all_old if k in R and R[k]["red_status"] != "ok")
    n_red_to_new = sum(1 for k in all_new if k in R and R[k]["red_status"] != "ok")
    n_reduce_to = sum(1 for k in all_old if k in R and R[k].get("reduce_status", "ok") != "ok")

    L = ["# Canonicalisation changes (branch canon)", ""]
    L.append("Corpora rebuilt from the cached downloads with the new canonicalisation (hsr/canonical.py: "
             "deterministic per-law CPU-time limits, exp(A*log(g)) -> g**A, shared constant bases c**f(x) -> "
             "exp(c*f(x)), exp(a)*exp(b) -> exp(a + b), reduce_redundant and reduce_key), compared with the "
             "corpora committed on `themes` (bea2b95). BioModels curated keys are compared through their "
             "generalised forms (corpus_generalised.json), as the priors see them. Generated by "
             "workflow/scripts/canon_changes.py from per-key shards computed on GitHub Actions "
             "(.github/workflows/canon_changes.yml).")
    L.append("")
    L.append("Columns: forms = distinct forms (expressible keys); gone / new = forms present only before / only "
             "after; recanon. = old forms whose final form (hsr.canonical.reduce_key) differs; merged = groups of "
             "two or more old forms that now share one form (old forms in them); models chg. = models whose set "
             "of forms changed; redundant = forms whose constants are not identifiable, by the Jacobian-rank test "
             "of holdout_report.py / by the row-equilibrated test (hsr.canonical.is_redundant), before -> after.")
    L.append("")
    L.append("| source | models | models chg. | forms before | forms after | gone | new | recanon. | merged (old forms) "
             "| redundant (report test) | redundant (equilibrated) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in TRAIN + HOLDOUT:
        p = per_source[name]
        tag = " (hold-out)" if name in HOLDOUT else ""
        L.append(f"| {name}{tag} | {p['models']} | {p['models_changed']} | {p['old_forms']} | {p['new_forms']} | "
                 f"{p['gone']} | {p['appeared']} | {p['changed_by_reduce']} | {p['merged_groups']} "
                 f"({p['merged_old_keys']}) | {p['red_report_old']} -> {p['red_report_new']} | "
                 f"{p['red_eq_old']} -> {p['red_eq_new']} |")
    L.append("")
    totals = {}
    for label, names in (("all training sources", TRAIN), ("hold-out sources", HOLDOUT), ("all sources", TRAIN + HOLDOUT)):
        ro, no = union_red(names, "report", False)
        rn, nn = union_red(names, "report", True)
        eo, _ = union_red(names, "eq", False)
        en, _ = union_red(names, "eq", True)
        totals[label] = {"forms_old": no, "forms_new": nn, "red_report_old": ro, "red_report_new": rn,
                         "red_eq_old": eo, "red_eq_new": en}
        L.append(f"- {label}: distinct forms {no} -> {nn}; redundant (report test) {ro} -> {rn}; "
                 f"redundant (equilibrated test) {eo} -> {en}.")
    L.append("")
    L.append("Model-form pairs (each model's distinct forms once): " + ", ".join(
        f"{n} {per_source[n]['pairs_old']} -> {per_source[n]['pairs_new']}" for n in TRAIN + HOLDOUT) + ".")
    L.append("")
    L.append("## Time outs")
    L.append("")
    L.append(f"Every step ran under a CPU-time limit of {meta['cpu_limit']:g} s ({meta['fit_cpu_limit']:g} s for "
             f"the fit check, run for the {meta['fit_top']} most used old forms) in a child process killed after "
             f"{meta['wall_factor']:g} times that limit of wall-clock time ('hang'). Keys: {len(R)} of "
             f"{len(expected)} computed" + (f" ({len(missing)} missing: their shard failed)" if missing else "")
             + ".")
    L.append("")
    L.append("| step | ok | timeout (CPU) | hang (wall) | error |")
    L.append("|---|---|---|---|---|")
    for s in ("red", "reduce", "final_red", "fits"):
        c = status.get(s, Counter())
        L.append(f"| {s} | {c['ok']} | {c['timeout']} | {c['hang']} | {c['error']} |")
    L.append("")
    L.append(f"Forms whose redundancy tests did not finish are counted as not redundant: {n_red_to_old} old forms, "
             f"{n_red_to_new} new forms ({n_red_to} distinct). Old forms whose final form did not finish are "
             f"counted as unchanged in 'recanon.': {n_reduce_to}. They are listed in canon_changes.json "
             f"(timeouts).")
    L.append("")
    L.append("## Fit check of every change")
    L.append("")
    L.append(f"Every old form whose final form differs ({len(changed_all)}; fit check run for {fit_scope}): worst relative RMS misfit over both directions (new form "
             f"fitted to curves of the old one and conversely; 2 curves each, multi-start Levenberg-Marquardt from "
             f"{FIT_STARTS} starts of both signs, {FIT_RETRY} more for a curve above {FIT_GOOD:g}), at random "
             f"constants on [0.5, 1.5] (positive) and with random signs (mixed).")
    L.append("")
    labs = [b[0] for b in bins] + sorted({k for d in dist.values() for k in d} - {b[0] for b in bins})
    L.append("| constants | " + " | ".join(labs) + " |")
    L.append("|---|" + "---|" * len(labs))
    for sign in ("positive", "mixed"):
        L.append(f"| {sign} | " + " | ".join(str(dist[sign].get(lab, 0)) for lab in labs) + " |")
    L.append("")
    if misfits:
        L.append("Changes with a misfit of 1e-6 or more (models; constants; misfits new->old, old->new):")
        L.append("")
        for m in misfits[:40]:
            fw, bw = m["fits"][m["sign"]]
            L.append(f"- {m['models']}; {m['sign']}; {f(fw)}, {f(bw)}: `{m['old']}` -> `{m['new']}`")
        L.append("")
    L.append("## Most used changes")
    L.append("")
    L.append("Old form -> new form, number of models using the old form (all sources), constants before -> after, "
             "and the numerical check: relative RMS misfit of the new form fitted to curves of the old one and "
             "of the old form fitted to curves of the new one (random positive constants, see above; < 1e-4 means the same "
             "family up to reparametrisation; '-' no finite curve drawn or the check did not finish), and "
             "whether the new form still fails the report's rank test.")
    L.append("")
    L.append("| old | new | models | consts | new fits old | old fits new | still redundant |")
    L.append("|---|---|---|---|---|---|---|")

    for c in checks:
        L.append(f"| `{c['old']}` | `{c['new']}` | {c['models']} | {c['consts_old']} -> {c['consts_new']} | "
                 f"{f(c['new_fits_old'])} | {f(c['old_fits_new'])} | {'yes' if c['new_redundant'] else 'no'} |")
    L.append("")
    groups = defaultdict(set)
    for (k, v) in examples:
        groups[v].add(k)
        if v in all_old:
            groups[v].add(v)
    big = sorted(((v, ks) for v, ks in groups.items() if len(ks) > 1), key=lambda t: (-len(t[1]), t[0]))[:15]
    if big:
        L.append("## Largest merges")
        L.append("")
        for v, ks in big:
            L.append(f"- `{v}` <- " + "; ".join(f"`{k}`" for k in sorted(ks)[:6]) + (" ..." if len(ks) > 6 else ""))
        L.append("")
    m = per_source["modeldb"]
    L.append("## ModelDB")
    L.append("")
    L.append(f"ModelDB is where redundancy matters most (over-parametrised gating and rate forms). Redundant forms "
             f"by the report test: {m['red_report_old']} of {m['old_forms']} before, {m['red_report_new']} of "
             f"{m['new_forms']} after; by the equilibrated test {m['red_eq_old']} -> {m['red_eq_new']}. A form "
             f"flagged by the report test but not by the equilibrated one is most likely a false positive of the "
             f"report test (its rows are dominated by the x where f is largest).")
    L.append("")
    L.append("Most used redundant forms before (models):")
    L.append("")
    for n, k in m["_top_red_old"]:
        L.append(f"- {n}: `{k}` -> `{final(k)}`")
    L.append("")
    L.append("Most used forms still flagged by the report test after (models; equilibrated test):")
    L.append("")
    for n, k, eq in m["_top_red_new"]:
        L.append(f"- {n}: `{k}` ({'redundant' if eq else 'identifiable'} by the equilibrated test)")
    L.append("")
    with open(out_md, "w") as fh:
        fh.write("\n".join(L) + "\n")
    for p in per_source.values():
        for fld in [fld for fld in p if fld.startswith("_")]:
            p.pop(fld)
    with open(out_json, "w") as fh:
        json.dump({"per_source": per_source, "totals": totals, "checks": checks, "limits": meta,
                   "n_keys": len(expected), "missing": missing,
                   "status": {s: dict(c) for s, c in status.items()},
                   "timeouts": {s: v for s, v in slow.items()},
                   "fit_distribution": dist, "misfits": misfits}, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"keys": keys, "shard": shard, "report": report}[cmd](*args)

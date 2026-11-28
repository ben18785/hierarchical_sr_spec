"""Snakemake entry points for the learning-curve experiment (hsr.learncurve).

    python learncurve_steps.py design generalised.json model_dates.json out.json          (hsr env; local)
    python learncurve_steps.py targets design.json config.yaml job n_jobs                  (any python + pyyaml)
    python learncurve_steps.py score design.json trees.json out.npz fit_id prior cfg_json  (fnprior env; Actions)
    python learncurve_steps.py report design.json out.md out.json cfg_json run_id scores_root   (hsr env)
    python learncurve_steps.py plot report.json out.pdf                                    (plot env)

cfg_json: the config section ``learncurve`` (plus ``variants``: the hpyv
variant settings of the tree priors) as one JSON string.
"""
import json
import os
import sys
import tempfile
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hsr import learncurve as lc  # noqa: E402

SPEC_ARGS = ("n", "drop_L", "drop_R", "graph", "depth_cap", "source")
METRICS = ("all", "seen_sub", "novel_sub", "seen_full", "novel_full")


# ------------------------------------------------------------------ design
def design(gen_path, dates_path, out):
    with open(gen_path) as fh:
        gen = json.load(fh)
    with open(dates_path) as fh:
        dates = json.load(fh)
    D = lc.build_design(gen, dates)
    print(f"support {len(D['support'])}; models " +
          ", ".join(f"{n} {len(S['models'])}" for n, S in {**D["sources"], **D["holdouts"]}.items()), flush=True)
    with open(out, "w") as fh:
        json.dump(D, fh, separators=(",", ":"))


def _cfg_from_yaml(path):
    import yaml
    with open(path) as fh:
        c = yaml.safe_load(fh)
    return {**c["learncurve"], "variants": c["hpyv"]["variants"]}


def targets(design_path, config_path, job, n_jobs):
    """Score targets of Actions job ``job`` of ``n_jobs`` (space separated)."""
    with open(design_path) as fh:
        D = json.load(fh)
    cfg = _cfg_from_yaml(config_path)
    cfg.setdefault("sources", list(D["sources"]))
    plan = lc.plan_jobs(D, cfg, int(n_jobs))
    print(" ".join(plan[int(job)]["targets"]))


# ------------------------------------------------------------------- score
def _fit_by_id(cfg, fit_id):
    fits = {f["id"]: f for f in lc.enumerate_fits(cfg)}
    if fit_id not in fits:
        raise KeyError(f"no fit {fit_id} in the configured experiment")
    return fits[fit_id]


def _peak_mb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if sys.platform.startswith("linux") else r / 2 ** 20


def score(design_path, trees_path, out, fit_id, prior, cfg_json):
    """Train one prior on one fit's training list; raw log P of each distinct test form."""
    cfg = json.loads(cfg_json)
    with open(design_path) as fh:
        D = json.load(fh)
    cfg.setdefault("sources", list(D["sources"]))
    fit = _fit_by_id(cfg, fit_id)
    sup = D["support"]
    keys, labels = lc.training_set(D, fit, cfg)
    test = sorted(set(lc.test_set(D, fit, cfg)[0]))
    seed = zlib.crc32(f"{fit_id}/{prior}".encode()) % (2 ** 31)
    sweeps, keep = int(cfg["sweeps"]), int(cfg["keep"])
    t0 = time.time()
    diag = {"fit": fit, "prior": prior, "seed": seed, "n_train": len(keys), "n_test_forms": len(test)}
    if prior == "fnprior_kn":
        from hsr.fnprior_tools import score as fn_score
        from hsr.fnprior_tools import train as fn_train
        with tempfile.TemporaryDirectory() as tmp:
            kp = fn_train([sup[k] for k in keys], False, 2, tmp, "lc")
            diag["fit_seconds"] = time.time() - t0
            lp = fn_score(kp, [sup[k] for k in test])
    else:
        from hsr import treecheck
        from hsr import treecode as tc
        from hsr.adaptor import TreeAdaptor
        from hsr.pyp import ContextSpec, TreeHPY
        with open(trees_path) as fh:
            T = json.load(fh)["trees"]
        var = cfg["variants"][prior]
        spec = ContextSpec(**{k: var[k] for k in SPEC_ARGS if k in var})
        tree = {}

        def tr(k):
            if k not in tree:
                v = T.get(sup[k])
                tree[k] = None if v is None else tc.from_prefix(v)
            return tree[k]
        pairs = [(tr(k), s) for k, s in zip(keys, labels) if tr(k) is not None]
        diag["n_train_trees"] = len(pairs)
        src = "test"
        if var.get("model", "hpy") == "adaptor":
            m = TreeAdaptor(spec, mode=var["mode"], seed=seed).fit([p[0] for p in pairs], [p[1] for p in pairs],
                                                                   sweeps, keep)
            logp_s = lambda s, t: float(np.log(s.p_tree(tc.ROOT, src, t)))       # noqa: E731
            node_dist = lambda s: (lambda pos: s.node_dist(pos, src))             # noqa: E731
            key = lambda pos: (spec.key(pos, src), m.adapted(pos))                 # noqa: E731
        else:
            m = TreeHPY(spec, seed=seed).fit([p[0] for p in pairs], [p[1] for p in pairs], sweeps, keep)
            logp_s = lambda s, t: m.logp_sample(s, t, src)                        # noqa: E731
            node_dist = lambda s: m.cond_dist(s, src)                               # noqa: E731
            key = lambda pos: spec.key(pos, src)                                    # noqa: E731
        diag["fit_seconds"] = time.time() - t0
        snaps = m.samples
        lp = []
        for k in test:
            t = tr(k)
            if t is None:
                lp.append(None)
                continue
            v = np.array([logp_s(s, t) for s in snaps])
            v = float(np.logaddexp.reduce(v) - np.log(len(v)))
            lp.append(v if np.isfinite(v) else None)
        # properness of the predictive: symbol distributions sum to one, P(finite tree)
        diag["termination"] = [treecheck.termination(node_dist(s), key) for s in (snaps[0], snaps[-1])]
    diag["seconds"] = time.time() - t0
    diag["peak_mb"] = _peak_mb()
    arr = np.array([np.nan if v is None else v for v in lp], float)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, idx=np.array(test, np.int64), logp=arr, diag=np.array(json.dumps(diag)))
    print(fit_id, prior, f"{len(keys)} training pairs, {diag['seconds']:.0f}s, {diag['peak_mb']:.0f} MB", flush=True)


# ------------------------------------------------------------------ report
def load_score(path):
    z = np.load(path)
    return dict(zip(z["idx"].tolist(), z["logp"].tolist())), json.loads(str(z["diag"]))


def fit_metrics(D, cfg, scores_root):
    """{fit id: {"fit", "size", "prior": {prior: metrics}, "per_source": ...}}."""
    full_cache = {}
    out = {}
    for fit in lc.enumerate_fits(cfg):
        ff = lc.full_fit(fit)
        fk = (ff["test"], ff["loso"], ff["weighting"])
        if fk not in full_cache:
            full_cache[fk] = {k for v in lc.training_parts(D, ff, cfg).values() for k in v}
        seen_full = full_cache[fk]
        seen_sub = {k for v in lc.training_parts(D, fit, cfg).values() for k in v}
        tkeys, tlab = lc.test_set(D, fit, cfg)
        nm, npairs, nw = lc.fit_size(D, fit, cfg)
        row = {"fit": fit, "train_models": nm, "train_pairs": npairs, "train_weighted": nw, "prior": {},
               "diag": {}}
        for p in cfg["priors"]:
            path = lc.score_path(fit["id"], p, scores_root)
            if not os.path.exists(path):
                continue
            lp, dg = load_score(path)
            row["prior"][p] = lc.pair_metrics(lp, tkeys, seen_sub, seen_full)
            if fit["test"] == "holdout":
                row["prior"][p]["by_source"] = {
                    s: lc.pair_metrics(lp, [k for k, l in zip(tkeys, tlab) if l == s], seen_sub, seen_full)
                    for s in dict.fromkeys(tlab)}
            term = dg.get("termination") or []
            row["diag"][p] = {"seconds": dg.get("seconds"), "fit_seconds": dg.get("fit_seconds"),
                              "peak_mb": dg.get("peak_mb"),
                              "p_finite_min": min((t["p_finite"] for t in term), default=None),
                              "max_sum_dev": max((max(abs(t["total_min"] - 1), abs(t["total_max"] - 1))
                                                  for t in term), default=None)}
        out[fit["id"]] = row
    return out


def _series(cfg, rows):
    """Curves: {series name: {"x": [...], "xlabel", "points": {x: [fit ids per replicate]}}}."""
    S = {}
    fr, reps = cfg["fractions"], cfg["reps"]
    for w in cfg["tests"].get("holdout", []):
        S[f"holdout_{w}"] = {"xlabel": "fraction of models", "x": fr,
                             "points": {f: [f"holdout_{w}_f{lc._pct(f)}_r{r}" for r in range(reps)] for f in fr}}
    for w in cfg["tests"].get("temporal", []):
        y = cfg["temporal_cutoff"]
        S[f"temporal{y}_{w}"] = {"xlabel": "fraction of pre-cutoff models", "x": fr,
                                 "points": {f: [f"temporal{y}_{w}_f{lc._pct(f)}_r{r}" for r in range(reps)]
                                            for f in fr}}
    for w in cfg["tests"].get("loso", []):
        srcs = cfg.get("loso_sources") or cfg["sources"]
        S[f"loso_{w}"] = {"xlabel": "fraction of models", "x": fr, "loso": srcs,
                          "points": {f: [[f"loso-{s}_{w}_f{lc._pct(f)}_r{r}" for s in srcs] for r in range(reps)]
                                     for f in fr}}
    sa = cfg.get("sources_axis") or {}
    nsrc = len(cfg["sources"])
    for w in sa.get("weightings", []):
        ks = sorted(set(sa["k"]) | {0}, reverse=True)
        S[f"sources_{w}"] = {"xlabel": "training sources", "x": [nsrc - k for k in ks],
                             "points": {nsrc - k: [(f"holdout_{w}_f100_r{r}" if k == 0 else f"holdout_{w}_k{k:02d}_r{r}")
                                                   for r in range(reps)] for k in ks}}
    return S


def _rep_value(rows, ids, prior, metric):
    """One replicate's value: a fit id, or (LOSO) a list of fit ids averaged
    per source (macro) and over pairs (micro)."""
    if isinstance(ids, str):
        m = rows.get(ids, {}).get("prior", {}).get(prior)
        return (m or {}).get(metric), None
    vals, sums, n = [], 0.0, 0
    for i in ids:
        m = rows.get(i, {}).get("prior", {}).get(prior)
        if not m or m.get(metric) is None:
            continue
        vals.append(m[metric])
        sums += m[metric] * m[f"n_{metric}"]
        n += m[f"n_{metric}"]
    return (float(np.mean(vals)) if vals else None), (sums / n if n else None)


def curves(cfg, rows):
    out = {}
    flat = cfg["flat_nats"]
    for name, s in _series(cfg, rows).items():
        xs = s["x"]
        x_last = max(xs)
        x_half = x_last / 2
        has_half = any(abs(x - x_half) < 1e-9 for x in xs)
        cur = {"xlabel": s["xlabel"], "x": xs, "priors": {}}
        for p in cfg["priors"]:
            cp = {}
            for metric in METRICS:
                for agg in (("macro", "micro") if name.startswith("loso") else ("",)):
                    key = metric + (f"_{agg}" if agg else "")
                    reps = {}
                    for x in xs:
                        v = [_rep_value(rows, ids, p, metric) for ids in s["points"][x]]
                        reps[x] = [(a if agg != "micro" else b) for a, b in v]
                    pts = [dict(zip(("mean", "se", "n"), lc.mean_se(reps[x]))) for x in xs]
                    if has_half:
                        hi = reps[x_last]
                        lo = reps[[x for x in xs if abs(x - x_half) < 1e-9][0]]
                        sl, se, _ = lc.doubling_slope(hi, lo)
                    else:
                        sl, se = None, None
                    # the doubling before the last (for deceleration), where present
                    prev = None
                    if has_half and any(abs(x - x_half / 2) < 1e-9 for x in xs):
                        lo2 = reps[[x for x in xs if abs(x - x_half / 2) < 1e-9][0]]
                        prev = lc.doubling_slope(lo, lo2)[0]
                    fx = [x for x in xs for v in reps[x] if v is not None]
                    fy = [v for x in xs for v in reps[x] if v is not None]
                    cp[key] = {"points": pts, "reps": [reps[x] for x in xs], "last_doubling": sl,
                               "last_doubling_se": se, "previous_doubling": prev,
                               "verdict": lc.verdict(sl, se, flat), "saturating": lc.saturating_fit(fx, fy)}
            cur["priors"][p] = cp
        out[name] = cur
    return out


def _f(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def _pm(m, se, nd=2):
    if m is None:
        return ""
    return f"{m:.{nd}f}" + (f" ± {se:.{nd}f}" if se is not None else "")


SERIES_TITLES = {"holdout": "Hold-out sources", "temporal": "Temporal split", "loso": "Leave one source out",
                 "sources": "Number of training sources (hold-out sources)"}


def _title(name):
    base, w = name.rsplit("_", 1)
    for k, t in SERIES_TITLES.items():
        if base.startswith(k):
            return f"{t}{' ' + base[len(k):] if base[len(k):] else ''}, {w} weighting"
    return name


def report(design_path, out_md, out_json, cfg_json, run_id_path, scores_root):
    cfg = json.loads(cfg_json)
    with open(design_path) as fh:
        D = json.load(fh)
    cfg.setdefault("sources", list(D["sources"]))
    rows = fit_metrics(D, cfg, scores_root)
    C = curves(cfg, rows)
    run_id = open(run_id_path).read().strip() if os.path.exists(run_id_path) else "unknown"
    n_expected = len(rows) * len(cfg["priors"])
    n_found = sum(len(r["prior"]) for r in rows.values())
    diag = [d for r in rows.values() for d in r["diag"].values()]
    pf = [d["p_finite_min"] for d in diag if d["p_finite_min"] is not None]
    dev = [d["max_sum_dev"] for d in diag if d["max_sum_dev"] is not None]
    secs = sum(d["seconds"] or 0 for d in diag)
    res = {"settings": {k: v for k, v in cfg.items() if k != "variants"}, "run_id": run_id,
           "n_scores": n_found, "n_expected": n_expected, "cpu_hours": secs / 3600,
           "properness": {"p_finite_min": min(pf) if pf else None, "max_sum_dev": max(dev) if dev else None},
           "curves": C, "fits": rows}
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=1)

    L = []
    w = L.append
    fl = cfg["flat_nats"]
    w("# Learning curves of the tree priors\n")
    w("Is the priors' performance on novel forms limited by the amount of training data? Every prior is "
      "retrained on subsets of the training data (hsr.learncurve) and scored as raw log P per test model-form "
      "pair (nats, not renormalised). Fraction axis: a fraction of the models of every training source, "
      "subsampled within each source, nested across fractions within a replicate; "
      f"{cfg['reps']} replicates per fraction (at fraction 1 the replicates differ only in the MCMC seed). "
      f"Sources axis: k of the {len(cfg['sources'])} sources left out at random (nested in k), the rest whole, scored on the "
      "hold-out sources. Tests: the hold-out sources (rnls, ratelaws, ecocat2), leave one source out (each "
      f"of the {len(cfg.get('loso_sources') or cfg['sources'])} sources in turn) and the temporal split at {cfg['temporal_cutoff']} (only the pre-cutoff "
      "models are subsampled; the test set is fixed).\n")
    w("Seen / novel: *sub* relative to the fit's own training subsample (the novel set grows as the subsample "
      "shrinks); *full* relative to the full training set of the same test (fraction 1, no source left out), "
      "so the *full* novel set is the same at every point of a curve. LOSO: *macro* is the mean over the "
      "left-out sources of each source's mean per pair, *micro* the mean over all pairs (dominated by ModelDB).\n")
    w(f"Slope: change in mean log P over the last doubling of the training data (fraction 0.5 to 1; for the "
      f"sources axis 6 to 12 sources), paired by replicate, ± one standard error. Verdict: *rising* if the "
      f"slope exceeds {fl} nats per doubling and two standard errors, *falling* if below -{fl} by the same "
      f"rule, otherwise *flat*. Saturating fit: y = a + b x^(-c) by least squares over replicate points; "
      f"*next doubling* is the fitted gain from doubling the data once more, *to asymptote* the fitted gain "
      f"from infinite data.\n")
    w(f"Fits: GitHub Actions run {run_id} ({n_found} of {n_expected} prior fits present; "
      f"{secs / 3600:.1f} CPU hours). Properness of every tree-prior predictive: min P(finite tree) "
      f"{_f(res['properness']['p_finite_min'], 6)}, max deviation of a symbol distribution's sum from 1 "
      f"{res['properness']['max_sum_dev'] if dev else 'n/a'}. Built by `snakemake --use-conda --cores 1 learncurve`.\n")
    w("| prior | fits | min P(finite tree) | CPU hours | max fit seconds | max peak memory (MB) |")
    w("|---|---|---|---|---|---|")
    for p in cfg["priors"]:
        dp = [r["diag"][p] for r in rows.values() if p in r["diag"]]
        pfp = [d["p_finite_min"] for d in dp if d["p_finite_min"] is not None]
        w(f"| {p} | {len(dp)} | {_f(min(pfp), 6) if pfp else 'n/a'} | {sum(d['seconds'] or 0 for d in dp) / 3600:.1f} "
          f"| {max((d['seconds'] or 0 for d in dp), default=0):.0f} "
          f"| {max((d['peak_mb'] or 0 for d in dp), default=0):.0f} |")
    w("")

    # headline
    w("## Verdict: slope over the last doubling (nats per doubling)\n")
    heads = [n for n in C if not n.endswith("_pooled")] + [n for n in C if n.endswith("_pooled")]
    for metric in ("novel_full", "all", "seen_full", "novel_sub"):
        w(f"### {metric.replace('_', ' ')}\n")
        cols = []
        for n in heads:
            cols.append((n, metric + ("_macro" if n.startswith("loso") else "")))
        w("| prior | " + " | ".join(_title(n) for n, _ in cols) + " |")
        w("|---|" + "---|" * len(cols))
        for p in cfg["priors"]:
            cells = []
            for n, k in cols:
                c = C[n]["priors"][p][k]
                cells.append(f"{_pm(c['last_doubling'], c['last_doubling_se'])} ({c['verdict']})"
                             if c["last_doubling"] is not None else "")
            w(f"| {p} | " + " | ".join(cells) + " |")
        w("")

    # per series
    for n, c in C.items():
        w(f"## {_title(n)}\n")
        sizes = []
        s = _series(cfg, rows)[n]
        for x in c["x"]:
            ids = s["points"][x]
            flat_ids = [i for g in ids for i in (g if isinstance(g, list) else [g])]
            nm = np.mean([rows[i]["train_models"] for i in flat_ids])
            npairs = np.mean([rows[i]["train_pairs"] for i in flat_ids])
            sizes.append(f"{x:g}: {nm:.0f} models / {npairs:.0f} pairs")
        w(f"Training size ({c['xlabel']}; mean over replicates" + (" and left-out sources" if n.startswith("loso") else "")
          + "): " + "; ".join(sizes) + ".\n")
        keys = [k for k in c["priors"][cfg["priors"][0]]]
        for k in keys:
            if n.startswith("loso") and not k.endswith(("_macro", "_micro")):
                continue
            w(f"### {k.replace('_', ' ')}\n")
            w("| prior | " + " | ".join(f"{x:g}" for x in c["x"]) + " | last doubling | previous doubling | verdict "
              "| next doubling (fit) | to asymptote (fit) |")
            w("|---|" + "---|" * (len(c["x"]) + 5))
            for p in cfg["priors"]:
                cc = c["priors"][p][k]
                sat = cc["saturating"] or {}
                w(f"| {p} | " + " | ".join(_pm(pt["mean"], pt["se"]) for pt in cc["points"])
                  + f" | {_pm(cc['last_doubling'], cc['last_doubling_se'])} | {_f(cc['previous_doubling'])} "
                    f"| {cc['verdict']} | {_f(sat.get('gain_next_doubling'))} | {_f(sat.get('gain_to_asymptote'))} |")
            w("")
        # pair counts of the novel sets
        p0 = cfg["priors"][0]
        cnt = []
        for x in c["x"]:
            ids = s["points"][x]
            first = ids[0] if not isinstance(ids[0], list) else ids[0]
            first = first if isinstance(first, list) else [first]
            m = [rows[i]["prior"].get(p0, {}) for i in first]
            cnt.append(f"{x:g}: {sum(q.get('n_novel_sub', 0) for q in m)} sub / "
                       f"{sum(q.get('n_novel_full', 0) for q in m)} full of {sum(q.get('n_all', 0) for q in m)}")
        w("Novel test pairs (replicate 0): " + "; ".join(cnt) + ".\n")
    with open(out_md, "w") as fh:
        fh.write("\n".join(L) + "\n")


# -------------------------------------------------------------------- plot
def plot(report_json, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(report_json) as fh:
        R = json.load(fh)
    C = R["curves"]
    priors = R["settings"]["priors"]
    rows = [n for n in C if not n.endswith("_pooled")]
    metrics = [("all", "all pairs"), ("seen_full", "seen forms"), ("novel_full", "novel forms (fixed set)"),
               ("novel_sub", "novel forms (own subsample)")]
    # categorical slots in fixed order (a validated reference palette), with a
    # distinct marker per prior as secondary encoding
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    marks = ["o", "s", "^", "D", "v", "P"]
    if len(priors) > len(pal):
        raise ValueError("more priors than categorical slots")
    col = {p: pal[i] for i, p in enumerate(priors)}
    mk_of = {p: marks[i] for i, p in enumerate(priors)}
    fig, axes = plt.subplots(len(rows), len(metrics), figsize=(3.1 * len(metrics), 2.5 * len(rows)),
                             squeeze=False, constrained_layout=True)
    for i, n in enumerate(rows):
        c = C[n]
        for j, (mk, mt) in enumerate(metrics):
            ax = axes[i][j]
            key = mk + ("_macro" if n.startswith("loso") else "")
            for p in priors:
                cc = c["priors"][p][key]
                x = [x for x, pt in zip(c["x"], cc["points"]) if pt["mean"] is not None]
                y = [pt["mean"] for pt in cc["points"] if pt["mean"] is not None]
                e = [pt["se"] or 0.0 for pt in cc["points"] if pt["mean"] is not None]
                ax.errorbar(x, y, yerr=e, color=col[p], lw=1.4, ms=4, marker=mk_of[p], capsize=2,
                            label=p if (i == 0 and j == 0) else None)
            if not n.startswith("sources"):
                ax.set_xscale("log", base=2)
                ax.set_xticks(c["x"])
                ax.set_xticklabels([f"{x:g}" for x in c["x"]], fontsize=7)
            else:
                ax.set_xticks(c["x"])
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25, lw=0.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(mt, fontsize=9)
            if j == 0:
                ax.set_ylabel(_title(n).replace(", equal weighting", "") + "\nlog P per pair", fontsize=8)
            if i == len(rows) - 1 or n.startswith("sources"):
                ax.set_xlabel(c["xlabel"], fontsize=8)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncol=len(priors), fontsize=8,
               frameon=False)
    fig.savefig(out_pdf)
    if out_pdf.endswith(".pdf"):
        fig.savefig(out_pdf[:-4] + ".png", dpi=150)


if __name__ == "__main__":
    {"design": design, "targets": targets, "score": score, "report": report, "plot": plot}[sys.argv[1]](*sys.argv[2:])

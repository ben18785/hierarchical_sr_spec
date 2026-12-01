"""Prior wash-out test (paper 1): how many observations does it take for the
data to overrule the learned prior when the truth is a form the prior dislikes,
and how many does the prior save when the truth is a form it likes?

Design (``make_design``; settings in config ``washout``):

candidate set
    The look-alike candidate set (hsr.lookalike.candidate_set; design A: every
    support form of the mechanism hold-out run with at most 5 constants and 15
    nodes), taken from the committed look-alike design.
priors
    Each prior's raw log P(form) on the support of the mechanism hold-out run
    (trained on all training sources), renormalised over the candidate set;
    proper on the candidate set (a finite sum of non-negative terms).
true forms
    Real corpus forms only (training forms and the hold-out and mechanism test
    forms of the mechanism hold-out run) in the candidate set, with at least
    one constant, finite log P under every prior and drawable constants.
    Strata by the reference prior's (tree_ad3) log P among those forms:
    ``low`` (a lower quantile band; a quota of novel forms, i.e. test forms not
    in the training sources, is filled first), ``mid`` and ``high``.
trajectories
    For every true form, noise level and replicate: constants from
    hsr.simulate.draw_constants, x uniform on [0.1, 5] (``n_max`` points),
    y = f(x) + N(0, sd^2) with sd = noise x range of the curve on [0.1, 5].
    The dataset of size n is the first n points (nested data, so the posterior
    path in n is that of one experiment that keeps collecting data).
evidence (two stages)
    Laplace log evidence (hsr.likelihood.fit_skeleton) of every candidate on
    every trajectory at the small sizes ``ns_small`` (``evidence_small``).
    ``screen`` keeps, for each true form, the candidates whose log posterior
    probability at the largest small size is at least -``margin`` nats on some
    trajectory of that form under some prior (flat, every prior at tau = 1 and
    at the largest tau); the truth is always kept. Only those are fitted at the
    large sizes ``ns_large`` (``evidence_large``); the others are left out of the
    posterior there (their mass at the screening size is below exp(-margin)
    under every prior, and a form that fits worse falls further behind as n grows).
scores (``posterior_paths``, ``washout_n``, ``rival``)
    Posterior probability of the truth over the candidate set at every n under
    each prior, tempered P^tau / Z (hsr.lookalike.temper); n_MAP: the smallest
    n from which the truth is the posterior mode at every larger n of the grid;
    n_half: the n from which P(true) > 0.5 at every larger n, interpolated
    linearly in (log n, logit P) between grid points (n <= the first size:
    the first size; never by the largest size: inf). The evidence rival of a
    trajectory: the evidence-only (flat) posterior mode at the largest n where
    it is not the truth (the form the truth overtakes last); the prior log-odds
    against the truth: log P(rival) - log P(truth) under each prior.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from . import lookalike as la


# ------------------------------------------------------------------ priors
def prior_arrays(prior_logp, support, cands):
    """{name: (C,) log prior renormalised over cands} from {name: list of raw log P over support}."""
    out = {}
    for name, v in prior_logp.items():
        m = dict(zip(support, v))
        a = np.array([-np.inf if m.get(k) is None else float(m[k]) for k in cands])
        fin = np.isfinite(a)
        if not fin.any():
            raise ValueError(f"prior {name} gives zero probability to every candidate")
        out[name] = a - logsumexp(a[fin])
    return out


# ------------------------------------------------------------------ design
def stratum_pools(cands, lp_ref, real, novel, strata):
    """{stratum: candidate indices of real forms in the stratum's quantile band of lp_ref (among real forms)}."""
    idx = np.flatnonzero(real)
    vals = lp_ref[idx]
    pools = {}
    for s, spec in strata.items():
        lo, hi = np.quantile(vals, spec["q"][0]), np.quantile(vals, spec["q"][1])
        upper_closed = spec["q"][1] >= 1.0
        sel = idx[(vals >= lo) & ((vals <= hi) if upper_closed else (vals < hi))]
        pools[s] = {"indices": sel.tolist(), "lp_range": [float(lo), float(hi)],
                    "novel": int(novel[sel].sum())}
    return pools


def _trajectory(rng, cs, phi, n_max, noise):
    from .simulate import X_HIGH, X_LOW
    grid = np.linspace(X_LOW, X_HIGH, 400)
    fgrid = cs.f(grid[None, :, None], phi[None, :])[0]
    sd = float(noise * (fgrid.max() - fgrid.min()))
    x = rng.uniform(X_LOW, X_HIGH, n_max)
    y = cs.f(x[None, :, None], phi[None, :])[0] + rng.normal(0, sd, n_max)
    return x, y, sd


def make_design(cands, lp, train, test, cfg):
    """True forms, trajectories and priors of the wash-out test (see the module docstring).

    cands: candidate keys; lp: {prior: (C,) log prior over cands}; train / test:
    sets of training / test form keys of the mechanism hold-out run."""
    from .simulate import draw_constants
    C = len(cands)
    finite_all = np.all([np.isfinite(v) for v in lp.values()], axis=0)
    real = np.array([(k in train or k in test) and la.n_consts(k) >= 1 for k in cands]) & finite_all
    novel = np.array([k not in train for k in cands])
    lp_ref = lp[cfg["ref_prior"]]
    pools = stratum_pools(cands, lp_ref, real, novel, cfg["strata"])
    rng = np.random.default_rng(cfg["seed"])
    true_forms, selection = [], {}
    for s, spec in cfg["strata"].items():
        pool = np.array(pools[s]["indices"], int)
        order = pool[rng.permutation(len(pool))]
        # novel forms first, up to the stratum's novel quota
        want_novel = int(spec.get("novel", 0))
        order = np.concatenate([order[novel[order]][:want_novel], order[~novel[order]], order[novel[order]][want_novel:]])
        got, bad = 0, 0
        for c in order:
            if got >= spec["n"]:
                break
            key = cands[c]
            cs = la.compile_key(key)
            if cs is None or draw_constants(np.random.default_rng(0), cs) is None:
                bad += 1
                continue
            true_forms.append({"key": key, "index": int(c), "stratum": s, "seen": bool(not novel[c]),
                               "n_consts": la.n_consts(key),
                               "lp": {p: float(v[c]) for p, v in lp.items()},
                               "lp_quantile_ref": float(np.mean(lp_ref[real] <= lp_ref[c]))})
            got += 1
        selection[s] = {"eligible": len(pool), "eligible_novel": pools[s]["novel"], "not_simulable": bad,
                        "chosen": got, "lp_range": pools[s]["lp_range"]}
    trajectories = []
    n_max = int(max(cfg["ns_large"] + cfg["ns_small"]))
    for f_i, tf in enumerate(true_forms):
        cs = la.compile_key(tf["key"])
        for z_i, noise in enumerate(cfg["noise"]):
            for r in range(cfg["reps"]):
                rng_d = np.random.default_rng([cfg["seed"], f_i, z_i, r])
                phi = draw_constants(rng_d, cs)
                x, y, sd = _trajectory(rng_d, cs, phi, n_max, float(noise))
                trajectories.append({"form": f_i, "noise": float(noise), "rep": r, "phi": phi.tolist(),
                                     "noise_sd": sd, "x": x.tolist(), "y": y.tolist()})
    return {"config": cfg, "candidates": list(cands), "priors": {p: v.tolist() for p, v in lp.items()},
            "n_real": int(real.sum()), "true_forms": true_forms, "trajectories": trajectories,
            "selection": selection}


def design_arrays(design):
    """(X (T, n_max), Y (T, n_max), form index (T,), truth candidate index (T,))."""
    tr = design["trajectories"]
    X = np.array([t["x"] for t in tr], float)
    Y = np.array([t["y"] for t in tr], float)
    form = np.array([t["form"] for t in tr], int)
    truth = np.array([design["true_forms"][f]["index"] for f in form], int)
    return X, Y, form, truth


def design_priors(design):
    """{prior: (C,) log prior over the candidates} (None or -Infinity in the JSON: zero probability)."""
    return {p: np.array([-np.inf if v is None else v for v in a], float) for p, a in design["priors"].items()}


# ---------------------------------------------------------------- evidence
def _fit(cs, X, Y, n_starts, seed, timeout):
    from .likelihood import fit_skeleton
    res = la.with_timeout(lambda: fit_skeleton(cs, X[..., None], Y, n_starts=n_starts, seed=seed), timeout)
    return None if res is None else res.log_ml


def evidence_small(design, shard, n_shards, progress=True):
    """Laplace log evidence (len(ns_small), T, C_shard) of candidates shard::n_shards on every trajectory."""
    import time
    cfg = design["config"]
    keys = design["candidates"][shard::n_shards]
    gidx = list(range(len(design["candidates"])))[shard::n_shards]
    X, Y, _, _ = design_arrays(design)
    ns = cfg["ns_small"]
    out = np.full((len(ns), X.shape[0], len(keys)), -np.inf)
    secs = np.zeros(len(keys))
    for e, (key, g) in enumerate(zip(keys, gidx)):
        t0 = time.process_time()
        cs = la.compile_key(key, cfg["compile_timeout"])
        if cs is not None:
            for i, n in enumerate(ns):
                r = _fit(cs, X[:, :n], Y[:, :n], cfg["n_starts"], int(cfg["seed"]) * 100_003 + 7919 * i + g,
                         cfg["fit_timeout"])
                if r is not None:
                    out[i, :, e] = r
        secs[e] = time.process_time() - t0
        if progress and e % 25 == 0:
            print(f"small shard {shard}/{n_shards}: {e}/{len(keys)} candidates, {secs[:e + 1].sum():.0f} CPU s",
                  flush=True)
    return gidx, out, secs


def screen(design, L_small):
    """Candidates kept for the large sizes, per true form (see the module docstring).

    L_small: (len(ns_small), T, C) log evidence. Returns {"keep": {form: [candidate indices]}, "diag": ...}."""
    cfg = design["config"]
    sc = cfg["screen"]
    _, _, form, truth = design_arrays(design)
    lp = design_priors(design)
    taus = sorted({1.0, float(max(cfg["taus"]))})
    rows = [np.zeros(len(design["candidates"]))]               # flat
    for p in cfg["priors"]:
        for tau in taus:
            rows.append(la.temper(lp[p], tau))
    P = np.stack(rows)                                          # (K, C)
    L = L_small[-1]                                             # (T, C) at the screening size
    keep, diag = {}, {}
    for f in range(len(design["true_forms"])):
        tt = np.flatnonzero(form == f)
        best = np.full(L.shape[1], -np.inf)
        for t in tt:
            post = L[t][None, :] + P
            ok = np.isfinite(post)
            post = np.where(ok, post, -np.inf)
            lz = np.array([logsumexp(r[o]) if o.any() else 0.0 for r, o in zip(post, ok)])
            best = np.maximum(best, (post - lz[:, None]).max(axis=0))
        cand = np.flatnonzero(best >= -sc["margin"])
        capped = len(cand) > sc["max_keep"]
        if capped:
            cand = cand[np.argsort(-best[cand])[:sc["max_keep"]]]
        t_idx = int(design["true_forms"][f]["index"])
        cand = np.union1d(cand, [t_idx]).astype(int)
        out_mask = np.ones(L.shape[1], bool)
        out_mask[cand] = False
        keep[f] = cand.tolist()
        diag[f] = {"kept": int(len(cand)), "capped": bool(capped),
                   "max_excluded_log_post": float(best[out_mask].max()) if out_mask.any() else None}
    return {"keep": {str(k): v for k, v in keep.items()}, "diag": {str(k): v for k, v in diag.items()},
            "screen_n": int(cfg["ns_small"][-1])}


def large_union(scr):
    return sorted(set().union(*[set(v) for v in scr["keep"].values()]))


def evidence_large(design, scr, shard, n_shards, progress=True):
    """Laplace log evidence (len(ns_large), T, C_shard) of the screened candidates shard::n_shards of their
    union; NaN where the candidate is not kept for the trajectory's true form."""
    import time
    cfg = design["config"]
    union = large_union(scr)
    mine = union[shard::n_shards]
    X, Y, form, _ = design_arrays(design)
    keepsets = {int(f): set(v) for f, v in scr["keep"].items()}
    ns = cfg["ns_large"]
    out = np.full((len(ns), X.shape[0], len(mine)), np.nan)
    secs = np.zeros(len(mine))
    for e, g in enumerate(mine):
        t0 = time.process_time()
        tt = np.array([t for t in range(X.shape[0]) if g in keepsets[int(form[t])]], int)
        out[:, tt, e] = -np.inf
        cs = la.compile_key(design["candidates"][g], cfg["compile_timeout"])
        if cs is not None and len(tt):
            for i, n in enumerate(ns):
                r = _fit(cs, X[tt, :n], Y[tt, :n], cfg["n_starts"],
                         int(cfg["seed"]) * 100_003 + 7919 * (i + len(cfg["ns_small"])) + g, cfg["fit_timeout"])
                if r is not None:
                    out[i, tt, e] = r
        secs[e] = time.process_time() - t0
        if progress and e % 10 == 0:
            print(f"large shard {shard}/{n_shards}: {e}/{len(mine)} candidates, {secs[:e + 1].sum():.0f} CPU s",
                  flush=True)
    return mine, out, secs


# ------------------------------------------------------------------ scores
def posterior_paths(L, lp, truth, members=None):
    """Log posterior probability of the truth and whether it is the mode.

    L: (N, T, C) log evidence (-inf: failed fit, NaN: not in the candidate set
    at that size), lp: (C,) log prior, truth: (T,) truth index. members: optional
    (T, C) bool, a class of forms counted as the truth (its posterior mass is
    summed; the mode test is on the class's total mass against every other
    candidate). Returns (log P (N, T), is_map (N, T), mode (N, T), runner-up (N, T))."""
    N, T, C = L.shape
    post = np.where(np.isnan(L), -np.inf, L) + lp[None, None, :]
    post = np.where(np.isfinite(post), post, -np.inf)
    lz = logsumexp(post, axis=2)
    ar = np.arange(T)
    if members is None:
        lt = post[:, ar, truth]
        other = post.copy()
        other[:, ar, truth] = -np.inf
    else:
        m = np.asarray(members, bool)
        lt = logsumexp(np.where(m[None], post, -np.inf), axis=2)
        other = np.where(m[None], -np.inf, post)
    logp = np.where(np.isfinite(lt), lt - lz, -np.inf)
    best_other = other.max(axis=2)
    is_map = np.isfinite(lt) & (lt > best_other)
    mode = np.argmax(post, axis=2)
    runner = np.argmax(other, axis=2)
    return logp, is_map, mode, runner


def washout_n(ns, ok_path, logp=None, thresh=0.5):
    """Smallest n from which ok_path holds at every larger grid size (inf: not at the largest).

    With logp given (log P(true) along ns) the crossing of P = thresh is
    interpolated linearly in (log n, logit P) between the last failing and the
    first passing grid size; at the first grid size it is that size."""
    ns = np.asarray(ns, float)
    ok = np.asarray(ok_path, bool)
    if not ok[-1]:
        return float("inf")
    fail = np.flatnonzero(~ok)
    i = 0 if not len(fail) else int(fail[-1]) + 1
    if i == 0 or logp is None:
        return float(ns[i])

    def logit(lg):
        p = np.clip(np.exp(lg), 1e-300, 1 - 1e-16)
        return np.log(p) - np.log1p(-p)
    y0, y1 = logit(logp[i - 1]), logit(logp[i])
    thr = np.log(thresh) - np.log1p(-thresh)
    if not np.isfinite(y0) or y1 <= y0:
        return float(ns[i])
    w = np.clip((thr - y0) / (y1 - y0), 0.0, 1.0)
    return float(np.exp(np.log(ns[i - 1]) + w * (np.log(ns[i]) - np.log(ns[i - 1]))))


def rival(is_map_flat, mode_flat, runner_flat):
    """Evidence rival of one trajectory: the flat-prior mode at the largest n where it is not the truth;
    if the truth is the mode at every n, the runner-up at the first n."""
    bad = np.flatnonzero(~np.asarray(is_map_flat, bool))
    if len(bad):
        return int(mode_flat[bad[-1]])
    return int(runner_flat[0])


def equivalent_classes(L, truth, form, n_consts, tol):
    """(T, C) bool: the truth plus candidates with as many constants whose log evidence is within tol nats of the
    truth's at every size and trajectory of the same true form where both are finite (at least one such)."""
    N, T, C = L.shape
    nc = np.asarray(n_consts)
    out = np.zeros((T, C), bool)
    for f in np.unique(form):
        tt = np.flatnonzero(form == f)
        t0 = truth[tt[0]]
        Lf = L[:, tt, :]                                     # (N, Tf, C)
        Lt = Lf[:, :, t0][..., None]
        both = np.isfinite(Lf) & np.isfinite(Lt)
        close = np.where(both, np.abs(Lf - Lt) < tol, True).all(axis=(0, 1)) & both.any(axis=(0, 1))
        close &= nc == nc[t0]
        close[t0] = True
        out[tt] = close[None, :]
    return out


def capped(v, cap):
    v = np.asarray(v, float)
    return np.where(np.isfinite(v), v, cap)


def censored_median(v):
    """Median of n values that may be inf (never); inf if more than half are."""
    v = np.asarray(v, float)
    return float(np.median(v)) if len(v) else None


# ------------------------------------------------------- pairwise (truth vs conventional look-alike)
def conventional_lookalike(L_ref, lp_ref, truth, delta):
    """Per trajectory: the candidate with the highest reference-prior log P among the look-alikes of the
    truth at the reference size (finite log evidence at least the truth's minus delta, truth excluded);
    -1 if the truth's fit failed or it has no look-alike. L_ref: (T, C), lp_ref: (C,), truth: (T,)."""
    T, C = L_ref.shape
    out = np.full(T, -1, int)
    for t in range(T):
        lt = L_ref[t, truth[t]]
        if not np.isfinite(lt):
            continue
        A = np.isfinite(L_ref[t]) & (L_ref[t] >= lt - delta) & np.isfinite(lp_ref)
        A[truth[t]] = False
        if A.any():
            idx = np.flatnonzero(A)
            out[t] = int(idx[np.argmax(lp_ref[idx])])
    return out


def pair_n(ns, d, lo):
    """Smallest n from which the truth's posterior odds against one rival stay above 1, i.e.
    d(n) = log evidence(truth) - log evidence(rival) > lo (the prior log-odds for the rival) at every larger
    grid size; interpolated linearly in log n between the last failing and first passing size (the first
    size if it passes everywhere; inf if it fails at the largest size)."""
    ns = np.asarray(ns, float)
    y = np.asarray(d, float) - lo
    ok = y > 0
    if not ok[-1]:
        return float("inf")
    fail = np.flatnonzero(~ok)
    if not len(fail):
        return float(ns[0])
    i = int(fail[-1]) + 1
    y0, y1 = y[i - 1], y[i]
    if not np.isfinite(y0) or y1 <= y0:
        return float(ns[i])
    w = np.clip(-y0 / (y1 - y0), 0.0, 1.0)
    return float(np.exp(np.log(ns[i - 1]) + w * (np.log(ns[i]) - np.log(ns[i - 1]))))

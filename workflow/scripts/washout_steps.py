"""Prior wash-out test (hsr.washout): design, evidence shards, screen, report.

    python washout_steps.py design out.json.gz lookalike_design.json mech_folds.json prior_dir cfg.json
    python washout_steps.py small design.json.gz out.npz shard n_shards
    python washout_steps.py screen design.json.gz out.json small_1.npz small_2.npz ...
    python washout_steps.py large design.json.gz screen.json out.npz shard n_shards
    python washout_steps.py report out.md out.json out_fig_stem design.json.gz screen.json run_id_file \
        small_dir large_dir pair.json

cfg (a JSON string or file; built by the Snakefile from config washout). prior_dir holds the mechanism
hold-out run's prior files (<file>.json with "logprior" {prior: [[log P over the support]]}); cfg "priors"
maps prior name -> file name.
"""
import glob
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hsr import lookalike as la  # noqa: E402
from hsr import washout as wo  # noqa: E402


def _cfg(s):
    return json.loads(s) if s.lstrip().startswith("{") else json.load(open(s))


def _load_design(p):
    with gzip.open(p, "rt") as fh:
        return json.load(fh)


def design(out, lookalike_design, mech_folds, prior_dir, cfg_json):
    cfg = _cfg(cfg_json)
    with open(lookalike_design) as fh:
        cands = json.load(fh)["candidates"]
    with open(mech_folds) as fh:
        MF = json.load(fh)
    sup = MF["support"]
    f0 = MF["folds"][0]
    raw = {}
    for name, fname in cfg["priors"].items():
        with open(os.path.join(prior_dir, f"{fname}.json")) as fh:
            raw[name] = json.load(fh)["logprior"][name][0]
    lp = wo.prior_arrays(raw, sup, cands)
    D = wo.make_design(cands, lp, set(f0["train"]), set(f0["test"]), cfg)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with gzip.open(out, "wt") as fh:
        json.dump(D, fh)
    print(f"{len(D['true_forms'])} true forms, {len(D['trajectories'])} trajectories, {len(cands)} candidates, "
          f"{D['n_real']} eligible real forms")
    print(json.dumps(D["selection"], indent=1))


def small(design_path, out, i, n):
    D = _load_design(design_path)
    gidx, L, secs = wo.evidence_small(D, int(i), int(n))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, cand=np.array(gidx, int), laplace=L, seconds=secs)
    print(f"small shard {i}/{n}: {len(gidx)} candidates in {secs.sum():.0f} CPU s")


def _assemble_small(D, paths):
    C = len(D["candidates"])
    L, secs, seen = None, 0.0, np.zeros(C, bool)
    for p in paths:
        z = np.load(p)
        if L is None:
            L = np.full(z["laplace"].shape[:2] + (C,), -np.inf)
        L[:, :, z["cand"]] = z["laplace"]
        seen[z["cand"]] = True
        secs += float(z["seconds"].sum())
    if not seen.all():
        raise ValueError(f"{int((~seen).sum())} candidates have no small-n evidence (missing shards?)")
    return L, secs


def screen(design_path, out, *small_paths):
    D = _load_design(design_path)
    L, secs = _assemble_small(D, small_paths)
    S = wo.screen(D, L)
    S["small_cpu_seconds"] = secs
    S["union"] = len(wo.large_union(S))
    with open(out, "w") as fh:
        json.dump(S, fh)
    k = [v["kept"] for v in S["diag"].values()]
    print(f"screen: kept per form median {np.median(k):.0f}, max {max(k)}; union {S['union']}; "
          f"small evidence {secs / 3600:.2f} CPU h")


def large(design_path, screen_path, out, i, n):
    D = _load_design(design_path)
    with open(screen_path) as fh:
        S = json.load(fh)
    mine, L, secs = wo.evidence_large(D, S, int(i), int(n))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, cand=np.array(mine, int), laplace=L, seconds=secs)
    print(f"large shard {i}/{n}: {len(mine)} candidates in {secs.sum():.0f} CPU s")


# ------------------------------------------------------------------ report
def _fmt_n(x):
    if x is None:
        return ""
    return ">500" if not np.isfinite(x) else (f"{x:.0f}" if x >= 10 else f"{x:.1f}")


def _f(x, nd=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def report(out_md, out_json, fig_stem, design_path, screen_path, run_id_file, small_dir, large_dir, pair_json):
    D = _load_design(design_path)
    cfg = D["config"]
    pair_cfg = _cfg(pair_json)
    with open(screen_path) as fh:
        S = json.load(fh)
    run_id = open(run_id_file).read().strip() if os.path.exists(run_id_file) else ""
    small_paths = sorted(glob.glob(os.path.join(small_dir, "*.npz")))
    large_paths = sorted(glob.glob(os.path.join(large_dir, "*.npz")))
    Ls, secs_s = _assemble_small(D, small_paths)
    C = len(D["candidates"])
    Ll = np.full((len(cfg["ns_large"]), Ls.shape[1], C), np.nan)
    secs_l = 0.0
    for p in large_paths:
        z = np.load(p)
        Ll[:, :, z["cand"]] = z["laplace"]
        secs_l += float(z["seconds"].sum())
    union = wo.large_union(S)
    if np.isnan(Ll[:, :, union]).all(axis=(0, 1)).any():
        raise ValueError("candidates of the screen union have no large-n evidence (missing shards?)")
    L = np.concatenate([Ls, Ll], axis=0)                              # (N, T, C)
    ns = list(cfg["ns_small"]) + list(cfg["ns_large"])
    N = len(ns)
    X, Y, form, truth = wo.design_arrays(D)
    T = len(form)
    TF = D["true_forms"]
    strata = list(cfg["strata"])
    stratum = np.array([TF[f]["stratum"] for f in form])
    seen = np.array([TF[f]["seen"] for f in form])
    noise = np.array([t["noise"] for t in D["trajectories"]])
    lp = wo.design_priors(D)
    priors = list(cfg["priors"])                                      # learned + baseline
    base = cfg["baseline"]
    learned = [p for p in priors if p != base]
    taus = [float(t) for t in cfg["taus"]]
    CAP = 2.0 * ns[-1]
    true_fit = np.isfinite(L[:, np.arange(T), truth])                 # (N, T)

    # ---- posterior paths: flat, and every prior at every tau > 0
    res = {}
    lflat, mflat, modeflat, runflat = wo.posterior_paths(L, np.zeros(C), truth)
    res[("flat", 0.0)] = (lflat, mflat)
    for p in priors:
        for tau in taus:
            if tau == 0:
                continue
            lg, mp, _, _ = wo.posterior_paths(L, la.temper(lp[p], tau), truth)
            res[(p, tau)] = (lg, mp)

    def nstar(key):
        lg, mp = res[key]
        nh = np.array([wo.washout_n(ns, lg[:, t] > np.log(0.5), lg[:, t]) for t in range(T)])
        nm = np.array([wo.washout_n(ns, mp[:, t]) for t in range(T)])
        return nh, nm

    NS = {k: nstar(k) for k in res}

    def nh(p, tau=1.0):
        return NS[("flat", 0.0)][0] if (p == "flat" or tau == 0) else NS[(p, tau)][0]

    def nm(p, tau=1.0):
        return NS[("flat", 0.0)][1] if (p == "flat" or tau == 0) else NS[(p, tau)][1]

    # ---- evidence rival and prior log-odds against the truth
    riv = np.array([wo.rival(mflat[:, t], modeflat[:, t], runflat[:, t]) for t in range(T)])
    lo = {p: lp[p][riv] - lp[p][truth] for p in priors}

    # ---- equivalent-form classes (large sizes only)
    nl = len(cfg["ns_large"])
    ncs = [la.n_consts(k) for k in D["candidates"]]
    members = wo.equivalent_classes(L[-nl:], truth, form, ncs, cfg["equiv_tol"])
    n_equiv = {int(f): int(members[np.flatnonzero(form == f)[0]].sum() - 1) for f in np.unique(form)}
    NSc = {}
    for key in [("flat", 0.0)] + [(p, 1.0) for p in priors]:
        lpk = np.zeros(C) if key[0] == "flat" else la.temper(lp[key[0]], key[1])
        lg, mp, _, _ = wo.posterior_paths(L, lpk, truth, members)
        NSc[key[0]] = np.array([wo.washout_n(ns, lg[:, t] > np.log(0.5), lg[:, t]) for t in range(T)])

    def lr(a, b):
        return np.log2(wo.capped(a, CAP) / wo.capped(b, CAP))

    def frac(m):
        return float(np.mean(m)) if np.size(m) else None

    def med(v):
        v = np.asarray(v, float)
        return float(np.median(v)) if v.size else None

    # ---- summaries
    J = {"config": cfg, "run_id": run_id, "ns": ns, "cap": CAP,
         "cpu_hours": {"small": secs_s / 3600, "large": secs_l / 3600, "total": (secs_s + secs_l) / 3600},
         "selection": D["selection"], "n_real": D["n_real"], "true_forms": TF,
         "screen": {"diag": S["diag"], "union": len(union), "margin": cfg["screen"]["margin"]},
         "equivalents": n_equiv}
    groups = {"all": np.ones(T, bool), **{s: stratum == s for s in strata},
              "seen": seen, "novel": ~seen}
    plist = ["flat", base] + learned

    def block(p, tau, g):
        m = groups[g]
        a, b = nh(p, tau), nm(p, tau)
        o = {"n": int(m.sum()), "n_half_median": med(a[m]), "n_map_median": med(b[m]),
             "overturned_500": frac(np.isfinite(a[m])), "map_500": frac(np.isfinite(b[m])),
             "p_true_by_n": [float(np.mean(np.exp(res[("flat", 0.0) if p == "flat" or tau == 0 else (p, tau)][0][i, m])))
                             for i in range(N)]}
        if p != "flat":
            o["log_odds_median"] = med(tau * lo[p][m])
            o["log_odds_pos"] = frac(lo[p][m] > 0)
        for ref in ("flat", base):
            if ref == p:
                continue
            r = lr(a[m], nh(ref)[m])
            o[f"log2_ratio_vs_{ref}"] = med(r)
            o[f"extra_n_vs_{ref}"] = med(wo.capped(a[m], CAP) - wo.capped(nh(ref)[m], CAP))
            o[f"slower_vs_{ref}"] = frac(r > np.log2(1.05))
            o[f"faster_vs_{ref}"] = frac(r < -np.log2(1.05))
        return o

    J["by_stratum"] = {p: {f"{tau:g}": {g: block(p, tau, g) for g in groups}
                           for tau in (taus if p != "flat" else [0.0]) if p == "flat" or tau > 0}
                       for p in plist}
    J["by_noise"] = {}
    for z in cfg["noise"]:
        for s in strata:
            m = (noise == z) & (stratum == s)
            J["by_noise"][f"{s} noise={z:g}"] = {p: {"n_half_median": med(nh(p)[m]),
                                                     "overturned_500": frac(np.isfinite(nh(p)[m]))} for p in plist}
    # cost against the prior log-odds
    edges = [-np.inf, -5, -2, 2, 5, 10, np.inf]
    lab = ["< -5", "-5 to -2", "-2 to 2", "2 to 5", "5 to 10", "> 10"]

    def bins(x, y_p, y_ref):
        out = []
        for lo_, hi_, nm_ in zip(edges[:-1], edges[1:], lab):
            m = (x > lo_) & (x <= hi_)
            out.append({"bin": nm_, "n": int(m.sum()), "n_half_median": med(y_p[m]), "ref_median": med(y_ref[m]),
                        "log2_ratio": med(lr(y_p[m], y_ref[m])), "extra_n": med(wo.capped(y_p[m], CAP)
                                                                                - wo.capped(y_ref[m], CAP)),
                        "never": frac(~np.isfinite(y_p[m]))})
        return out
    J["vs_log_odds"] = {p: bins(lo[p], nh(p), nh("flat")) for p in priors}
    J["vs_log_odds"]["learned (pooled)"] = bins(np.concatenate([lo[p] for p in learned]),
                                                np.concatenate([nh(p) for p in learned]),
                                                np.concatenate([nh("flat")] * len(learned)))
    J["vs_extra_log_odds"] = {p: bins(lo[p] - lo[base], nh(p), nh(base)) for p in learned}
    J["vs_extra_log_odds"]["learned (pooled)"] = bins(np.concatenate([lo[p] - lo[base] for p in learned]),
                                                      np.concatenate([nh(p) for p in learned]),
                                                      np.concatenate([nh(base)] * len(learned)))
    # observations per nat: slope of log n_half (prior) - log n_half (flat) on the log-odds, among
    # trajectories where both are finite and above the first size (Theil-Sen)
    from scipy.stats import spearmanr, theilslopes
    J["slope"] = {}
    for p in priors:
        a, b = nh(p), nh("flat")
        m = np.isfinite(a) & np.isfinite(b) & (a > ns[0]) & (b > ns[0])
        if m.sum() > 5:
            yv = np.log2(a[m] / b[m])
            ts = theilslopes(yv, lo[p][m])
            J["slope"][p] = {"n": int(m.sum()), "log2_ratio_per_nat": float(ts[0]),
                             "spearman": float(spearmanr(lo[p][m], yv)[0])}
    J["equiv_class"] = {p: {g: {"n_half_median": med(NSc[p][groups[g]]),
                                "overturned_500": frac(np.isfinite(NSc[p][groups[g]]))} for g in groups}
                        for p in plist}
    J["true_fit"] = {f"n={n}": float(true_fit[i].mean()) for i, n in enumerate(ns)}
    J["trajectories"] = [{"form": int(form[t]), "stratum": str(stratum[t]), "seen": bool(seen[t]),
                          "noise": float(noise[t]), "rep": int(D["trajectories"][t]["rep"]),
                          "rival": D["candidates"][riv[t]], "log_odds": {p: float(lo[p][t]) for p in priors},
                          "n_half": {f"{p}@{tau:g}": (float(NS[(p, tau)][0][t]) if np.isfinite(NS[(p, tau)][0][t])
                                                      else None) for (p, tau) in NS},
                          "n_map": {f"{p}@{tau:g}": (float(NS[(p, tau)][1][t]) if np.isfinite(NS[(p, tau)][1][t])
                                                     else None) for (p, tau) in NS}}
                         for t in range(T)]
    # ---- pairwise: the truth against its conventional look-alike
    pc = pair_cfg
    i_ref = ns.index(int(pc["n_ref"]))
    Lf = np.where(np.isnan(L), np.nan, L)
    conv = wo.conventional_lookalike(np.where(np.isnan(L[i_ref]), -np.inf, L[i_ref]), lp[cfg["ref_prior"]], truth,
                                     float(pc["delta"]))
    ar = np.arange(T)
    dpair = np.full((N, T), np.nan)
    has = conv >= 0
    dpair[:, has] = Lf[:, ar[has], truth[has]] - Lf[:, ar[has], conv[has]]
    pv = has & np.all(np.isfinite(dpair), axis=0)            # both fitted at every size (rival not screened out)
    why = {"no_lookalike_or_true_fit_failed": int((~has).sum()), "rival_missing_or_failed": int((has & ~pv).sum()),
           "used": int(pv.sum())}
    plo = {p: np.where(has, lp[p][np.maximum(conv, 0)] - lp[p][truth], np.nan) for p in priors}

    def npair(p, tau=1.0):
        if p == "flat" or tau == 0:
            return np.array([wo.pair_n(ns, dpair[:, t], 0.0) if pv[t] else np.nan for t in range(T)])
        return np.array([wo.pair_n(ns, dpair[:, t], tau * plo[p][t]) if pv[t] else np.nan for t in range(T)])

    NP = {("flat", 0.0): npair("flat")}
    for p in priors:
        for tau in taus:
            if tau > 0:
                NP[(p, tau)] = npair(p, tau)

    def npp(p, tau=1.0):
        return NP[("flat", 0.0)] if (p == "flat" or tau == 0) else NP[(p, tau)]

    def pblock(p, tau, g):
        m = groups[g] & pv
        a = npp(p, tau)[m]
        o = {"n": int(m.sum()), "n_pair_median": med(a), "overturned_500": frac(np.isfinite(a)),
             "at_first_n": frac(a <= ns[0])}
        if p != "flat":
            o["log_odds_median"] = med(tau * plo[p][m])
            o["log_odds_pos"] = frac(plo[p][m] > 0)
        for ref in ("flat", base):
            if ref == p:
                continue
            b = npp(ref)[m]
            r = lr(a, b)
            o[f"log2_ratio_vs_{ref}"] = med(r)
            o[f"extra_n_vs_{ref}"] = med(wo.capped(a, CAP) - wo.capped(b, CAP))
            o[f"slower_vs_{ref}"] = frac(r > np.log2(1.05))
            o[f"faster_vs_{ref}"] = frac(r < -np.log2(1.05))
        return o

    P2 = {"config": pc, "counts": why,
          "by_stratum": {p: {f"{tau:g}": {g: pblock(p, tau, g) for g in groups}
                             for tau in (taus if p != "flat" else [0.0]) if p == "flat" or tau > 0} for p in plist},
          "evidence_gap_median": {g: [med(dpair[i, groups[g] & pv]) for i in range(N)] for g in groups},
          "rival_same_consts_or_fewer": frac(np.array([la.n_consts(D["candidates"][conv[t]]) <= TF[form[t]]["n_consts"]
                                                       for t in np.flatnonzero(pv)]))}

    def pbins(x, y_p, y_ref, m):
        out = []
        for lo_, hi_, nm_ in zip(edges[:-1], edges[1:], lab):
            k = m & (x > lo_) & (x <= hi_)
            out.append({"bin": nm_, "n": int(k.sum()), "n_pair_median": med(y_p[k]), "ref_median": med(y_ref[k]),
                        "log2_ratio": med(lr(y_p[k], y_ref[k])),
                        "extra_n": med(wo.capped(y_p[k], CAP) - wo.capped(y_ref[k], CAP)),
                        "never": frac(~np.isfinite(y_p[k])), "never_ref": frac(~np.isfinite(y_ref[k]))})
        return out
    P2["vs_log_odds"] = {p: pbins(plo[p], npp(p), npp("flat"), pv) for p in priors}
    P2["vs_log_odds"]["learned (pooled)"] = pbins(np.concatenate([plo[p] for p in learned]),
                                                  np.concatenate([npp(p) for p in learned]),
                                                  np.concatenate([npp("flat")] * len(learned)),
                                                  np.concatenate([pv] * len(learned)))
    P2["vs_extra_log_odds"] = {p: pbins(plo[p] - plo[base], npp(p), npp(base), pv) for p in learned}
    P2["vs_extra_log_odds"]["learned (pooled)"] = pbins(np.concatenate([plo[p] - plo[base] for p in learned]),
                                                        np.concatenate([npp(p) for p in learned]),
                                                        np.concatenate([npp(base)] * len(learned)),
                                                        np.concatenate([pv] * len(learned)))
    P2["slope"] = {}
    for p in priors:
        a, b = npp(p), npp("flat")
        m = pv & np.isfinite(a) & np.isfinite(b) & (a > ns[0]) & (b > ns[0])
        if m.sum() > 5:
            yv = np.log2(a[m] / b[m])
            ts = theilslopes(yv, plo[p][m])
            P2["slope"][p] = {"n": int(m.sum()), "log2_ratio_per_nat": float(ts[0]),
                              "spearman": float(spearmanr(plo[p][m], yv)[0])}
    J["pairwise"] = P2
    for t in range(T):
        J["trajectories"][t]["conventional_lookalike"] = D["candidates"][conv[t]] if conv[t] >= 0 else None
        J["trajectories"][t]["pair_used"] = bool(pv[t])
        J["trajectories"][t]["pair_log_odds"] = {p: (float(plo[p][t]) if has[t] else None) for p in priors}
        J["trajectories"][t]["evidence_gap"] = [float(x) if np.isfinite(x) else None for x in dpair[:, t]]
        J["trajectories"][t]["n_pair"] = {f"{p}@{tau:g}": (float(NP[(p, tau)][t]) if np.isfinite(NP[(p, tau)][t])
                                                           else None) for (p, tau) in NP if pv[t]}
    with open(out_json, "w") as fh:
        json.dump(J, fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else None)

    # ---- markdown
    M = ["# Prior wash-out: how quickly do data overrule the learned prior?\n"]
    M.append("A reviewer may worry that a prior trained on published forms encodes publication convention. This test "
             "measures the cost of that convention in observations. True forms are real corpus forms chosen by their "
             f"{cfg['ref_prior']} log P (low, middle and high bands among the {D['n_real']} eligible real forms); "
             "for each, constants are drawn and one long dataset is simulated per noise level and replicate, and the "
             "first n points are the data at size n. Every candidate of the look-alike candidate set (design A) "
             "is scored by its Laplace log evidence at each n, and the posterior over the candidate set is computed "
             "under each learned prior, the symbol baseline sym0 and the flat prior (hsr.washout; "
             ".github/workflows/washout.yml). All priors are renormalised over the candidate set, so they are proper; "
             "tempering P^tau / Z (tau = 0 flat, 1 the prior) is the user's dial on prior influence.\n")
    M.append(f"n_half: the sample size from which the truth's posterior probability stays above 0.5 (interpolated in "
             f"log n between grid sizes; '>500' never by n = {ns[-1]}). n_MAP: the grid size from which the truth "
             f"stays the posterior mode. Evidence rival: the evidence-only posterior mode at the largest n where it "
             f"is not the truth (the form the truth overtakes last). Prior log-odds against the truth: "
             f"log P(rival) - log P(truth) under the prior (positive: the prior prefers the rival). Ratios and "
             f"differences of n count a '>500' as {CAP:.0f} and are medians over trajectories, paired on the same "
             f"data.\n")
    M.append("## Design\n")
    M.append(f"Candidates: {C} (look-alike design A, at most {D['config'].get('max_consts', 5)} constants). True forms: "
             f"{len(TF)}; noise levels {', '.join(f'{z:g}' for z in cfg['noise'])} (sd = noise x range of the curve); "
             f"{cfg['reps']} replicates (fresh constants and noise); {T} trajectories; sizes n = "
             f"{', '.join(map(str, ns))}. Priors: {', '.join(priors)} (run {cfg['run']}, trained on all training "
             f"sources). Evidence: {secs_s / 3600:.1f} CPU h at n <= {cfg['ns_small'][-1]} (every candidate) + "
             f"{secs_l / 3600:.1f} CPU h at n >= {cfg['ns_large'][0]} (screened candidates); GitHub Actions run "
             f"{run_id}.\n")
    M.append(f"| stratum | {cfg['ref_prior']} quantile band | log P range | eligible (novel) | chosen | novel chosen | "
             "not simulable |")
    M.append("|---|---|---|---|---|---|---|")
    for s in strata:
        sel = D["selection"][s]
        q = cfg["strata"][s]["q"]
        nn = sum(1 for t in TF if t["stratum"] == s and not t["seen"])
        M.append(f"| {s} | {q[0]:g}-{q[1]:g} | {sel['lp_range'][0]:.1f} to {sel['lp_range'][1]:.1f} | "
                 f"{sel['eligible']} ({sel['eligible_novel']}) | {sel['chosen']} | {nn} | {sel['not_simulable']} |")
    M.append("")
    kept = [v["kept"] for v in S["diag"].values()]
    mx = max((v["max_excluded_log_post"] for v in S["diag"].values() if v["max_excluded_log_post"] is not None),
             default=None)
    M.append(f"Screen for n >= {cfg['ns_large'][0]}: candidates with log posterior >= -{cfg['screen']['margin']:g} "
             f"at n = {S['screen_n']} on some trajectory of the form under some prior (flat; each prior at tau = 1 "
             f"and {max(taus):g}); kept per true form: median {np.median(kept):.0f}, max {max(kept)}; "
             f"{sum(v['capped'] for v in S['diag'].values())} forms capped at {cfg['screen']['max_keep']}; largest "
             f"excluded log posterior at n = {S['screen_n']}: {_f(mx, 1)}. True-form fit succeeded on "
             f"{100 * true_fit.mean():.1f}% of (trajectory, n) pairs (by n: "
             f"{', '.join(f'{100 * true_fit[i].mean():.0f}%' for i in range(N))}).\n")

    gl, gm, gh = strata[0], strata[len(strata) // 2], strata[-1]
    M.append("## Main result: the truth against its conventional look-alike\n")
    M.append(f"Conventional look-alike of a trajectory: among the candidates whose log evidence at n = {pc['n_ref']} is "
             f"within {pc['delta']:g} nats of the truth's or better (forms the data cannot yet tell from the truth), "
             f"the one {cfg['ref_prior']} likes best. The prior log-odds against the truth is log P(look-alike) - "
             "log P(truth) under each prior; positive when the prior prefers the look-alike (the reviewer's case: "
             "convention against the truth). n_pair: the n from which the truth's posterior odds against the "
             "look-alike stay above 1, i.e. the evidence gap d(n) = log evidence(truth) - log evidence(look-alike) "
             "exceeds the prior log-odds (interpolated in log n; '>500' not by n = 500; '5' already at n = 5). "
             "This is unaffected by the size of the candidate set and by the screen. Trajectories used: "
             f"{why['used']} of {T} ({why['no_lookalike_or_true_fit_failed']} without a look-alike or with a failed "
             f"true-form fit, {why['rival_missing_or_failed']} whose look-alike has no evidence at some n, mostly "
             f"screened out at n >= {cfg['ns_large'][0]}). The look-alike has no more constants than the truth on "
             f"{100 * P2['rival_same_consts_or_fewer']:.0f}% of them.\n")
    M.append(f"| stratum | prior | trajectories | log-odds against truth | share prior prefers look-alike | n_pair | "
             f"reversed by 500 | at n = {ns[0]} | log2 n vs flat | log2 n vs {base} | extra n vs {base} | "
             f"slower / faster than {base} |")
    M.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in strata + ["seen", "novel", "all"]:
        for p in plist:
            o = P2["by_stratum"][p]["0" if p == "flat" else "1"][g]
            M.append(f"| {g} | {p} | {o['n']} | {_f(o.get('log_odds_median'), 1)} | {_f(o.get('log_odds_pos'))} | "
                     f"{_fmt_n(o['n_pair_median'])} | {_f(o['overturned_500'])} | {_f(o['at_first_n'])} | "
                     f"{_f(o.get('log2_ratio_vs_flat'))} | {_f(o.get(f'log2_ratio_vs_{base}'))} | "
                     f"{_f(o.get(f'extra_n_vs_{base}'), 0)} | "
                     + (f"{_f(o.get(f'slower_vs_{base}'))} / {_f(o.get(f'faster_vs_{base}'))}" if p not in ("flat", base)
                        else "") + " |")
    M.append("")
    M.append("### Exchange rate: median evidence gap d(n) (nats) between the truth and its look-alike\n")
    M.append("A prior log-odds of k nats against the truth is overruled at the n where d(n) passes k.\n")
    M.append("| group | " + " | ".join(f"n={n}" for n in ns) + " |")
    M.append("|---|" + "---|" * N)
    for g in strata + ["all"]:
        M.append(f"| {g} | " + " | ".join(_f(v, 1) for v in P2["evidence_gap_median"][g]) + " |")
    M.append("")
    M.append("### Cost against the prior log-odds\n")
    M.append("Each (trajectory, prior) binned by the prior's log-odds against the truth; n_pair under the prior against "
             "the flat prior on the same pair and data.\n")
    M.append("| prior | log-odds bin | trajectories | n_pair (prior) | n_pair (flat) | log2 ratio | extra n | "
             "not reversed by 500 (prior / flat) |")
    M.append("|---|---|---|---|---|---|---|---|")
    for p in [base, cfg["ref_prior"], "learned (pooled)"]:
        for b in P2["vs_log_odds"][p]:
            if b["n"]:
                M.append(f"| {p} | {b['bin']} | {b['n']} | {_fmt_n(b['n_pair_median'])} | {_fmt_n(b['ref_median'])} | "
                         f"{_f(b['log2_ratio'])} | {_f(b['extra_n'], 0)} | {_f(b['never'])} / {_f(b['never_ref'])} |")
    M.append("")
    M.append(f"Against {base}: binned by the extra log-odds the learned prior puts against the truth beyond {base}'s.\n")
    M.append(f"| prior | extra log-odds bin | trajectories | n_pair (prior) | n_pair ({base}) | log2 ratio | extra n | "
             f"not reversed by 500 (prior / {base}) |")
    M.append("|---|---|---|---|---|---|---|---|")
    for p in [cfg["ref_prior"], "learned (pooled)"]:
        for b in P2["vs_extra_log_odds"][p]:
            if b["n"]:
                M.append(f"| {p} | {b['bin']} | {b['n']} | {_fmt_n(b['n_pair_median'])} | {_fmt_n(b['ref_median'])} | "
                         f"{_f(b['log2_ratio'])} | {_f(b['extra_n'], 0)} | {_f(b['never'])} / {_f(b['never_ref'])} |")
    M.append("")
    M.append(f"Slope (Theil-Sen) of log2(n_pair prior / n_pair flat) on the log-odds, over pairs where both cross after "
             f"n = {ns[0]} and by n = {ns[-1]}:\n")
    M.append("| prior | pairs | log2 ratio per nat | Spearman |")
    M.append("|---|---|---|---|")
    for p, v in P2["slope"].items():
        M.append(f"| {p} | {v['n']} | {v['log2_ratio_per_nat']:.3f} | {v['spearman']:.2f} |")
    M.append("")
    M.append("### Tempering the pairwise contest\n")
    M.append("P^tau / Z multiplies every prior log-odds by tau. n_pair medians by stratum; share reversed by 500; "
             "median log2 ratio against the flat prior.\n")
    M.append("| prior | tau | n_pair low | n_pair mid | n_pair high | reversed by 500 low | reversed by 500 high | "
             "log2 n vs flat low | log2 n vs flat high |")
    M.append("|---|---|---|---|---|---|---|---|---|")
    for p in [cfg["ref_prior"]] + [q for q in learned if q != cfg["ref_prior"]] + [base]:
        for tau in taus:
            o = P2["by_stratum"]["flat"]["0"] if tau == 0 else P2["by_stratum"][p][f"{tau:g}"]
            M.append(f"| {p} | {tau:g} | {_fmt_n(o[gl]['n_pair_median'])} | {_fmt_n(o[gm]['n_pair_median'])} | "
                     f"{_fmt_n(o[gh]['n_pair_median'])} | {_f(o[gl]['overturned_500'])} | {_f(o[gh]['overturned_500'])} | "
                     f"{_f(o[gl].get('log2_ratio_vs_flat', 0.0))} | {_f(o[gh].get('log2_ratio_vs_flat', 0.0))} |")
    M.append("")
    M.append("## Over the whole candidate set\n")
    M.append(f"Here the truth must beat all {C} candidates at once. Even the flat prior rarely gives it P > 0.5 by "
             f"n = {ns[-1]}, because many candidates (often the truth with extra constants) fit as well and lose "
             "only an Occam factor that grows like log n. Most n_half values are therefore censored; the "
             "posterior probabilities below show the trend. Caveat: at n >= "
             f"{cfg['ns_large'][0]} the candidate set is cut to the {cfg['screen']['max_keep']} best per form at "
             f"n = {S['screen_n']} (the cap bound for every form), so P(true) there is an upper bound.\n")
    M.append("### Wash-out sample size by stratum (tau = 1)\n")
    M.append("Medians over trajectories. log-odds: median prior log-odds against the truth (rival vs truth); "
             f"x vs flat / x vs {base}: median paired log2 ratio of n_half (positive: the prior needs more data); "
             f"slower / faster: fraction of trajectories with n_half more than 5% above / below {base}'s.\n")
    M.append(f"| stratum | prior | n_half | n_MAP | P>0.5 by 500 | log-odds | log2 x vs flat | log2 x vs {base} | "
             f"extra n vs {base} | slower / faster than {base} |")
    M.append("|---|---|---|---|---|---|---|---|---|---|")
    for g in strata + ["seen", "novel", "all"]:
        for p in plist:
            o = J["by_stratum"][p]["0" if p == "flat" else "1"][g]
            M.append(f"| {g} | {p} | {_fmt_n(o['n_half_median'])} | {_fmt_n(o['n_map_median'])} | "
                     f"{_f(o['overturned_500'])} | {_f(o.get('log_odds_median'), 1)} | "
                     f"{_f(o.get('log2_ratio_vs_flat'))} | {_f(o.get(f'log2_ratio_vs_{base}'))} | "
                     f"{_f(o.get(f'extra_n_vs_{base}'), 0)} | "
                     + (f"{_f(o.get(f'slower_vs_{base}'))} / {_f(o.get(f'faster_vs_{base}'))}" if p not in ("flat", base)
                        else "") + " |")
    M.append("")
    M.append("### By noise level (n_half median; P>0.5 by 500 in brackets)\n")
    M.append("| stratum, noise | " + " | ".join(plist) + " |")
    M.append("|---|" + "---|" * len(plist))
    for k, v in J["by_noise"].items():
        M.append(f"| {k} | " + " | ".join(f"{_fmt_n(v[p]['n_half_median'])} ({_f(v[p]['overturned_500'])})"
                                           for p in plist) + " |")
    M.append("")
    M.append("### Cost of convention against the prior log-odds\n")
    M.append("Each trajectory under each prior, binned by that prior's log-odds against the truth "
             "(log P(rival) - log P(truth)). n_half under the prior against the flat prior on the same data.\n")
    M.append("| prior | log-odds bin | trajectories | n_half (prior) | n_half (flat) | log2 ratio | extra n | "
             "never by 500 |")
    M.append("|---|---|---|---|---|---|---|---|")
    for p in [base, cfg["ref_prior"], "learned (pooled)"]:
        for b in J["vs_log_odds"][p]:
            if b["n"]:
                M.append(f"| {p} | {b['bin']} | {b['n']} | {_fmt_n(b['n_half_median'])} | {_fmt_n(b['ref_median'])} | "
                         f"{_f(b['log2_ratio'])} | {_f(b['extra_n'], 0)} | {_f(b['never'])} |")
    M.append("")
    M.append(f"Against {base}: binned by the extra log-odds the learned prior puts against the truth beyond "
             f"{base}'s (lo_prior - lo_{base}).\n")
    M.append(f"| prior | extra log-odds bin | trajectories | n_half (prior) | n_half ({base}) | log2 ratio | extra n | "
             "never by 500 |")
    M.append("|---|---|---|---|---|---|---|---|")
    for p in [cfg["ref_prior"], "learned (pooled)"]:
        for b in J["vs_extra_log_odds"][p]:
            if b["n"]:
                M.append(f"| {p} | {b['bin']} | {b['n']} | {_fmt_n(b['n_half_median'])} | {_fmt_n(b['ref_median'])} | "
                         f"{_f(b['log2_ratio'])} | {_f(b['extra_n'], 0)} | {_f(b['never'])} |")
    M.append("")
    M.append("Slope (Theil-Sen) of log2(n_half prior / n_half flat) on the prior log-odds, over trajectories where "
             f"both cross after n = {ns[0]}:\n")
    M.append("| prior | trajectories | log2 ratio per nat | Spearman |")
    M.append("|---|---|---|---|")
    for p, v in J["slope"].items():
        M.append(f"| {p} | {v['n']} | {v['log2_ratio_per_nat']:.3f} | {v['spearman']:.2f} |")
    M.append("")
    M.append("### Tempering: the user's dial\n")
    M.append("P_tau = P^tau / Z over the candidate set (tau = 0: flat; 1: the prior; > 1 sharper). Tempering "
             "multiplies every prior log-odds by tau. n_half medians by stratum; x vs flat: median log2 ratio of "
             "n_half against the flat prior (low: cost; high: negative = saving).\n")
    M.append("| prior | tau | n_half low | n_half mid | n_half high | P>0.5 by 500 low | P>0.5 by 500 high | "
             "log2 x vs flat low | log2 x vs flat high | mean P(true) n=20 low | mean P(true) n=20 high |")
    M.append("|---|---|---|---|---|---|---|---|---|---|---|")
    i20 = ns.index(20) if 20 in ns else 0
    gl, gm, gh = strata[0], strata[len(strata) // 2], strata[-1]
    for p in [cfg["ref_prior"]] + [q for q in learned if q != cfg["ref_prior"]] + [base]:
        for tau in taus:
            key = "flat" if tau == 0 else p
            o = J["by_stratum"][key]["0" if tau == 0 else f"{tau:g}"]
            M.append(f"| {p} | {tau:g} | {_fmt_n(o[gl]['n_half_median'])} | {_fmt_n(o[gm]['n_half_median'])} | "
                     f"{_fmt_n(o[gh]['n_half_median'])} | {_f(o[gl]['overturned_500'])} | {_f(o[gh]['overturned_500'])} | "
                     f"{_f(o[gl].get('log2_ratio_vs_flat', 0.0))} | {_f(o[gh].get('log2_ratio_vs_flat', 0.0))} | "
                     f"{_f(o[gl]['p_true_by_n'][i20], 3)} | {_f(o[gh]['p_true_by_n'][i20], 3)} |")
    M.append("")
    M.append("### Posterior probability of the truth against n (mean over trajectories, tau = 1)\n")
    M.append("| stratum | prior | " + " | ".join(f"n={n}" for n in ns) + " |")
    M.append("|---|---|" + "---|" * N)
    for g in strata:
        for p in plist:
            o = J["by_stratum"][p]["0" if p == "flat" else "1"][g]
            M.append(f"| {g} | {p} | " + " | ".join(_f(v, 3) for v in o["p_true_by_n"]) + " |")
    M.append("")
    M.append("## Sensitivity: functionally equivalent forms\n")
    M.append(f"Candidates with as many constants as the truth whose log evidence is within {cfg['equiv_tol']:g} nats "
             f"of the truth's at every n >= {cfg['ns_large'][0]} on every trajectory of the form are counted as the "
             f"truth (reparametrisations the canonicaliser does not merge). {sum(v > 0 for v in n_equiv.values())} of "
             f"{len(n_equiv)} true forms have such equivalents ({sum(n_equiv.values())} in all). n_half medians "
             "(P>0.5 by 500):\n")
    M.append("| group | " + " | ".join(plist) + " |")
    M.append("|---|" + "---|" * len(plist))
    for g in strata + ["all"]:
        M.append(f"| {g} | " + " | ".join(f"{_fmt_n(J['equiv_class'][p][g]['n_half_median'])} "
                                          f"({_f(J['equiv_class'][p][g]['overturned_500'])})" for p in plist) + " |")
    M.append("")
    M.append("## True forms\n")
    M.append(f"| stratum | form | seen | constants | log P {cfg['ref_prior']} | log P {base} | quantile | "
             "equivalents | n_half flat / sym0 / ref (median over trajectories) |")
    M.append("|---|---|---|---|---|---|---|---|---|")
    for f, t in enumerate(TF):
        m = form == f
        M.append(f"| {t['stratum']} | `{t['key']}` | {'yes' if t['seen'] else 'no'} | {t['n_consts']} | "
                 f"{t['lp'][cfg['ref_prior']]:.1f} | {t['lp'][base]:.1f} | {t['lp_quantile_ref']:.2f} | {n_equiv[f]} | "
                 f"{_fmt_n(med(nh('flat')[m]))} / {_fmt_n(med(nh(base)[m]))} / {_fmt_n(med(nh(cfg['ref_prior'])[m]))} |")
    M.append("")
    with open(out_md, "w") as fh:
        fh.write("\n".join(M))

    # ---- figure
    _figure(fig_stem, J, P2, ns, strata, cfg, plo, npp, pv, base, taus, CAP)


def _figure(stem, J, P2, ns, strata, cfg, plo, npp, pv, base, taus, CAP):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = cfg["ref_prior"]
    col = {"flat": "#52514e", base: "#eb6834", ref: "#2a78d6"}
    scol = {strata[0]: "#eb6834", strata[-1]: "#2a78d6"}
    if len(strata) > 2:
        scol[strata[len(strata) // 2]] = "#1baf7a"
    ls = {strata[0]: "-", strata[-1]: "--"}
    if len(strata) > 2:
        ls[strata[len(strata) // 2]] = ":"
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    a = ax[0]
    for s in strata:
        a.plot(ns, P2["evidence_gap_median"][s], color=scol[s], lw=2, marker="o", ms=4, label=s)
        lo_med = P2["by_stratum"][ref]["1"][s]["log_odds_median"]
        if lo_med is not None:
            a.axhline(lo_med, color=scol[s], lw=1, ls=":")
    a.axhline(0, color="#c3c2b7", lw=1)
    a.set_xscale("log")
    a.set_xlabel("n (observations)")
    a.set_ylabel("median evidence gap, truth - look-alike (nats)")
    a.set_title(f"(a) data vs prior ({ref} log-odds dotted)")
    a.legend(fontsize=7, frameon=False, title="stratum", title_fontsize=7)
    a = ax[1]
    x = plo[ref][pv]
    yp, yf = npp(ref)[pv], npp("flat")[pv]
    y = np.log2(wo.capped(yp, CAP) / wo.capped(yf, CAP))
    cens = ~np.isfinite(yp)
    a.axhline(0, color="#c3c2b7", lw=1)
    a.axvline(0, color="#c3c2b7", lw=1)
    a.scatter(x[~cens], y[~cens], s=12, color=col[ref], alpha=0.6, label="reversed by 500")
    a.scatter(x[cens], y[cens], s=14, facecolors="none", edgecolors=col[ref], alpha=0.8,
              label=f"not reversed by {ns[-1]} (counted as {CAP:.0f})")
    a.set_xlabel(f"prior log-odds against the truth ({ref}, nats)")
    a.set_ylabel("log2 n_pair (prior) / n_pair (flat)")
    a.set_title("(b) cost (+) or saving (-) in observations")
    a.legend(fontsize=7, frameon=False)
    a = ax[2]
    for p in ["flat", base, ref]:
        o = P2["by_stratum"][p]["0" if p == "flat" else "1"]
        a.plot(range(len(strata)), [o[s]["n_pair_median"] for s in strata], color=col[p], lw=2, marker="o", ms=5,
               label=p)
    a.set_xticks(range(len(strata)), [f"{s} prior" for s in strata])
    a.set_yscale("log")
    a.set_ylabel("median n for the truth to beat its look-alike")
    a.set_title("(c) by prior stratum of the truth")
    a.legend(fontsize=7, frameon=False)
    a = ax[3]
    for s in strata:
        v = []
        for tau in taus:
            o = P2["by_stratum"]["flat"]["0"] if tau == 0 else P2["by_stratum"][ref][f"{tau:g}"]
            v.append(o[s]["n_pair_median"])
        a.plot(taus, v, color=scol[s], ls=ls.get(s, "-"), marker="o", ms=4, lw=2, label=s)
    a.set_yscale("log")
    a.set_xlabel("tau (tempered prior P^tau / Z)")
    a.set_ylabel("median n for the truth to beat its look-alike")
    a.set_title(f"(d) tempering {ref}")
    a.legend(fontsize=7, frameon=False, title="stratum", title_fontsize=7)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=150)


if __name__ == "__main__":
    {"design": design, "small": small, "screen": screen, "large": large, "report": report}[sys.argv[1]](*sys.argv[2:])

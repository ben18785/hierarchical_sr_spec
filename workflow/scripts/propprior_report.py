"""Report for the property-tilted priors (rule propprior_report; hsr.propprior).

P_beta(T) = P_tree(T) exp(beta . phi(T)) / Z(beta). For each property model
(positive: the ten properties at positive constants; signed: those plus the
ten at random-sign constants), base tree prior and source weighting:

  * beta is fitted on the leave-one-source-out (LOSO) runs: maximise the mean
    over left-out sources of the mean log P_beta per (finite) model-form pair
    of that source, with each run's own Z^ from sample set A, minus a small
    ridge (config propprior.ridge). Honest LOSO score of a source: beta
    refitted without that source, its Z^ from the independent sample set B.
    The refits are also the jackknife over sources for beta's uncertainty.
  * The full-LOSO beta is then applied, untouched, to the hold-out sources and
    mechanism classes (runs mechholdout_<w>) and the temporal hold-outs
    (temporal_<Y>_<w>), with each run's prior and Z^ from set B.
  * Look-alike test: P_beta renormalised over each dataset's candidate set
    (Z cancels), on the committed evidence shards.

    python propprior_steps.py report out.md out.json spec.json
"""
import copy
import json
import os

import numpy as np

from hsr import propprior as pp
from hsr.gap_diagnostics import mean as _mean
from hsr.gap_diagnostics import ols_novel

from propprior_steps import _load

MODELS = {"positive": pp.PROPS, "signed": pp.PROPS + pp.PROPS_S}


PHI_TOL = 4 / 64   # largest platform difference tolerated in a fraction-of-draws property (sin forms)

def _f(x, nd=2):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _pm(x, se, nd=2):
    return f"{x:.{nd}f} ± {se:.{nd}f}"


class Run:
    """One comparison run under one base prior: test pairs (log P, phi, seen,
    labels, nodes) and the two forward-sample sets."""

    def __init__(self, input_path, sample_path):
        I = _load(input_path)
        S = _load(sample_path)
        self.name = os.path.basename(input_path).split(".")[0]
        self.I, self.S = I, S
        self.names = list(S["props"])
        d = len(self.names)
        sup = I["support"]
        self.support = sup
        self.sup_idx = {k: i for i, k in enumerate(sup)}
        self.lp_sup = np.array([-np.inf if v is None else v for v in S["logp_support"]], float)
        self.phi_sup = np.array([np.zeros(d) if v is None else v for v in S["phi_support"]], float)
        ti = np.array(I["test"], int)
        self.lp, self.phi = self.lp_sup[ti], self.phi_sup[ti]
        self.novel = np.array(I["novel"], bool)
        self.seen = ~self.novel
        self.labels = np.array(I["test_labels"] if I.get("test_labels") else [I["source"]] * len(ti)).astype(str)
        self.nodes = np.array([len(I["trees"][i].split(" ")) if I["trees"][i] else np.nan for i in ti], float)
        self.train_phi = self.phi_sup[np.array(I["train"], int)]
        self.sets = {k: (np.array(v["phi"], float).reshape(-1, d), np.array(v["counts"], float))
                     for k, v in S["samples"].items()}
        self.n_none = {k: v["n_none"] for k, v in S["samples"].items()}

    def view(self, names):
        """The run with phi restricted to the properties ``names``."""
        ix = [self.names.index(n) for n in names]
        v = copy.copy(self)
        v.names = list(names)
        v.phi_sup, v.phi, v.train_phi = self.phi_sup[:, ix], self.phi[:, ix], self.train_phi[:, ix]
        v.sets = {k: (P[:, ix], c) for k, (P, c) in self.sets.items()}
        return v

    def group(self, set_="A"):
        Phi, c = self.sets[set_]
        return {"lp": self.lp, "phi": self.phi, "Phi": Phi, "counts": c}

    def logz(self, beta, set_="B"):
        return pp.z_stats(beta, *self.sets[set_])

    def tilted(self, beta, set_="B"):
        return pp.tilt_logp(self.lp, self.phi, beta, self.logz(beta, set_)["log_z"])


def metrics(y, run, mask):
    seen, nov = run.seen & mask, run.novel & mask
    out = {"all": _mean(y[mask]), "seen": _mean(y[seen]), "novel": _mean(y[nov]),
           "n": int(mask.sum()), "n_seen": int(seen.sum()), "n_novel": int(nov.sum())}
    ok = mask & np.isfinite(y) & np.isfinite(run.nodes)
    if (ok & run.novel).sum() >= 3 and (ok & run.seen).sum() >= 3:
        out["novel_penalty_fixed_size"] = ols_novel(y[ok], run.nodes[ok], run.novel[ok])[1]
    return out


def compare(run, beta, mask):
    """Base and tilted metrics, and the Monte Carlo error of the shift (log Z^ from set B)."""
    base = metrics(run.lp, run, mask)
    z = run.logz(beta, "B")
    tl = metrics(run.tilted(beta, "B"), run, mask)
    return {"base": base, "tilted": tl, "log_z_B": z, "log_z_A": run.logz(beta, "A")["log_z"],
            "gain": {k: (tl[k] - base[k]) if tl.get(k) is not None and base.get(k) is not None else None
                     for k in ("all", "seen", "novel")}}


def fit_prior(loso, ridge):
    """Full-LOSO beta, per-source refits (jackknife) and honest LOSO scores."""
    names = list(loso)
    groups = {s: loso[s].group("A") for s in names}
    beta, obj = pp.fit_beta([groups[s] for s in names], ridge)
    obj0 = pp.objective(np.zeros_like(beta), [groups[s] for s in names], 0.0)[0]
    jack, honest = {}, {}
    for s in names:
        b, _ = pp.fit_beta([groups[t] for t in names if t != s], ridge)
        jack[s] = b
        honest[s] = compare(loso[s], b, np.ones(len(loso[s].lp), bool))
    J = np.array([jack[s] for s in names])
    n = len(names)
    se = np.sqrt((n - 1) / n * ((J - J.mean(axis=0)) ** 2).sum(axis=0))
    return {"beta": beta.tolist(), "beta_se_jackknife": se.tolist(), "objective": obj, "objective_beta0": obj0,
            "jackknife": {s: b.tolist() for s, b in jack.items()}, "honest": honest}


def _profile(Phi, counts=None):
    if not len(Phi):
        return np.full(Phi.shape[1], np.nan)
    if counts is None:
        return Phi.mean(axis=0)
    return (counts[:, None] * Phi).sum(axis=0) / counts.sum()


def _is_mech(labels):
    return np.char.startswith(labels, "mech_")


def evaluate_model(runs, names, S, ridge):
    """fits, evaluations and Monte Carlo diagnostics of one property model."""
    out = {"props": list(names), "fits": {}, "eval": {}, "mc": {}}
    for (p, w), (loso, mech, temporal) in runs.items():
        loso = {s: r.view(names) for s, r in loso.items()}
        mech = mech.view(names)
        temporal = {c: r.view(names) for c, r in temporal.items()}
        F = fit_prior(loso, ridge)
        out["fits"].setdefault(p, {})[w] = F
        beta = np.array(F["beta"])
        ev = {"holdouts_all": compare(mech, beta, ~_is_mech(mech.labels))}
        for h in S["holdouts"]:
            ev[h] = compare(mech, beta, mech.labels == h)
        for c in S["mech_classes"]:
            ev[f"mech_{c}"] = compare(mech, beta, mech.labels == f"mech_{c}")
        for c, r in temporal.items():
            ev[f"temporal_{c}"] = compare(r, beta, np.ones(len(r.lp), bool))
        out["eval"].setdefault(p, {})[w] = ev
        mc = {}
        for r in [mech, *temporal.values()]:
            zB, zA = r.logz(beta, "B"), r.logz(beta, "A")
            mc[r.name] = {"log_z_B": zB["log_z"], "se_B": zB["se"], "ess_B": zB["ess"], "n_B": zB["n"],
                          "log_z_A": zA["log_z"], "abs_A_minus_B": abs(zA["log_z"] - zB["log_z"]),
                          "frac_outside_B": r.n_none["B"] / zB["n"]}
        out["mc"].setdefault(p, {})[w] = mc
    return out


def report(out_md, out_json, spec_path):
    if spec_path.lstrip().startswith("{"):
        S = json.loads(spec_path)
    else:
        with open(spec_path) as fh:
            S = json.load(fh)
    run_id = open(S["run_id"]).read().strip() if S.get("run_id") and os.path.exists(S["run_id"]) else ""
    priors, weightings = S["priors"], S["weightings"]
    ridge = float(S["ridge"])
    cutoffs = [str(c) for c in S["cutoffs"]]

    def run(r, p):
        return Run(os.path.join(S["inputs_dir"], f"{r}.json.xz"), os.path.join(S["samples_dir"], r, f"{p}.json.gz"))

    runs, phi_ref, phi_diff = {}, {}, {}
    res = {"priors": priors, "weightings": weightings, "ridge": ridge, "run_id": run_id, "n_samples": S["n_samples"],
           "models": {}, "profiles": {}, "checks": {}, "sample_diag": {}}
    for p in priors:
        for w in weightings:
            loso = {s: run(f"loso_{s}_{w}", p) for s in S["loso_sources"]}
            mech = run(f"mechholdout_{w}", p)
            temporal = {c: run(f"temporal_{c}_{w}", p) for c in cutoffs}
            runs[(p, w)] = (loso, mech, temporal)
            res["phi_config"] = mech.S["phi_config"]
            res["props"] = mech.names
            allr = [mech, *temporal.values(), *loso.values()]
            for r in allr:      # phi of a support form must not depend on the job ...
                for k, v in zip(r.support, r.phi_sup):
                    if k in phi_ref and not np.allclose(phi_ref[k], v, atol=1e-6):
                        # ... except through the platform's libm: sin of ~1e32 (the limit probes at
                        # x = 1e16) differs between runner CPUs, moving a few of the constant draws.
                        # Each job's Z and scores use its own phi, so each fit stays consistent.
                        d = float(np.max(np.abs(np.asarray(phi_ref[k]) - np.asarray(v))))
                        if "sin" not in k or d > PHI_TOL:
                            raise ValueError(f"phi of {k} differs between jobs (max {d})")
                        phi_diff[k] = max(phi_diff.get(k, 0.0), d)
                    phi_ref.setdefault(k, v)
            res["sample_diag"].setdefault(p, {})[w] = {
                r.name: {"fit_seconds": r.S.get("fit_seconds"), "sample_seconds": r.S.get("sample_seconds"),
                         "distinct_A": len(r.S["samples"]["A"]["keys"]), "outside_A": r.n_none["A"]} for r in allr}
            hm = ~_is_mech(mech.labels)
            prof = {"training pairs": _profile(mech.train_phi),
                    "P_tree samples (B)": _profile(*mech.sets["B"]),
                    "hold-out seen pairs": _profile(mech.phi[hm & mech.seen]),
                    "hold-out novel pairs": _profile(mech.phi[hm & mech.novel])}
            for c in S["mech_classes"]:
                prof[f"mech_{c} pairs"] = _profile(mech.phi[mech.labels == f"mech_{c}"])
            for c, r in temporal.items():
                prof[f"temporal {c} seen pairs"] = _profile(r.phi[r.seen])
                prof[f"temporal {c} novel pairs"] = _profile(r.phi[r.novel])
            res["profiles"].setdefault(p, {})[w] = {k: v.tolist() for k, v in prof.items()}
            res["checks"].setdefault(p, {})[w] = check_scores(allr, p, S.get("check", {}))
    res["phi_platform_diffs"] = {"n_forms": len(phi_diff), "n_support": len(phi_ref),
                                 "max": max(phi_diff.values(), default=0.0)}
    for m, names in MODELS.items():
        if all(n in res["props"] for n in names):
            res["models"][m] = evaluate_model(runs, names, S, ridge)
    la = S.get("lookalike")
    if la:
        for m, M in res["models"].items():
            M["lookalike"] = lookalike(la, priors, weightings, M, runs, M["props"])
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    write_md(out_md, res, S)


def check_scores(allr, p, check):
    """Base log P of the retrained prior against the committed run scores."""
    chk = {}
    for r in allr:
        d = check.get(r.name)
        if not d:
            continue
        f = os.path.join(d["dir"], d["files"][p])
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            ref = json.load(fh)["logprior"][p][0]
        with open(os.path.join(d["dir"], "folds.json")) as fh:
            rsup = json.load(fh)["support"]
        refd = dict(zip(rsup, ref))
        diffs = [abs(a - refd[k]) for k, a in zip(r.support, r.lp_sup) if np.isfinite(a) and refd.get(k) is not None]
        miss = sum(1 for k, a in zip(r.support, r.lp_sup) if np.isfinite(a) != (refd.get(k) is not None))
        chk[r.name] = {"max_abs_diff": float(max(diffs)) if diffs else None, "n": len(diffs),
                       "n_finite_mismatch": miss}
    return chk


def lookalike(la, priors, weightings, M, runs, names):
    from lookalike_steps import Design
    out = {}
    deltas = [float(x) for x in la["deltas"]]
    tc_ = str(la["temporal_cutoff"])
    for sd in la["designs"]:
        d = Design(sd, None)
        cands = d.DES["candidates"]
        in_t = np.array(d.DES["in_temporal"], bool)
        t_keys = [k for k, b in zip(cands, in_t) if b]
        o = {"title": d.title, "run_id": d.run_id, "n_datasets": len(d.meta), "n_candidates": d.n_cand,
             "summary": {}}
        for w in weightings:
            arr = {("m", "flat"): np.zeros(len(cands)), ("t", "flat"): np.zeros(len(t_keys))}
            for p in priors:
                _, mech, temporal = runs[(p, w)]
                beta = np.array(M["fits"][p][w]["beta"])
                for kind, r, keys in (("m", mech.view(names), cands), ("t", temporal[tc_].view(names), t_keys)):
                    ix = [r.sup_idx.get(k) for k in keys]
                    if any(i is None for i in ix):
                        raise ValueError(f"look-alike candidates missing from {r.name}")
                    lp = r.lp_sup[ix]
                    arr[(kind, p)] = lp
                    arr[(kind, p + " + phi")] = lp + r.phi_sup[ix] @ beta
            qs = ["flat"] + [q for p in priors for q in (p, p + " + phi")]
            o["summary"][w] = {q: d.summaries(d.rows(arr, q, deltas), deltas) for q in qs}
        out[sd["name"]] = o
    return out


# -------------------------------------------------------------------- markdown
def _beta_md(L, M, priors, weightings):
    props = M["props"]
    for w in weightings:
        L += [f"{w} weighting:", ""]
        for lo in range(0, len(props), 10):
            ps = props[lo:lo + 10]
            L += ["| prior | " + " | ".join(ps) + " |", "|---|" + "---|" * len(ps)]
            for p in priors:
                f = M["fits"][p][w]
                L.append(f"| {p} | " + " | ".join(_pm(b, s) for b, s in zip(f["beta"][lo:lo + 10],
                                                                           f["beta_se_jackknife"][lo:lo + 10])) + " |")
            L.append("")


def _loso_md(L, M, priors, weightings):
    L += ["| prior | weighting | base | tilted (honest) | gain | gain seen | gain novel | in-sample gain |",
          "|---|---|---|---|---|---|---|---|"]
    for p in priors:
        for w in weightings:
            f = M["fits"][p][w]
            h = f["honest"]
            base = np.mean([v["base"]["all"] for v in h.values()])
            til = np.mean([v["tilted"]["all"] for v in h.values()])
            gs = [v["gain"]["seen"] for v in h.values() if v["gain"]["seen"] is not None]
            gn = [v["gain"]["novel"] for v in h.values() if v["gain"]["novel"] is not None]
            L.append(f"| {p} | {w} | {_f(base)} | {_f(til)} | {_f(til - base)} | {_f(np.mean(gs))} | "
                     f"{_f(np.mean(gn))} | {_f(f['objective'] - f['objective_beta0'])} |")
    L.append("")


def _sets(S):
    return ([("holdouts_all", "all hold-out sources")] + [(h, h) for h in S["holdouts"]] +
            [(f"mech_{c}", f"mechanisms: {c}") for c in S["mech_classes"]] +
            [(f"temporal_{c}", f"temporal {c}") for c in S["cutoffs"]])


def _eval_md(L, M, priors, w, S, full=True):
    L += ["| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | "
          "novel penalty base -> tilted | MC se |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, title in _sets(S):
        for p in priors:
            e = M["eval"][p][w][key]
            b, t, g = e["base"], e["tilted"], e["gain"]
            pen = ""
            if "novel_penalty_fixed_size" in b and "novel_penalty_fixed_size" in t:
                pen = f"{_f(b['novel_penalty_fixed_size'])} -> {_f(t['novel_penalty_fixed_size'])}"
            L.append(f"| {title} | {p} | {b['n']} ({b['n_novel']}) | {_f(b['all'])} -> {_f(t['all'])} | "
                     f"{_f(b['seen'])} -> {_f(t['seen'])} | {_f(b['novel'])} -> {_f(t['novel'])} | "
                     f"{_f(g['all'])} | {_f(g['seen'])} | {_f(g['novel'])} | {pen} | {_f(e['log_z_B']['se'], 3)} |")
    L.append("")


def _la_md(L, M, weightings):
    for dn, o in M["lookalike"].items():
        L += [f"#### {o['title']} (evidence: Actions run {o['run_id']})", ""]
        for w in weightings:
            L += [f"{w} weighting:", "",
                  "| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for q, sm in o["summary"][w].items():
                a, s_, n_ = sm["all"], sm["seen"], sm["novel"]
                L.append(f"| {q} | {_f(a['p_post'], 3)} | {_f(s_['p_post'], 3)} | {_f(n_['p_post'], 3)} | "
                         f"{_f(a['map'], 3)} | {_f(s_['map'], 3)} | {_f(n_['map'], 3)} | "
                         f"{_f(s_['log_p_post'])} | {_f(n_['log_p_post'])} |")
            L.append("")


def write_md(out_md, res, S):
    priors, weightings = res["priors"], res["weightings"]
    pc = res["phi_config"]
    w0 = weightings[0]
    L = ["# Property-tilted priors", "",
         "Biological and ecological forms share semantic properties (positive, monotone, saturating, finite at "
         "x -> 0, ...) more than syntax. The tilted prior over coded trees (hsr.propprior)", "",
         "    P_beta(T) = P_tree(T) exp(beta . phi(T)) / Z(beta),    Z(beta) = E_{P_tree}[exp(beta . phi(T))]", "",
         "with phi(T) in [0, 1]^d is proper for every beta (exp(-|beta|_1) <= Z <= exp(|beta|_1); beta = 0 is "
         "P_tree). Base priors P_tree: " + ", ".join(priors) + ", each retrained on GitHub Actions on exactly the "
         "training forms, weighting and seed of the committed runs (see Checks). Z is estimated by Monte Carlo from "
         f"forward samples of P_tree at the run's test source: two independent sets of {res['n_samples']} samples "
         "per run, A for fitting beta and B for every reported score, so beta is not tuned to the Monte Carlo noise "
         "in the reported log Z. Samples outside the one-variable space (fnprior's second variable) or over "
         f"{pc['max_nodes']} nodes count with phi = 0. Scores are raw log P per model-form pair in nats, as in "
         "holdout.md. Built by `snakemake --use-conda --cores 1 propprior` from the Actions artifacts "
         f"(run {res['run_id']}).", ""]
    L += ["## The properties", "",
          f"phi_k(T) = fraction of {pc['n_draws']} constant draws for which property k holds. Magnitudes log-uniform "
          f"on [{pc['c_lo']}, {pc['c_hi']}] (one fixed set of draws for every tree; each constant leaf of the tree "
          f"is its own constant, as the tree prior sees it); x on {pc['n_x']} log-spaced points on [{pc['x_lo']}, "
          f"{pc['x_hi']}] and probe points towards 0 (1e-4 ... 1e-16) and infinity (1e4 ... 1e16); s = median |f| "
          f"on the grid, tol = {pc['tol']}. Ten properties at positive constants; the same ten with suffix _s at the "
          "same magnitudes with random signs (each constant negative with probability 1/2), because corpus keys "
          "absorb signs into constants (c0*exp(c1*x1) is usually a decay). Model positive: the first ten; model "
          "signed: all twenty. Definitions: hsr/propprior.py.", "",
          "| property | holds for a draw when |", "|---|---|",
          "| varies | finite on the grid and not constant |",
          "| finite | real and finite on the grid; no denominator, and no base of a negative power, is zero or "
          "changes sign there (no pole) |",
          "| positive | finite and f > 0 on the grid |",
          "| monotone | varies and f is non-decreasing or non-increasing on the grid |",
          "| unimodal | varies and the steps of f change sign exactly once (one interior extremum) |",
          "| saturating | monotone, \\|f\\| non-decreasing, and a finite nonzero limit at infinity |",
          "| lim0 | finite limit as x -> 0+ (f(1e-12), f(1e-16) agree to tol (\\|f\\| + s)) |",
          "| zero0 | lim0 and f -> 0 (f falls at least tenfold from x = 1e-4 to 1e-16) |",
          "| liminf | finite limit as x -> infinity (f(1e12), f(1e16) agree to tol (\\|f\\| + s)) |",
          f"| polygrowth | at most polynomial growth: log-log slope of \\|f\\| from 1e4 to 1e8 <= {pc['slope_max']} |",
          ""]
    props = res["props"]
    L += ["## Property profiles", "",
          f"Mean phi per model-form pair ({w0} weighting; P_tree samples: forward samples (set B) of each base "
          "prior trained on all training sources, at the hold-out test source).", ""]
    for lo in range(0, len(props), 10):
        ps = props[lo:lo + 10]
        L += ["| set | " + " | ".join(ps) + " |", "|---|" + "---|" * len(ps)]
        prof = res["profiles"][priors[0]][w0]
        for k, v in prof.items():
            if k != "P_tree samples (B)":
                L.append(f"| {k} | " + " | ".join(_f(x) for x in v[lo:lo + 10]) + " |")
        for p in priors:
            v = res["profiles"][p][w0]["P_tree samples (B)"]
            L.append(f"| {p} samples | " + " | ".join(_f(x) for x in v[lo:lo + 10]) + " |")
        L.append("")
    for m, M in res["models"].items():
        L += [f"## Model {m} ({len(M['props'])} properties)", "",
              "### Fitted beta (LOSO)", "",
              "beta maximises the mean over the 12 left-out sources of the mean log P_beta per pair (Z^ from set A), "
              f"minus {res['ridge']} |beta|^2. ± : jackknife standard error over sources (beta refitted with each "
              "source left out). Positive beta_k raises forms with property k. Correlated properties (e.g. varies "
              "and finite) share weight, so single coefficients are less stable than their sum.", ""]
        _beta_md(L, M, priors, weightings)
        L += ["### Leave-one-source-out", "",
              "Honest LOSO: each left-out source scored with beta fitted on the other 11 sources and its own Z^ (set "
              "B); mean over sources of the mean log P per pair. Gain seen / novel: mean over sources with such pairs "
              "of (tilted - base) on that subset. In-sample: the fitting objective at the full beta minus at beta = 0 "
              "(set A, ridge included).", ""]
        _loso_md(L, M, priors, weightings)
        if m == "positive":
            L += [f"Per source ({w0} weighting; base -> tilted (gain seen / gain novel)):", "",
                  "| source | pairs | novel | " + " | ".join(priors) + " |", "|---|---|---|" + "---|" * len(priors)]
            for s in S["loso_sources"]:
                h0 = M["fits"][priors[0]][w0]["honest"][s]
                cells = []
                for p in priors:
                    h = M["fits"][p][w0]["honest"][s]
                    cells.append(f"{_f(h['base']['all'])} -> {_f(h['tilted']['all'])} ({_f(h['gain']['seen'])} / "
                                 f"{_f(h['gain']['novel'])})")
                L.append(f"| {s} | {h0['base']['n']} | {h0['base']['n_novel']} | " + " | ".join(cells) + " |")
            L.append("")
        L += ["### Hold-out sources, mechanism-derived forms and temporal hold-out", "",
              "Mean raw log P per model-form pair (finite pairs), base -> tilted with the full-LOSO beta; gain = "
              "tilted - base = beta . (mean phi of the pairs) - log Z^(beta), whose only Monte Carlo error is that "
              "of log Z^ (MC se, set B). Novel penalty: OLS coefficient of the novel indicator at fixed node count.",
              ""]
        for w in weightings:
            L += [f"{w} weighting:", ""]
            _eval_md(L, M, priors, w, S)
        L += ["### Monte Carlo error of log Z", "",
              "At the fitted beta: log Z^ from set B with its delta-method standard error, the effective sample size "
              "of the tilted weights, |log Z^_A - log Z^_B| (two independent estimates) and the fraction of samples "
              "outside the space. An error in log Z^ shifts every form of a run by the same amount: it moves mean "
              "scores but not rankings within a run, and it cancels in the look-alike test.", "",
              "| prior | weighting | run | log Z^_B | se | ESS / N | abs(A - B) | outside |",
              "|---|---|---|---|---|---|---|---|"]
        for p in priors:
            for w in weightings:
                for r, mc in M["mc"][p][w].items():
                    L.append(f"| {p} | {w} | {r} | {_f(mc['log_z_B'], 3)} | {_f(mc['se_B'], 3)} | "
                             f"{mc['ess_B']:.0f} / {mc['n_B']:.0f} | {_f(mc['abs_A_minus_B'], 3)} | "
                             f"{mc['frac_outside_B']:.3f} |")
        L.append("")
        if "lookalike" in M:
            L += ["### Look-alike test", "",
                  "Committed designs and evidence shards (lookalike.md); P_beta renormalised over each dataset's "
                  "candidate set (Z cancels), with the full-LOSO beta of the same weighting. P(true): mean posterior "
                  "probability of the truth over the candidate set; MAP: fraction of datasets where the truth is the "
                  "posterior mode; log P(true): mean over datasets where the true-form fit succeeded.", ""]
            _la_md(L, M, weightings)
    L += ["## Checks", "",
          "Base log P of the Actions retraining against the committed run scores (every support form of each run "
          "with a committed score file; same training list, weighting and seed as hpyv_score.py / "
          "fnprior_score.py). finite mismatch: forms finite in one and not the other.", "",
          "| prior | weighting | runs compared | max abs difference (nats) | finite mismatch |", "|---|---|---|---|---|"]
    for p in priors:
        for w in weightings:
            c = res["checks"][p][w]
            mx = [v["max_abs_diff"] for v in c.values() if v["max_abs_diff"] is not None]
            mm = sum(v["n_finite_mismatch"] for v in c.values())
            L.append(f"| {p} | {w} | {len(c)} | {_f(max(mx), 6) if mx else ''} | {mm} |")
    pd = res.get("phi_platform_diffs", {})
    L += ["", f"phi of a support form is the same in every job except for {pd.get('n_forms', 0)} of "
          f"{pd.get('n_support', 0)} forms, all containing sin, where up to {round(pd.get('max', 0) * 64)} of the 64 "
          "constant draws differ in a limit property: sin at the probe x = 1e16 (arguments near 1e32) differs "
          "between runner CPUs. Each job's Z^ and scores use its own phi, so every fit is self-consistent.", ""]
    with open(out_md, "w") as fh:
        fh.write("\n".join(L))

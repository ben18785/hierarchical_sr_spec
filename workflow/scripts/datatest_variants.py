"""Robustness variants of the data-adjudicated test (report section; hsr.datatest).

Every variant is a proper prior over the candidate set in question (renormalised there):

  temp  P^tau / Z (hsr.lookalike.temper): tau = 0 is flat, tau = 1 the prior.
        Headline tau is not chosen on these data: (i) pre-specified, the look-alike
        tempering report's leave-one-truth-form-out tau (config datatest.variants.tau_prespecified);
        (ii) leave-one-family-out (LOFO): tau maximising the family-balanced mean log BF
        against flat on the other families, applied to the held-out family.
  sub   subfield-conditioned prior of the subfield experiment (hsr.subfield.mix):
        w P_f + (1 - w) P_pooled, P_f trained on the L1 set's models of the data's
        subfield (rule datatest_subprior), P_pooled the L1 prior, w the shared LOSO
        weight of results/grammar/subfield.json (r0, equal weighting).
  mix   w P (renormalised over the set) + (1 - w) flat, w by LOFO.
  subtemp  the subfield prior tempered, tau by LOFO.
"""
import numpy as np

from hsr import datatest as dt


def temper(lp, tau):
    """Unnormalised log of P^tau (P = 0 stays 0 for tau > 0; tau = 0 is flat over the set)."""
    lp = np.asarray(lp, float)
    if tau == 0:
        return np.zeros(len(lp))
    return np.where(np.isfinite(lp), tau * lp, -np.inf)


def mix_flat(lp, w):
    lt = dt.renorm(lp)
    n = len(lt)
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log(w) + lt if w > 0 else np.full(n, -np.inf), np.log(1 - w) - np.log(n)
                            if w < 1 else -np.inf)


def mix_sub(l_sub, l_pool, w):
    """log(w P_f + (1 - w) P_pooled), as hsr.subfield.mix."""
    a = np.where(np.isfinite(l_sub), np.log(w) + l_sub, -np.inf) if w > 0 else np.full(len(l_pool), -np.inf)
    b = np.where(np.isfinite(l_pool), np.log(1 - w) + l_pool, -np.inf) if w < 1 else np.full(len(l_pool), -np.inf)
    return np.logaddexp(a, b)


class Cache:
    """Per-dataset adjudication arrays and per-(dataset, split) SR pools, built once."""

    def __init__(self, D, C, ev, scores, cfg):
        self.D, self.C, self.cfg = D, C, cfg
        V = D["versions"]
        nv = len(V)
        vi = {v: i for i, v in enumerate(V)}
        cvs = [v for v in V if v.startswith("cv")]
        self.adj, self.sr = [], []
        for j, ds in enumerate(D["datasets"]):
            A = np.array(C["adjud"][ds["id"]], np.int64)
            if len(A) >= 2:
                Zall = {v: ev.get(j * nv + i, A) for i, v in enumerate(V)}
                Z = Zall["full"][0]
                fin = np.isfinite(Z)
                if fin.sum() >= 2:
                    A, Z = A[fin], Z[fin]
                    Zall = {v: tuple(a[fin] for a in t) for v, t in Zall.items()}
                    kstar = int(np.argmax(Z))
                    evd = {"cv": ([Zall[v][0] for v in cvs], [Zall[v][1].astype(float) for v in cvs]),
                           "hi": ([Zall["hi"][0]], [Zall["hi"][1].astype(float)]),
                           "lo": ([Zall["lo"][0]], [Zall["lo"][1].astype(float)])}
                    self.adj.append({"j": j, "ds": ds, "A": A, "Z": Z, "kstar": kstar, "evd": evd})
            for s in cfg["sr_splits"]:
                P = np.array(C["pool"][ds["id"]][s], np.int64)
                if len(P) < 2:
                    continue
                Z, E, SS = ev.get(j * nv + vi[s], P)
                fin = np.isfinite(Z) & np.isfinite(E)
                if fin.sum() < 2:
                    continue
                nt = int(dt.heldout_mask(ds, s).sum())
                self.sr.append({"j": j, "ds": ds, "split": s, "P": P[fin], "Z": Z[fin], "E": E[fin].astype(float),
                                "S": SS[fin].astype(float), "nt": nt})


def evaluate(cache, fn):
    """fn(ds, idx) -> unnormalised log prior over idx. Returns adjudication rows and SR rows."""
    adj = {}
    for a in cache.adj:
        lt = dt.renorm(fn(a["ds"], a["A"]))
        m = dt.adjud_metrics(lt, a["Z"], a["evd"], a["kstar"], None)
        adj[a["ds"]["id"]] = {k: m[k] for k in ("logp_kstar", "log_bf_flat", "heldout_cv", "heldout_hi", "heldout_lo")}
    sr = {}
    for r in cache.sr:
        lt = dt.renorm(fn(r["ds"], r["P"]))
        k = int(np.argmax(lt + r["Z"]))
        sr[(r["ds"]["id"], r["split"])] = {"map": r["E"][k] / r["nt"], "rmse": float(np.sqrt(r["S"][k] / r["nt"])),
                                           "bma": dt.bma_heldout(lt, r["Z"], r["E"]) / r["nt"]}
    return {"adj": adj, "sr": sr}


def family_balanced(adj, fam_of, metric, families=None):
    by = {}
    for d, m in adj.items():
        f = fam_of[d]
        if families is not None and f not in families:
            continue
        v = m[metric]
        if v is not None and np.isfinite(v):
            by.setdefault(f, []).append(v)
    return float(np.mean([np.mean(v) for v in by.values()])) if by else float("nan")


def lofo(results, grid_names, fam_of):
    """Leave-one-family-out choice among the variants grid_names (same prior, one parameter each):
    for each family, the variant with the best family-balanced mean log BF against flat on the
    other families. Returns the combined evaluation and the choice per family."""
    fams = sorted(set(fam_of.values()))
    choice = {}
    for f in fams:
        others = [g for g in fams if g != f]
        best = max(grid_names, key=lambda n: (family_balanced(results[n]["adj"], fam_of, "log_bf_flat", others),
                                              -grid_names.index(n)))
        choice[f] = best
    adj = {d: results[choice[fam_of[d]]]["adj"][d] for d in results[grid_names[0]]["adj"]}
    sr = {k: results[choice[fam_of[k[0]]]]["sr"][k] for k in results[grid_names[0]]["sr"]}
    return {"adj": adj, "sr": sr}, choice

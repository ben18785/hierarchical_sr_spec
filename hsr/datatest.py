"""Data-adjudicated test of the learned priors (paper 1, reviewer critique: the
prior learns what people publish, not what describes data well).

Real x-y datasets from biology and ecology (config ``datatest.families``)
decide between candidate forms; the priors are then judged by how much mass
they put on the forms the data prefer. Steps (workflow/rules/datatest.smk):

data        raw datasets: R's datasets package, data/ of pinned CRAN source
            tarballs, and the committed FoRAGE extract (``fetch``,
            ``r_spec``; workflow/scripts/datatest_extract.R); ``build_design``
            keeps datasets with >= min_n points and >= min_distinct_x distinct
            x, at most ``cap`` per family (seeded), and defines the splits:
              full       every point;
              cv<i>      interpolation folds: distinct x values dealt into
                         ``folds`` folds by rank, fold i held out;
              hi / lo    extrapolation: the points at the top / bottom
                         ``extrap_frac`` of distinct x values held out.
            Data are divided by their root-mean-square (x and y separately;
            hsr.likelihood.scale_dataset on the full dataset), so every
            candidate and every split of one dataset share one scale.
prior sets  each prior is retrained without the sources that analysed the
            data (circularity): level L0 all twelve sources (reference only;
            circular), L1 the family's ``provenance`` sources left out (the
            honest leave-source-out prior), L2 additionally every model of
            the family's subfield left out (hsr.subfield labels) together
            with the provenance sources of every family of that subfield.
candidates  generated without the literature: PySR (non-hierarchical, no
            prior) on every data version in ``pysr.versions``, all equations
            of its hall of fame; forward samples of sym0; plus the published
            forms of the family (catalogue selectors and literal forms). All
            are canonicalised (hsr.canonical, then
            hsr.grammar_compare.generalise) and coded as trees
            (hsr.fixed_prior.key_to_tree); forms without a code, with more
            than ``max_consts`` constants or more than ``max_nodes`` nodes
            are dropped.
              adjudication set A_j  = published(family) + PySR(j, any version)
                                      + sym0 samples (L2 set of j);
              SR pool P_js (split s) = PySR(j, train part of s) + samples of
                                      sym0, tree_ad3 and hpy3_depth (L1 set of j).
evidence    for every candidate and every relevant (dataset, split): Laplace
            log evidence of the training part (hsr.likelihood.fit_skeleton:
            Gaussian noise, N(0, 3^2) constants), the held-out log predictive
            density (pointwise, Laplace-posterior draws, floored at
            hsr.likelihood.LPD_FLOOR per point) and the plug-in squared error
            at the MAP constants.
scores      every prior's log P of every candidate's code tree; each prior is
            renormalised over the candidate set in question (a proper
            distribution over that set). Baselines: flat (uniform over the
            set), sym0, and ``pub``: the most-published-in-the-field prior,
            P(K) proportional to (number of training models of the data's
            subfield that use K + pub_alpha).

Tests (``dataset_metrics``, ``summarise``):

(a) data posterior p_D(K) proportional to the evidence (flat prior over A_j),
    data-preferred form K* = argmax; per prior: log P(K*), rank of K*,
    expected log prior under p_D, log Bayes factor of the prior against flat
    (log sum_K P(K) Z_K - log sum_K Z_K / |A_j|), and held-out log score of
    the prior's Bayesian model average on the interpolation folds and the
    extrapolation splits.
(b) calibration: candidates binned by prior mass; mean prior mass against mean
    data posterior and the frequency of being K*; forms with the largest
    excess of prior over data mass (convention artefacts) and of data over
    prior mass (neglected forms).
(c) SR benchmark: per split, each prior selects (MAP) and averages (BMA) over
    the common proposal pool P_js; held-out log predictive density and RMSE,
    against sym0, flat and PySR's own pick.
(d) circularity: (a) with A_j restricted to the published forms, and with the
    published forms removed.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import signal
import zlib
from collections import Counter, defaultdict

import numpy as np

CONST_RE = re.compile(r"\bc\d+\b")
LEVELS = ("L0", "L1", "L2")


def n_consts(key):
    return len(set(CONST_RE.findall(key)))


# ====================================================================== data
def fetch(raw_dir, cran, client=None):
    """Pinned CRAN source tarballs (current or archive), sha256 checked; manifest.json."""
    from .corpus_sources import PoliteClient, _today, sha256
    client = client or PoliteClient(min_interval=1.6, accept="application/gzip,*/*")
    os.makedirs(raw_dir, exist_ok=True)
    files = []
    base = "https://cloud.r-project.org/src/contrib"
    for pkg, c in sorted(cran.items()):
        name = f"{pkg}_{c['version']}.tar.gz"
        path = os.path.join(raw_dir, name)
        data, url = None, None
        if os.path.exists(path):
            with open(path, "rb") as fh:
                data = fh.read()
            url = "cached"
            if sha256(data) != c["sha256"]:
                data = None
        if data is None:
            for url in (f"{base}/{name}", f"{base}/Archive/{pkg}/{name}"):
                try:
                    data, _ = client.get(url)
                    break
                except RuntimeError:
                    data = None
        if data is None:
            raise RuntimeError(f"could not download {name}")
        if sha256(data) != c["sha256"]:
            raise RuntimeError(f"{name}: sha256 {sha256(data)} differs from the pinned {c['sha256']}")
        with open(path, "wb") as fh:
            fh.write(data)
        files.append({"file": name, "package": pkg, "version": c["version"], "url": url, "sha256": c["sha256"],
                      "license": c.get("license"), "bytes": len(data)})
        print(name, len(data), flush=True)
    man = {"source": "CRAN source tarballs (config datatest.cran)", "date": _today(), "files": files}
    with open(os.path.join(raw_dir, "manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    return man


def r_spec(cfg):
    """The R-read objects of every family (datatest_extract.R's spec)."""
    out = []
    for fam, F in cfg["families"].items():
        for o in F["objects"]:
            if o[0] == "csv":
                continue
            out.append({"family": fam, "pkg": o[0], "object": o[1], "x": o[2], "y": o[3], "group": list(o[4]),
                        "filter": o[5] if len(o) > 5 else ""})
    return out


def _read_points(extract_csv, cfg, root="."):
    """{dataset id: (family, object, [(x, y)])} of the R extract and the committed csv objects."""
    pts = {}
    with open(extract_csv) as fh:
        for r in csv.DictReader(fh):
            d = pts.setdefault(r["dataset"], (r["family"], r["object"], []))
            d[2].append((float(r["x"]), float(r["y"])))
    for fam, F in cfg["families"].items():
        for o in F["objects"]:
            if o[0] != "csv":
                continue
            obj = os.path.splitext(os.path.basename(o[1]))[0]
            with open(os.path.join(root, o[1])) as fh:
                for r in csv.DictReader(fh):
                    try:
                        x, y = float(r[o[2]]), float(r[o[3]])
                    except ValueError:
                        continue
                    if not (math.isfinite(x) and math.isfinite(y)):
                        continue
                    g = "_".join(str(r[c]).strip() for c in o[4])
                    ds = f"{fam}:{obj}" + (f":{g}" if g else "")
                    d = pts.setdefault(ds, (fam, obj, []))
                    d[2].append((x, y))
    return pts


def split_masks(x, folds, frac):
    """fold index of every point (by rank of its distinct x value), and the hi / lo held-out masks."""
    x = np.asarray(x, float)
    ux = np.unique(x)
    rank = np.searchsorted(ux, x)
    fold = rank % folds
    m = max(1, int(math.ceil(frac * len(ux))))
    hi = rank >= len(ux) - m
    lo = rank < m
    return fold.tolist(), hi.tolist(), lo.tolist()


def versions(cfg):
    return ["full"] + [f"cv{i}" for i in range(cfg["folds"])] + ["hi", "lo"]


def heldout_mask(ds, version):
    """Boolean held-out mask of one data version (all False for full)."""
    n = len(ds["x"])
    if version == "full":
        return np.zeros(n, bool)
    if version.startswith("cv"):
        return np.asarray(ds["fold"]) == int(version[2:])
    return np.asarray(ds[version], bool)


def set_ids(cfg):
    """{family: {level: set id}} and {set id: definition}."""
    fams = cfg["families"]
    sets, by_fam = {"L0": {"level": "L0", "drop_sources": [], "drop_label": None}}, {}
    sub_prov = defaultdict(set)
    for F in fams.values():
        sub_prov[F["subfield"]] |= set(F["provenance"])
    for fam, F in fams.items():
        p = sorted(F["provenance"])
        l1 = "L1-" + "+".join(p)
        sets.setdefault(l1, {"level": "L1", "drop_sources": p, "drop_label": None})
        f = F["subfield"]
        l2 = f"L2-{f}"
        sets.setdefault(l2, {"level": "L2", "drop_sources": sorted(sub_prov[f]), "drop_label": f})
        by_fam[fam] = {"L0": "L0", "L1": l1, "L2": l2}
    return by_fam, sets


def literal_key(s):
    from .canonical import canonicalise
    from .grammar_compare import generalise
    sk = canonicalise(s, 1, max_consts=None)
    return None if sk is None else generalise(sk.key)


def published_forms(selectors, data_dir="hsr/data"):
    """Corpus keys of the catalogue selectors (and canonical keys of literal forms)."""
    keys = set()
    src = os.path.join(data_dir, "sources")
    for s in selectors:
        m = re.match(r"^(curvelib|thermal|ecocurves|biocat):(.+)$", s)
        if not m:
            k = literal_key(s)
            if k is None:
                raise ValueError(f"literal form {s!r} has no canonical key")
            keys.add(k)
            continue
        name, flt = m.groups()
        with open(os.path.join(data_dir, f"corpus_{name}.json")) as fh:
            pm = json.load(fh)["per_model"]
        if name == "curvelib":
            models = [mm for mm in pm if mm.startswith(flt)]
        else:
            fn, col, mcol = {"thermal": ("thermal_curves.csv", "package", "model"),
                             "ecocurves": ("ecocurves_curves.csv", "package", "model"),
                             "biocat": ("bio_catalogue.csv", "domain", "id")}[name]
            with open(os.path.join(src, fn)) as fh:
                models = sorted({r[mcol] for r in csv.DictReader(fh, delimiter="|") if r[col] == flt})
        models = [mm for mm in models if mm in pm]
        if not models:
            raise ValueError(f"selector {s!r} matches no corpus model")
        for mm in models:
            keys |= set(pm[mm])
    return sorted(keys)


def build_design(extract_csv, cfg, data_dir="hsr/data", root="."):
    from .likelihood import scale_dataset
    pts = _read_points(extract_csv, cfg, root)
    by_fam, sets = set_ids(cfg)
    rng = np.random.default_rng(cfg["seed"])
    datasets, fam_info = [], {}
    for fam, F in cfg["families"].items():
        elig = []
        for ds in sorted(k for k, v in pts.items() if v[0] == fam):
            xy = sorted(pts[ds][2])
            x = np.array([p[0] for p in xy])
            if len(x) < cfg["min_n"] or len(np.unique(x)) < cfg["min_distinct_x"]:
                continue
            elig.append((ds, xy))
        cap = cfg.get("pilot_cap") or F.get("cap")
        if cap and len(elig) > cap:
            keep = sorted(rng.choice(len(elig), cap, replace=False).tolist())
            chosen = [elig[i] for i in keep]
        else:
            chosen = elig
        for ds, xy in chosen:
            x = np.array([p[0] for p in xy])
            y = np.array([p[1] for p in xy])
            xs, ys, sx, sy = scale_dataset(x, y)
            fold, hi, lo = split_masks(x, cfg["folds"], cfg["extrap_frac"])
            datasets.append({"id": ds, "family": fam, "object": pts[ds][1], "subfield": F["subfield"],
                             "x": xs[:, 0].tolist(), "y": ys.tolist(), "x_scale": float(sx[0]), "y_scale": float(sy),
                             "fold": fold, "hi": hi, "lo": lo})
        fam_info[fam] = {"subfield": F["subfield"], "provenance": F["provenance"], "sets": by_fam[fam],
                         "published": published_forms(F["published"], data_dir), "selectors": F["published"],
                         "citation": F.get("citation"), "license": F.get("license"),
                         "n_eligible": len(elig), "n_datasets": len(chosen),
                         "objects": sorted({o[1] for o in F["objects"]})}
        print(f"{fam}: {len(elig)} eligible, {len(chosen)} chosen, {len(fam_info[fam]['published'])} published forms",
              flush=True)
    return {"config": {k: cfg[k] for k in ("seed", "min_n", "min_distinct_x", "folds", "extrap_frac")},
            "versions": versions(cfg), "datasets": datasets, "families": fam_info, "sets": sets}


# ================================================================== PySR
def pysr_tasks(design, cfg):
    return [(j, v) for j in range(len(design["datasets"])) for v in cfg["pysr"]["versions"]]


def float_to_key(s, cpu_limit=10.0):
    """PySR equation string (sympy, in x1) -> generalised canonical key, or (status, None).
    Floats within 1e-6 of an integer stay integers, every other float becomes a free constant."""
    import sympy as sp
    from .canonical import canonicalise
    from .equivtrees import _on_prof, _Timeout
    from .grammar_compare import generalise
    old = signal.signal(signal.SIGPROF, _on_prof)
    signal.setitimer(signal.ITIMER_PROF, cpu_limit)
    try:
        e = sp.sympify(s, locals={"x1": sp.Symbol("x1", real=True)})
        if not any(getattr(v, "name", "") == "x1" for v in e.free_symbols):
            return "nox", None
        k = 0
        reps = {}
        for f in e.atoms(sp.Float):
            v = float(f)
            if abs(v - round(v)) < 1e-6 and abs(v) < 1e6:
                reps[f] = sp.Integer(round(v))
            else:
                reps[f] = sp.Symbol(f"c{k}", real=True)
                k += 1
        e = e.xreplace(reps)
        sk = canonicalise(str(e), 1, max_consts=None)
        key = None if sk is None else generalise(sk.key)
    except _Timeout:
        return "timeout", None
    except (Exception, RecursionError):
        return "invalid", None
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, old)
    return ("ok", key) if key else ("invalid", None)


# ============================================================ prior sets
def training(D, setdef, weighting="equal"):
    """(form strings, source labels) of one prior set's training list, from the
    committed subfield design D (per-model forms and subfield labels)."""
    from .learncurve import weight
    parts = {}
    for n, S in D["sources"].items():
        if n in setdef["drop_sources"]:
            continue
        ks = []
        for forms, lab in zip(S["forms"], S["labels"]):
            if setdef["drop_label"] is not None and lab == setdef["drop_label"]:
                continue
            ks += forms
        parts[n] = ks
    idx, labels = weight(parts, weighting)
    return [D["support"][i] for i in idx], labels


def training_label(D, setdef, label, weighting="equal"):
    """(form strings, source labels) of the set's models labelled ``label`` (P_f of hsr.subfield)."""
    from .learncurve import weight
    parts = {}
    for n, S in D["sources"].items():
        if n in setdef["drop_sources"]:
            continue
        ks = []
        for forms, lab in zip(S["forms"], S["labels"]):
            if lab == label and not (setdef["drop_label"] is not None and lab == setdef["drop_label"]):
                ks += forms
        parts[n] = ks
    idx, labels = weight(parts, weighting)
    return [D["support"][i] for i in idx], labels


def field_counts(D, setdef, subfield):
    """{form: number of kept models of the subfield that use it} (all kept models if the set keeps none)."""
    def count(label):
        c = Counter()
        for n, S in D["sources"].items():
            if n in setdef["drop_sources"]:
                continue
            for forms, lab in zip(S["forms"], S["labels"]):
                if setdef["drop_label"] is not None and lab == setdef["drop_label"]:
                    continue
                if label is None or lab == label:
                    for k in set(forms):
                        c[D["support"][k]] += 1
        return c
    c = count(subfield)
    return (c, subfield) if c else (count(None), None)


# ============================================================ candidates
def relevance(design, cands, cfg):
    """{candidate index: sorted row ids} with row id = dataset index * V + version index."""
    V = design["versions"]
    vi = {v: i for i, v in enumerate(V)}
    rows = defaultdict(set)
    for j, ds in enumerate(design["datasets"]):
        for c in cands["adjud"][ds["id"]]:
            rows[c] |= {j * len(V) + i for i in range(len(V))}
        for s, cs in cands["pool"][ds["id"]].items():
            for c in cs:
                rows[c].add(j * len(V) + vi[s])
    return {c: sorted(r) for c, r in rows.items()}


# ============================================================== evidence
def row_arrays(design, rows):
    """X (R, n, 1), Y, train mask, test mask of rows (dataset, version), padded."""
    V = design["versions"]
    dss = [design["datasets"][r // len(V)] for r in rows]
    nmax = max(len(d["x"]) for d in dss)
    R = len(rows)
    X = np.ones((R, nmax, 1))
    Y = np.zeros((R, nmax))
    Mtr = np.zeros((R, nmax))
    Mte = np.zeros((R, nmax))
    for i, (r, d) in enumerate(zip(rows, dss)):
        n = len(d["x"])
        X[i, :n, 0] = d["x"]
        Y[i, :n] = d["y"]
        held = heldout_mask(d, V[r % len(V)])
        Mtr[i, :n] = ~held
        Mte[i, :n] = held
    return X, Y, Mtr, Mte


def evidence_block(cs, X, Y, Mtr, Mte, n_starts=10, n_draws=64, seed=0):
    """Laplace log evidence of the training points, held-out log predictive density
    (sum over held-out points of the pointwise Laplace-posterior predictive, each
    floored at LPD_FLOOR) and plug-in squared error at the MAP, per row."""
    from scipy.special import logsumexp

    from .likelihood import LOG2PI, LPD_FLOOR, fit_skeleton
    res = fit_skeleton(cs, X, Y, Mtr, n_starts=n_starts, seed=seed)
    R, n = Y.shape
    k = cs.k
    elpd = np.full(R, np.nan)
    sse = np.full(R, np.nan)
    has = Mte.sum(1) > 0
    ok = has & np.isfinite(res.log_ml)
    if ok.any():
        rng = np.random.default_rng(seed + 1)
        idx = np.where(ok)[0]
        mode = np.concatenate([res.phi[idx], res.log_sigma[idx, None]], axis=1)       # (B, k+1)
        draws = np.repeat(mode[:, None, :], n_draws, axis=1)
        z = rng.standard_normal((len(idx), n_draws, k + 1))
        for b, i in enumerate(idx):
            C = res.cov[i]
            if np.all(np.isfinite(C)):
                try:
                    L = np.linalg.cholesky(C + 1e-12 * np.eye(k + 1))
                    draws[b] = mode[b] + z[b] @ L.T
                except np.linalg.LinAlgError:
                    pass
        Xb = np.where(Mte[idx][..., None] > 0, X[idx], 1.0)
        Xr = np.repeat(Xb, n_draws, axis=0)                                            # (B*m, n, 1)
        with np.errstate(all="ignore"):
            f = cs.f(Xr, draws.reshape(-1, k + 1)[:, :k]).reshape(len(idx), n_draws, n)
            sig = np.exp(draws[..., k])[..., None]
            lp = -0.5 * LOG2PI - np.log(sig) - 0.5 * ((Y[idx][:, None, :] - f) / sig) ** 2
            lp = np.where(np.isfinite(lp), lp, -np.inf)
            pt = logsumexp(lp, axis=1) - np.log(n_draws)                               # (B, n)
            pt = np.where(np.isfinite(pt), np.maximum(pt, LPD_FLOOR), LPD_FLOOR)
            elpd[idx] = np.sum(pt * Mte[idx], axis=1)
            fm = cs.f(Xb, res.phi[idx])
            e2 = np.where(Mte[idx] > 0, (Y[idx] - fm) ** 2, 0.0)
            s = np.sum(e2, axis=1)
            sse[idx] = np.where(np.isfinite(s), s, np.inf)
    return res.log_ml, elpd, sse


# ================================================================ scoring
def lse(v):
    v = np.asarray(v, float)
    m = np.max(v) if v.size else -np.inf
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(np.exp(v - m))))


def renorm(lp):
    """log P renormalised over the given candidates (-inf stays -inf)."""
    lp = np.asarray(lp, float)
    return lp - lse(lp)


def prior_logp(name, idx, S, subfield, alpha):
    """Unnormalised log prior of candidates idx under prior ``name`` from set scores S."""
    if name == "flat":
        return np.zeros(len(idx))
    if name == "pub":
        return np.log(S["field"][subfield][idx] + alpha)
    v = S["logp"][name][idx]
    return np.where(np.isfinite(v), v, -np.inf)


def bma_heldout(lt, Ztr, elpd):
    """Held-out log score of the BMA with prior lt (renormalised) over candidates."""
    w = lt + Ztr
    good = np.isfinite(w)
    if not good.any():
        return np.nan
    el = np.where(np.isnan(elpd[good]), -np.inf, elpd[good])   # no held-out density: contributes nothing
    return lse(w[good] + el) - lse(w[good])


def adjud_metrics(lt, Z, ev, kstar, kcv):
    """(a) metrics of one prior (lt: renormalised log prior over A) on one dataset."""
    lflat = -np.log(len(lt))
    pD = np.exp(Z - lse(Z))
    good = np.isfinite(Z)
    order = np.argsort(-lt, kind="stable")
    rank = np.empty(len(lt))
    rank[order] = np.arange(1, len(lt) + 1)
    out = {"logp_kstar": float(lt[kstar]), "rank_kstar": float(rank[kstar]),
           "logp_kcv": float(lt[kcv]) if kcv is not None else np.nan,
           "exp_logp": float(np.sum(pD[good] * np.where(np.isfinite(lt[good]), lt[good], -1e3))),
           "log_bf_flat": lse(lt + Z) - lse(Z + lflat)}
    for name, (Ztr, el) in ev.items():
        out[f"heldout_{name}"] = float(sum(bma_heldout(lt, a, b) for a, b in zip(Ztr, el)))
    return out


# ========================================================= units filter
def _inv_worker(key, timeout=120):
    from .candidates import skeleton_from_key
    from .lookalike import with_timeout
    from .properties import scale_invariant
    r = with_timeout(lambda: bool(scale_invariant(skeleton_from_key(key))), timeout)
    return None if r is None else r


def invariance(keys, procs=1):
    """Scale invariance (hsr.properties.scale_invariant: a change of the units of x or y
    can be absorbed by the constants) of every key; None where the check failed or timed out.

    The data are scaled by their own root-mean-square, so a form that is not scale
    invariant (x1, sqrt(x1), sin(x1), c0*exp(-x1), ...) fits only because of that
    choice of units and pays nothing for the amplitude or rate it gets for free; such
    forms are left out of every candidate set (as in hsr.constraints)."""
    from multiprocessing import Pool
    with Pool(procs) as pool:
        return pool.map(_inv_worker, keys, chunksize=16)

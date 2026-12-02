"""Snakemake entry points of the data-adjudicated prior test (hsr.datatest).

    python datatest_steps.py fetch raw_dir cfg_json                                   (hsr env)
    python datatest_steps.py spec out.json cfg_json                                   (hsr env)
    python datatest_steps.py design extract.csv raw_manifest out_design out_manifest cfg_json   (hsr env)
    python datatest_steps.py pysr design.json shard n_shards out.json cfg_json        (pysr env)
    python datatest_steps.py pysr_keys raw.json out.json cpu_limit                     (hsr env)
    python datatest_steps.py prior design.json subfield_design set prior out.pkl out.json cfg_json   (fnprior env)
    python datatest_steps.py candidates design.json out.json cfg_json pysr_keys... -- samples...   (fnprior env)
    python datatest_steps.py evidence design.json cands.json shard n_shards out.npz cfg_json   (hsr env)
    python datatest_steps.py score design.json cands.json subfield_design set out.npz cfg_json pkl...  (fnprior env)
    python datatest_steps.py report design.json cands.json out.md out.json run_id cfg_json evidence_dir scores_dir pysr_dir priors_dir

cfg_json: config section ``datatest`` plus ``variants`` (the hpyv variant settings), one JSON string.
"""
import json
import lzma
import os
import pickle
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from hsr import datatest as dt  # noqa: E402
import datatest_variants as dv  # noqa: E402

SPEC_ARGS = ("n", "drop_L", "drop_R", "graph", "depth_cap", "source")
PRIORS_ALL = ["flat", "pub", "sym0", "hpy2", "hpy3_depth", "tree_ad3", "form_ad3_depth", "fnprior_kn"]


def _load(p):
    op = lzma.open if p.endswith(".xz") else open
    with op(p, "rt") as fh:
        return json.load(fh)


def _np_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o).__name__)


def _dump(obj, p, indent=None):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    op = lzma.open if p.endswith(".xz") else open
    with op(p, "wt") as fh:
        json.dump(obj, fh, indent=indent, separators=None if indent else (",", ":"), default=_np_default)


def _cfg(arg):
    """Config: a JSON file (rule datatest_cfg) or a JSON string."""
    if os.path.exists(arg):
        with open(arg) as fh:
            return json.load(fh)
    return json.loads(arg)


def _peak_mb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if sys.platform.startswith("linux") else r / 2 ** 20


# ------------------------------------------------------------------- data
def fetch(raw_dir, cfg_json):
    dt.fetch(raw_dir, _cfg(cfg_json)["cran"])


def spec(out, cfg_json):
    _dump(dt.r_spec(_cfg(cfg_json)), out, indent=1)


def design(extract_csv, raw_manifest, out_design, out_manifest, cfg_json):
    cfg = _cfg(cfg_json)
    D = dt.build_design(extract_csv, cfg)
    _dump(D, out_design)
    man = _load(raw_manifest)
    fams = {f: {k: v for k, v in F.items() if k != "published"} | {"n_published": len(F["published"])}
            for f, F in D["families"].items()}
    _dump({"tarballs": man, "families": fams, "n_datasets": len(D["datasets"]),
           "n_points": sum(len(d["x"]) for d in D["datasets"])}, out_manifest, indent=1)
    print(len(D["datasets"]), "datasets", flush=True)


# ------------------------------------------------------------------- PySR
def pysr(design_path, shard, n_shards, out, cfg_json):
    from pysr import PySRRegressor
    cfg = _cfg(cfg_json)
    P = cfg["pysr"]
    D = _load(design_path)
    tasks = dt.pysr_tasks(D, cfg)[int(shard)::int(n_shards)]
    res = []
    for j, v in tasks:
        ds = D["datasets"][j]
        tr = ~dt.heldout_mask(ds, v)
        x = np.asarray(ds["x"])[tr]
        y = np.asarray(ds["y"])[tr]
        seed = zlib.crc32(f"{ds['id']}/{v}".encode()) % (2 ** 31)
        t0 = time.time()
        m = PySRRegressor(
            niterations=P["niterations"], maxsize=P["maxsize"], populations=P["populations"],
            binary_operators=["+", "-", "*", "/", "^"], unary_operators=["exp", "log", "sqrt", "sin", "tanh"],
            constraints={"^": (-1, 1)},
            nested_constraints={"exp": {"exp": 1}, "log": {"log": 0}, "tanh": {"tanh": 0}, "sin": {"sin": 0}},
            model_selection="best", random_state=seed, deterministic=True, parallelism="serial",
            progress=False, verbosity=0, temp_equation_file=True)
        try:
            m.fit(x.reshape(-1, 1), y, variable_names=["x1"])
            eqs = [str(e) for e in m.equations_["sympy_format"]]
            best = str(m.sympy())
            err = None
        except Exception as e:      # recorded, the shard goes on
            eqs, best, err = [], None, repr(e)
        res.append({"dataset": ds["id"], "version": v, "equations": eqs, "best": best, "error": err,
                    "seconds": time.time() - t0})
        print(ds["id"], v, len(eqs), f"{time.time() - t0:.0f}s", flush=True)
    _dump({"shard": int(shard), "n_shards": int(n_shards), "tasks": res}, out)


def _key_worker(args):
    s, lim = args
    return dt.float_to_key(s, lim)


def pysr_keys(raw, out, cpu_limit):
    from multiprocessing import Pool
    R = _load(raw)
    strings = sorted({s for t in R["tasks"] for s in t["equations"] + ([t["best"]] if t["best"] else [])})
    t0 = time.time()
    with Pool(int(os.environ.get("DT_PROCS", "1"))) as pool:
        keys = pool.map(_key_worker, [(s, float(cpu_limit)) for s in strings], chunksize=8)
    km = dict(zip(strings, keys))
    for t in R["tasks"]:
        t["keys"] = [km[s][1] for s in t["equations"]]
        t["best_key"] = km[t["best"]][1] if t["best"] else None
    R["key_status"] = dict(Counter(k[0] for k in keys))
    R["key_seconds"] = time.time() - t0
    print(R["key_status"], f"{R['key_seconds']:.0f}s", flush=True)
    _dump(R, out)


# ----------------------------------------------------------------- priors
def prior(design_path, sf_design, set_id, name, out_pkl, out_json, cfg_json):
    from hsr import equivtrees as eq
    from hsr import treecheck
    from hsr import treecode as tc
    cfg = _cfg(cfg_json)
    D = _load(design_path)
    S = _load(sf_design)
    setdef = D["sets"][set_id]
    keys, labels = dt.training(S, setdef, cfg["weighting"])
    trees = dict(zip(S["support"], S["trees"]))
    t0 = time.time()
    diag = {"set": set_id, "prior": name, "n_train": len(keys), "n_train_distinct": len(set(keys)),
            "train_sources": sorted(set(labels))}
    if name.startswith("fnprior"):
        from hsr.fnprior_tools import train
        with tempfile.TemporaryDirectory() as tmp:
            kp = train(keys, False, 2, tmp, "dt")
            pr = eq.Prior.from_fnprior(name, kp)
    else:
        from hsr.adaptor import TreeAdaptor
        from hsr.pyp import ContextSpec, TreeHPY
        var = cfg["variants"][name]
        spec_ = ContextSpec(**{k: var[k] for k in SPEC_ARGS if k in var})
        pairs = [(tc.from_prefix(trees[k].split(" ")), s) for k, s in zip(keys, labels) if trees.get(k)]
        diag["n_train_trees"] = len(pairs)
        trs, srcs = [p[0] for p in pairs], [p[1] for p in pairs]
        if var.get("model", "hpy") == "adaptor":
            m = TreeAdaptor(spec_, mode=var["mode"], seed=0).fit(trs, srcs, cfg["sweeps"], cfg["keep"])
        else:
            m = TreeHPY(spec_, seed=0).fit(trs, srcs, cfg["sweeps"], cfg["keep"])
        pr = eq.Prior.from_model(name, m)
    diag["fit_seconds"] = time.time() - t0
    diag["termination"] = [treecheck.termination(pr.node_dist(i), pr.key)["p_finite"]
                           for i in sorted({0, len(pr.snaps) - 1})]
    pr.clear_memo()
    level = setdef["level"]
    smp = cfg["samples"]
    forms = {}
    if name in smp.get(f"priors_{level}", []):
        t1 = time.time()
        T = pr.sample(int(smp["n"]), seed=zlib.crc32(f"{set_id}/{name}".encode()) % (2 ** 31))
        c = Counter(eq.prefix(t) for t in T if t is not None)
        status = Counter()
        for p, cnt in c.items():
            t = eq.unprefix(p)
            if tc.size(t) > 2 * cfg["max_nodes"] or sum(s == "a" for s in tc.to_prefix(t)) > 2 * cfg["max_consts"]:
                status["prefilter"] += cnt
                continue
            st, key = eq.form_of(t, float(smp["cpu_limit"]))
            status[st] += cnt
            if st == "ok" and dt.n_consts(key) <= cfg["max_consts"]:
                forms[key] = forms.get(key, 0) + cnt
        diag["samples"] = {"n": int(smp["n"]), "none": sum(t is None for t in T), "distinct_trees": len(c),
                           "status": dict(status), "distinct_forms": len(forms), "seconds": time.time() - t1}
        pr.clear_memo()
    diag["seconds"] = time.time() - t0
    diag["peak_mb"] = _peak_mb()
    with open(out_pkl, "wb") as fh:
        pickle.dump(pr, fh)
    _dump({"diag": diag, "forms": forms}, out_json)
    print(set_id, name, json.dumps({k: v for k, v in diag.items() if k != "train_sources"}), flush=True)


# ------------------------------------------------------------- candidates
def candidates(design_path, out, cfg_json, *files):
    from hsr.fixed_prior import key_to_tree
    from hsr.lookalike import with_timeout
    from hsr import treecode as tc
    cfg = _cfg(cfg_json)
    D = _load(design_path)
    i = files.index("--")
    pysr_files, sample_files = files[:i], files[i + 1:]
    pysr_k = defaultdict(lambda: defaultdict(set))
    best = defaultdict(dict)
    for p in pysr_files:
        for t in _load(p)["tasks"]:
            pysr_k[t["dataset"]][t["version"]] |= {k for k in t["keys"] if k}
            best[t["dataset"]][t["version"]] = t.get("best_key")
    samples = {}
    for p in sample_files:
        d = _load(p)
        samples[(d["diag"]["set"], d["diag"]["prior"])] = set(d["forms"])
    allk = set()
    for F in D["families"].values():
        allk |= set(F["published"])
    for v in pysr_k.values():
        for ks in v.values():
            allk |= ks
    for ks in samples.values():
        allk |= ks
    code, drop = {}, Counter()
    for k in sorted(allk):
        if dt.n_consts(k) > cfg["max_consts"]:
            drop["consts"] += 1
            continue
        t = with_timeout(lambda: key_to_tree(k), 30)
        if t is None:
            drop["no_code"] += 1
            continue
        p = tc.to_prefix(t)
        if len(p) > cfg["max_nodes"]:
            drop["nodes"] += 1
            continue
        code[k] = " ".join(p)
    keys = sorted(code)
    ix = {k: n for n, k in enumerate(keys)}

    def idx(ks):
        return sorted(ix[k] for k in ks if k in ix)
    adjud, pool, pysr_i, best_i = {}, {}, {}, {}
    for ds in D["datasets"]:
        F = D["families"][ds["family"]]
        sets = F["sets"]
        a = set(F["published"]) | set().union(*pysr_k[ds["id"]].values()) if pysr_k[ds["id"]] else set(F["published"])
        for p in cfg["samples"]["priors_L2"]:
            a |= samples.get((sets["L2"], p), set())
        adjud[ds["id"]] = idx(a)
        pool[ds["id"]] = {}
        for s in cfg["sr_splits"]:
            q = set(pysr_k[ds["id"]].get(s, set()))
            for p in cfg["samples"]["priors_L1"]:
                q |= samples.get((sets["L1"], p), set())
            pool[ds["id"]][s] = idx(q)
        pysr_i[ds["id"]] = {v: idx(ks) for v, ks in pysr_k[ds["id"]].items()}
        best_i[ds["id"]] = {v: ix.get(k) for v, k in best[ds["id"]].items()}
    origin = {"published": {f: idx(F["published"]) for f, F in D["families"].items()},
              "samples": {f"{s}/{p}": idx(ks) for (s, p), ks in samples.items()}}
    C = {"keys": keys, "trees": [code[k] for k in keys], "n_consts": [dt.n_consts(k) for k in keys],
         "adjud": adjud, "pool": pool, "pysr": pysr_i, "pysr_best": best_i, "origin": origin,
         "dropped": dict(drop), "n_raw": len(allk)}
    rel = dt.relevance(D, C, cfg)
    C["n_fits"] = sum(len(r) for r in rel.values())
    print(f"{len(keys)} candidates ({len(allk)} raw; dropped {dict(drop)}), {C['n_fits']} (candidate, row) fits, "
          f"mean |A_j| {np.mean([len(v) for v in adjud.values()]):.0f}", flush=True)
    _dump(C, out)


# ------------------------------------------------------- subfield-only fits
def subprior(design_path, cands_path, sf_design, set_id, subfield, name, out, cfg_json):
    """P_f of the subfield experiment on one L1 prior set: trained on the set's models labelled
    ``subfield`` (equal source weighting, sampler seed 0 as its r0), raw log P of every candidate."""
    from hsr import treecheck
    from hsr import treecode as tc
    from hsr import equivtrees as eq
    cfg = _cfg(cfg_json)
    D = _load(design_path)
    C = _load(cands_path)
    S = _load(sf_design)
    setdef = dict(D["sets"][set_id])
    keys, labels = dt.training_label(S, setdef, subfield, cfg["weighting"])
    trees = dict(zip(S["support"], S["trees"]))
    t0 = time.time()
    diag = {"set": set_id, "subfield": subfield, "prior": name, "n_train": len(keys),
            "n_train_distinct": len(set(keys)), "train_sources": sorted(set(labels))}
    if name.startswith("fnprior"):
        from hsr.fnprior_tools import train
        with tempfile.TemporaryDirectory() as tmp:
            kp = train(keys, False, 2, tmp, "dtsub")
            pr = eq.Prior.from_fnprior(name, kp)
    else:
        from hsr.adaptor import TreeAdaptor
        from hsr.pyp import ContextSpec, TreeHPY
        var = cfg["variants"][name]
        spec_ = ContextSpec(**{k: var[k] for k in SPEC_ARGS if k in var})
        pairs = [(tc.from_prefix(trees[k].split(" ")), s) for k, s in zip(keys, labels) if trees.get(k)]
        trs, srcs = [p[0] for p in pairs], [p[1] for p in pairs]
        if var.get("model", "hpy") == "adaptor":
            m = TreeAdaptor(spec_, mode=var["mode"], seed=0).fit(trs, srcs, cfg["sweeps"], cfg["keep"])
        else:
            m = TreeHPY(spec_, seed=0).fit(trs, srcs, cfg["sweeps"], cfg["keep"])
        pr = eq.Prior.from_model(name, m)
    diag["fit_seconds"] = time.time() - t0
    diag["termination"] = [treecheck.termination(pr.node_dist(i), pr.key)["p_finite"]
                           for i in sorted({0, len(pr.snaps) - 1})]
    pr.clear_memo()
    lp = np.array([pr.logp(tc.from_prefix(t.split(" "))) for t in C["trees"]], float)
    diag["seconds"] = time.time() - t0
    diag["peak_mb"] = _peak_mb()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, logp=lp, diag=np.array(json.dumps(diag)))
    print(set_id, subfield, name, json.dumps({k: v for k, v in diag.items() if k != "train_sources"}), flush=True)


# ------------------------------------------------------------ units filter
def invariance(cands_path, out, procs):
    C = _load(cands_path)
    t0 = time.time()
    flags = dt.invariance(C["keys"], int(procs))
    res = {"invariant": flags, "seconds_wall": time.time() - t0, "procs": int(procs),
           "counts": dict(Counter(str(f) for f in flags))}
    print(res["counts"], f"{res['seconds_wall']:.0f}s wall", flush=True)
    _dump(res, out)


# --------------------------------------------------------------- evidence
def evidence(design_path, cands_path, shard, n_shards, out, cfg_json):
    from hsr.lookalike import compile_key, with_timeout
    cfg = _cfg(cfg_json)
    D = _load(design_path)
    C = _load(cands_path)
    rel = dt.relevance(D, C, cfg)
    order = sorted(rel, key=lambda c: (-len(rel[c]), c))
    mine = order[int(shard)::int(n_shards)]
    cs_, rs_, Z_, E_, S_ = [], [], [], [], []
    secs = []
    t00 = time.time()
    for e, c in enumerate(mine):
        t0 = time.time()
        rows = rel[c]
        cs = compile_key(C["keys"][c], 60)
        Z = np.full(len(rows), -np.inf)
        E = np.full(len(rows), np.nan)
        S = np.full(len(rows), np.nan)
        if cs is not None:
            X, Y, Mtr, Mte = dt.row_arrays(D, rows)
            r = with_timeout(lambda: dt.evidence_block(cs, X, Y, Mtr, Mte, cfg["n_starts"], cfg["n_draws"],
                                                       seed=c), 1200)
            if r is not None:
                Z, E, S = r
        cs_ += [c] * len(rows)
        rs_ += rows
        Z_.append(Z)
        E_.append(E)
        S_.append(S)
        secs.append(time.time() - t0)
        if e % 50 == 0:
            print(f"shard {shard}: {e}/{len(mine)} candidates, {time.time() - t00:.0f}s", flush=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    cat = (lambda a: np.concatenate(a) if a else np.zeros(0))
    np.savez_compressed(out, cand=np.array(cs_, np.int32), row=np.array(rs_, np.int32),
                        logz=cat(Z_).astype(np.float64), elpd=cat(E_).astype(np.float32),
                        sse=cat(S_).astype(np.float32), seconds=np.array(secs))
    print(f"shard {shard}: {len(mine)} candidates, {len(rs_)} fits, {time.time() - t00:.0f}s", flush=True)


# ------------------------------------------------------------------ score
def score(design_path, cands_path, sf_design, set_id, out, cfg_json, *pkls):
    from hsr import treecode as tc
    cfg = _cfg(cfg_json)
    D = _load(design_path)
    C = _load(cands_path)
    S = _load(sf_design)
    setdef = D["sets"][set_id]
    keys, _ = dt.training(S, setdef, cfg["weighting"])
    train = set(keys)
    trees = [tc.from_prefix(t.split(" ")) for t in C["trees"]]
    arrs, diag = {}, {}
    for p in pkls:
        t0 = time.time()
        with open(p, "rb") as fh:
            pr = pickle.load(fh)
        lp = np.array([pr.logp(t) for t in trees], float)
        pr.clear_memo()
        arrs["logp_" + pr.name] = lp
        diag[pr.name] = {"seconds": time.time() - t0, "n_neg_inf": int(np.sum(~np.isfinite(lp)))}
        print(set_id, pr.name, f"{time.time() - t0:.0f}s", flush=True)
    arrs["seen"] = np.array([k in train for k in C["keys"]])
    for f in sorted({F["subfield"] for F in D["families"].values()}):
        c, used = dt.field_counts(S, setdef, f)
        arrs["field_" + f] = np.array([c.get(k, 0) for k in C["keys"]], float)
        diag["field_" + f] = used
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, diag=np.array(json.dumps(diag)), **arrs)


# ----------------------------------------------------------------- report
def _load_scores(scores_dir, sets):
    out = {}
    for s in sets:
        z = np.load(os.path.join(scores_dir, f"{s}.npz"))
        out[s] = {"logp": {k[5:]: z[k] for k in z.files if k.startswith("logp_")}, "seen": z["seen"],
                  "field": {k[6:]: z[k] for k in z.files if k.startswith("field_")},
                  "diag": json.loads(str(z["diag"]))}
    return out


def _load_evidence(ev_dir):
    parts = [np.load(os.path.join(ev_dir, f)) for f in sorted(os.listdir(ev_dir)) if f.endswith(".npz")]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in ("cand", "row", "logz", "elpd", "sse")}
    secs = float(sum(p["seconds"].sum() for p in parts))
    order = np.lexsort((cat["cand"], cat["row"]))
    cat = {k: v[order] for k, v in cat.items()}
    return cat, secs, len(parts)


class Ev:
    """(row, candidate) lookup of the evidence table."""

    def __init__(self, cat):
        self.c = cat
        rows = cat["row"]
        self.start = {}
        u, s, n = np.unique(rows, return_index=True, return_counts=True)
        self.start = {int(a): (int(b), int(b + m)) for a, b, m in zip(u, s, n)}

    def get(self, row, cands):
        """logZ, elpd, sse arrays for cands (missing: -inf / nan)."""
        cands = np.asarray(cands, np.int64)
        Z = np.full(len(cands), -np.inf)
        E = np.full(len(cands), np.nan)
        S = np.full(len(cands), np.nan)
        if row not in self.start:
            return Z, E, S
        a, b = self.start[row]
        cc = self.c["cand"][a:b]
        pos = np.searchsorted(cc, cands)
        pos = np.minimum(pos, len(cc) - 1)
        hit = cc[pos] == cands
        Z[hit] = self.c["logz"][a:b][pos[hit]]
        E[hit] = self.c["elpd"][a:b][pos[hit]]
        S[hit] = self.c["sse"][a:b][pos[hit]]
        Z = np.where(np.isfinite(Z), Z, -np.inf)
        return Z, E, S


def _ms(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None, None, 0
    return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None), len(v)


def _fmt(m, se=None, nd=2):
    if m is None:
        return "n/a"
    return f"{m:.{nd}f}" + (f" ± {se:.{nd}f}" if se is not None else "")


def _adjudicate(D, C, ev, scores, cfg, level, subset):
    """(a) per dataset and prior at one level, on A_j or its published / non-published part."""
    V = D["versions"]
    nv = len(V)
    alpha = cfg["pub_alpha"]
    rows = []
    for j, ds in enumerate(D["datasets"]):
        F = D["families"][ds["family"]]
        A = np.array(C["adjud"][ds["id"]], np.int64)
        pub = set(C["origin"]["published"][ds["family"]])
        if subset == "published":
            A = np.array([c for c in A if c in pub], np.int64)
        elif subset == "nonpub":
            A = np.array([c for c in A if c not in pub], np.int64)
        if len(A) < 2:
            continue
        Zall = {v: ev.get(j * nv + i, A) for i, v in enumerate(V)}
        Z = Zall["full"][0]
        fin = np.isfinite(Z)
        if fin.sum() < 2:
            continue
        A, Z = A[fin], Z[fin]
        Zall = {v: tuple(a[fin] for a in t) for v, t in Zall.items()}
        kstar = int(np.argmax(Z))
        cvs = [v for v in V if v.startswith("cv")]
        cvsum = sum(np.where(np.isfinite(Zall[v][1]), Zall[v][1], -np.inf) for v in cvs)
        kcv = int(np.argmax(cvsum)) if np.isfinite(cvsum).any() else None
        evd = {"cv": ([Zall[v][0] for v in cvs], [Zall[v][1].astype(float) for v in cvs]),
               "hi": ([Zall["hi"][0]], [Zall["hi"][1].astype(float)]),
               "lo": ([Zall["lo"][0]], [Zall["lo"][1].astype(float)])}
        S = scores[F["sets"][level]]
        rec = {"dataset": ds["id"], "family": ds["family"], "n_cand": int(len(A)), "kstar": int(A[kstar]),
               "kstar_key": C["keys"][A[kstar]], "kstar_published": int(A[kstar]) in pub,
               "kstar_seen": bool(S["seen"][A[kstar]]), "pD_kstar": float(np.exp(Z[kstar] - dt.lse(Z))),
               "priors": {}}
        for p in PRIORS_ALL:
            if p not in ("flat", "pub") and p not in S["logp"]:
                continue
            lt = dt.renorm(dt.prior_logp(p, A, S, ds["subfield"], alpha))
            rec["priors"][p] = dt.adjud_metrics(lt, Z, evd, kstar, kcv)
        rec["_cal"] = (A, Z) if subset == "all" else None
        rows.append(rec)
    return rows


METRICS_A = [("logp_kstar", "log P(K*)"), ("rank_kstar", "rank of K*"), ("exp_logp", "E_pD log P"),
             ("log_bf_flat", "log BF vs flat"), ("heldout_cv", "held-out, folds"), ("heldout_hi", "extrap. hi"),
             ("heldout_lo", "extrap. lo")]


def _table_a(rows, priors, metrics=METRICS_A):
    lines = ["| prior | " + " | ".join(m[1] for m in metrics) + " |", "|---|" + "---|" * len(metrics)]
    summ = {}
    for p in priors:
        cells, summ[p] = [], {}
        for m, _ in metrics:
            v = [r["priors"][p][m] for r in rows if p in r["priors"]]
            mm, se, n = _ms(v)
            summ[p][m] = {"mean": mm, "se": se, "n": n}
            cells.append(_fmt(mm, se, 1 if m == "rank_kstar" else 2))
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return lines, summ


def _paired(rows, priors, ref, metrics=("logp_kstar", "log_bf_flat", "heldout_cv", "heldout_hi", "heldout_lo")):
    lines = [f"| prior | " + " | ".join(f"{m} − {ref}" for m in metrics) + " | win rate (log BF) |",
             "|---|" + "---|" * (len(metrics) + 1)]
    out = {}
    for p in priors:
        if p == ref:
            continue
        cells, out[p] = [], {}
        for m in metrics:
            d = [r["priors"][p][m] - r["priors"][ref][m] for r in rows if p in r["priors"] and ref in r["priors"]]
            mm, se, n = _ms(d)
            out[p][m] = {"mean": mm, "se": se, "n": n}
            cells.append(_fmt(mm, se))
        w = [np.sign(r["priors"][p]["log_bf_flat"] - r["priors"][ref]["log_bf_flat"]) for r in rows
             if p in r["priors"] and ref in r["priors"]]
        wr = float(np.mean(np.array(w) > 0)) if w else None
        out[p]["win_rate_log_bf"] = wr
        lines.append(f"| {p} | " + " | ".join(cells) + f" | {_fmt(wr)} |")
    return lines, out


def _family_means(rows, priors, metric):
    fams = sorted({r["family"] for r in rows})
    lines = ["| family | n | " + " | ".join(priors) + " |", "|---|---|" + "---|" * len(priors)]
    out = {}
    for f in fams:
        rr = [r for r in rows if r["family"] == f]
        cells = []
        out[f] = {}
        for p in priors:
            mm, _, _ = _ms([r["priors"][p][metric] for r in rr if p in r["priors"]])
            out[f][p] = mm
            cells.append(_fmt(mm))
        lines.append(f"| {f} | {len(rr)} | " + " | ".join(cells) + " |")
    bal = {p: float(np.mean([out[f][p] for f in fams if out[f][p] is not None])) for p in priors}
    lines.append("| family-balanced mean | | " + " | ".join(_fmt(bal[p]) for p in priors) + " |")
    return lines, {"by_family": out, "balanced": bal}


def _calibration(rows, scores, D, C, cfg, level, prior):
    bins = [-np.inf, -8, -6, -5, -4, -3, -2, -1, 0.0001]
    acc = [[0, 0.0, 0.0, 0] for _ in range(len(bins) - 1)]
    form = defaultdict(lambda: [0.0, 0.0, 0, 0])
    dsi = {d["id"]: d for d in D["datasets"]}
    for r in rows:
        A, Z = r["_cal"]
        ds = dsi[r["dataset"]]
        S = scores[D["families"][ds["family"]]["sets"][level]]
        lt = dt.renorm(dt.prior_logp(prior, A, S, ds["subfield"], cfg["pub_alpha"]))
        P = np.exp(lt)
        pD = np.exp(Z - dt.lse(Z))
        ks = int(np.argmax(Z))
        l10 = np.where(P > 0, np.log10(np.maximum(P, 1e-300)), -np.inf)
        b = np.clip(np.searchsorted(bins, l10, side="right") - 1, 0, len(acc) - 1)
        for i in range(len(A)):
            a = acc[b[i]]
            a[0] += 1
            a[1] += P[i]
            a[2] += pD[i]
            a[3] += int(i == ks)
            f = form[int(A[i])]
            f[0] += P[i]
            f[1] += pD[i]
            f[2] += 1
            f[3] += int(i == ks)
    lab = ["< 1e-8", "1e-8–1e-6", "1e-6–1e-5", "1e-5–1e-4", "1e-4–1e-3", "1e-3–0.01", "0.01–0.1", "> 0.1"]
    lines = [f"| prior mass bin ({prior}) | pairs | mean prior mass | mean data posterior | P(K = K*) | data / prior |",
             "|---|---|---|---|---|---|"]
    out = []
    for l, a in zip(lab, acc):
        if a[0] == 0:
            continue
        mp, md, fk = a[1] / a[0], a[2] / a[0], a[3] / a[0]
        out.append({"bin": l, "pairs": a[0], "mean_prior": mp, "mean_data": md, "p_kstar": fk})
        lines.append(f"| {l} | {a[0]} | {mp:.2e} | {md:.2e} | {fk:.3f} | {md / mp if mp > 0 else float('inf'):.2f} |")
    fr = [{"key": C["keys"][c], "prior_mass": v[0], "data_mass": v[1], "datasets": v[2], "n_kstar": v[3]}
          for c, v in form.items()]
    over = sorted(fr, key=lambda f: -(f["prior_mass"] - f["data_mass"]))[:12]
    under = sorted(fr, key=lambda f: -(f["data_mass"] - f["prior_mass"]))[:12]
    return lines, {"bins": out, "convention_artefacts": over, "neglected": under}


def _forms_table(fr, title):
    lines = [f"| {title} | prior mass (sum over datasets) | data mass | candidate in | data-preferred in |",
             "|---|---|---|---|---|"]
    for f in fr:
        lines.append(f"| `{f['key']}` | {f['prior_mass']:.2f} | {f['data_mass']:.2f} | {f['datasets']} | "
                     f"{f['n_kstar']} |")
    return lines


def _sr(D, C, ev, scores, cfg, level="L1"):
    V = D["versions"]
    nv = len(V)
    vi = {v: i for i, v in enumerate(V)}
    arms = [p for p in PRIORS_ALL]
    res = []
    for j, ds in enumerate(D["datasets"]):
        F = D["families"][ds["family"]]
        S = scores[F["sets"][level]]
        n_test_of = {s: int(dt.heldout_mask(ds, s).sum()) for s in cfg["sr_splits"]}
        for s in cfg["sr_splits"]:
            P = np.array(C["pool"][ds["id"]][s], np.int64)
            if len(P) < 2:
                continue
            Z, E, SS = ev.get(j * nv + vi[s], P)
            fin = np.isfinite(Z) & np.isfinite(E)
            if fin.sum() < 2:
                continue
            P, Z, E, SS = P[fin], Z[fin], E[fin].astype(float), SS[fin].astype(float)
            nt = n_test_of[s]
            rec = {"dataset": ds["id"], "family": ds["family"], "split": s, "n_test": nt, "pool": int(len(P)),
                   "arms": {}}
            for p in arms:
                if p not in ("flat", "pub") and p not in S["logp"]:
                    continue
                lt = dt.renorm(dt.prior_logp(p, P, S, ds["subfield"], cfg["pub_alpha"]))
                post = lt + Z
                k = int(np.argmax(post))
                rec["arms"][p] = {"map_elpd": E[k] / nt, "map_rmse": float(np.sqrt(SS[k] / nt)),
                                  "bma_elpd": dt.bma_heldout(lt, Z, E) / nt, "map_key": C["keys"][P[k]]}
            b = C["pysr_best"].get(ds["id"], {}).get(s)
            if b is not None and b in set(P.tolist()):
                k = int(np.where(P == b)[0][0])
                rec["arms"]["pysr_best"] = {"map_elpd": E[k] / nt, "map_rmse": float(np.sqrt(SS[k] / nt)),
                                            "bma_elpd": None, "map_key": C["keys"][b]}
            res.append(rec)
    return res


def _sr_table(res, split):
    rr = [r for r in res if r["split"] == split]
    arms = [p for p in PRIORS_ALL + ["pysr_best"] if any(p in r["arms"] for r in rr)]
    lines = [f"| arm | n | MAP elpd/point | MAP − sym0 | MAP win/loss vs sym0 | BMA elpd/point | BMA − sym0 | "
             f"RMSE ratio to sym0 (geo. mean) |", "|---|---|---|---|---|---|---|---|"]
    out = {}
    for p in arms:
        sub = [r for r in rr if p in r["arms"] and "sym0" in r["arms"]]
        a = [r["arms"][p]["map_elpd"] for r in sub]
        d = [r["arms"][p]["map_elpd"] - r["arms"]["sym0"]["map_elpd"] for r in sub]
        b = [r["arms"][p]["bma_elpd"] for r in sub if r["arms"][p]["bma_elpd"] is not None]
        bd = [r["arms"][p]["bma_elpd"] - r["arms"]["sym0"]["bma_elpd"] for r in sub
              if r["arms"][p]["bma_elpd"] is not None]
        ratio = [np.log(r["arms"][p]["map_rmse"] / r["arms"]["sym0"]["map_rmse"]) for r in sub
                 if r["arms"][p]["map_rmse"] > 0 and r["arms"]["sym0"]["map_rmse"] > 0
                 and np.isfinite(r["arms"][p]["map_rmse"]) and np.isfinite(r["arms"]["sym0"]["map_rmse"])]
        win = sum(x > 1e-9 for x in d)
        loss = sum(x < -1e-9 for x in d)
        ma, sa, n = _ms(a)
        md, sd, _ = _ms(d)
        mb, sb, _ = _ms(b)
        mbd, sbd, _ = _ms(bd)
        gr = float(np.exp(np.mean(ratio))) if ratio else None
        out[p] = {"n": n, "map_elpd": ma, "map_minus_sym0": md, "map_minus_sym0_se": sd, "win": win, "loss": loss,
                  "bma_elpd": mb, "bma_minus_sym0": mbd, "bma_minus_sym0_se": sbd, "rmse_ratio_geo": gr}
        lines.append(f"| {p} | {n} | {_fmt(ma, sa)} | {_fmt(md, sd)} | {win}/{loss} | {_fmt(mb, sb)} | "
                     f"{_fmt(mbd, sbd)} | {_fmt(gr, None, 3)} |")
    return lines, out


def _restrict(C, keep):
    """Candidate sets of C restricted to the candidates with keep[c] true."""
    C2 = dict(C)
    C2["adjud"] = {d: [c for c in v if keep[c]] for d, v in C["adjud"].items()}
    C2["pool"] = {d: {s: [c for c in v if keep[c]] for s, v in p.items()} for d, p in C["pool"].items()}
    return C2


def report(design_path, cands_path, inv_path, out_md, out_json, run_id_path, cfg_json, ev_dir, scores_dir,
           pysr_dir, priors_dir, sub_dir=None, subfield_json=None, vcfg=None):
    cfg = _cfg(cfg_json)
    if vcfg is not None:
        cfg["variants"] = _cfg(vcfg)
    D = _load(design_path)
    C0 = _load(cands_path)
    INV = _load(inv_path)
    inv = [f is True for f in INV["invariant"]]
    C = _restrict(C0, inv)
    run_id = open(run_id_path).read().strip() if os.path.exists(run_id_path) else "local"
    scores = _load_scores(scores_dir, sorted(D["sets"]))
    cat, ev_secs, n_shards = _load_evidence(ev_dir)
    ev = Ev(cat)
    # compute accounting
    pysr_secs, key_secs, pysr_err = 0.0, 0.0, 0
    for f in sorted(os.listdir(pysr_dir)):
        if f.startswith("keys_") and f.endswith(".json"):
            R = _load(os.path.join(pysr_dir, f))
            pysr_secs += sum(t["seconds"] for t in R["tasks"])
            pysr_err += sum(t["error"] is not None for t in R["tasks"])
            key_secs += R.get("key_seconds", 0.0)
    prior_diag = []
    for root, _, files in os.walk(priors_dir):
        for f in files:
            if f.endswith(".json"):
                prior_diag.append(_load(os.path.join(root, f))["diag"])
    fit_secs = sum(d["seconds"] for d in prior_diag)
    score_secs = sum(v["seconds"] for s in scores.values() for k, v in s["diag"].items() if isinstance(v, dict))
    cpu = {"pysr_h": pysr_secs / 3600, "pysr_keys_h": key_secs / 3600, "priors_h": fit_secs / 3600,
           "evidence_h": ev_secs / 3600, "scores_h": score_secs / 3600,
           "units_filter_h": INV["seconds_wall"] * INV["procs"] / 3600}
    cpu["total_h"] = sum(cpu.values())
    J = {"run_id": run_id, "cpu_hours": cpu, "n_datasets": len(D["datasets"]), "families": {}, "levels": {}}
    L = ["# Data-adjudicated test of the learned priors", "",
         "Do the priors, which learn what people publish, put their mass on the forms that real data prefer? "
         "Design and definitions: `hsr/datatest.py`; settings: `config/datatest.yaml`; built by "
         "`snakemake --use-conda --cores 1 datatest` from the artifacts of GitHub Actions run "
         f"{run_id} (`.github/workflows/datatest.yml`).", ""]
    L += [f"Compute: {cpu['total_h']:.1f} CPU hours (PySR {cpu['pysr_h']:.1f}, canonicalising its equations "
          f"{cpu['pysr_keys_h']:.1f}, prior fits and samples {cpu['priors_h']:.1f}, evidence {cpu['evidence_h']:.1f} "
          f"in {n_shards} shards, prior scores {cpu['scores_h']:.1f}, units filter {cpu['units_filter_h']:.1f} "
          f"(wall time x processes)). PySR runs that failed: {pysr_err}.", ""]
    # ---- data
    L += ["## Data", "", "| family | subfield | datasets (eligible) | points | published forms | L1 leaves out | "
          "source | licence |", "|---|---|---|---|---|---|---|---|"]
    for f, F in D["families"].items():
        npts = sum(len(d["x"]) for d in D["datasets"] if d["family"] == f)
        L.append(f"| {f} | {F['subfield']} | {F['n_datasets']} ({F['n_eligible']}) | {npts} | {len(F['published'])} | "
                 f"{', '.join(F['provenance'])} | {F['citation']} | {F['license']} |")
        J["families"][f] = {k: v for k, v in F.items() if k != "published"} | {"points": npts}
    L += ["", f"{len(D['datasets'])} datasets, {sum(len(d['x']) for d in D['datasets'])} points. Prior sets: "
          + "; ".join(f"`{s}` leaves out {', '.join(v['drop_sources']) or 'nothing'}"
                      + (f" and every {v['drop_label']} model" if v["drop_label"] else "")
                      for s, v in sorted(D["sets"].items())) + ".", ""]
    nA = [len(v) for v in C["adjud"].values()]
    nA0 = [len(v) for v in C0["adjud"].values()]
    ninv = sum(inv)
    L += [f"Candidates: {len(C['keys'])} distinct forms ({C['n_raw']} before the limits of {cfg['max_consts']} "
          f"constants and {cfg['max_nodes']} nodes; dropped {C['dropped']}); {C['n_fits']} (candidate, data "
          f"version) fits. Units filter (hsr.properties.scale_invariant: a change of the units of x or y must be "
          f"absorbable by the constants; the data are scaled by their own RMS, so other forms, e.g. `x1`, "
          f"`sqrt(x1)`, `sin(x1)`, get an amplitude or rate for free): {ninv} of {len(inv)} forms kept "
          f"(check failed or timed out: {sum(f is None for f in INV['invariant'])}, left out). Adjudication sets: "
          f"{min(nA)}–{max(nA)} forms (mean {np.mean(nA):.0f}; {np.mean(nA0):.0f} before the units filter).", ""]
    J["units_filter"] = {"kept": ninv, "of": len(inv), "failed": sum(f is None for f in INV["invariant"]),
                         "mean_adjud_before": float(np.mean(nA0)), "mean_adjud_after": float(np.mean(nA))}
    pd_ = [d for d in prior_diag]
    L += ["Prior fits: " + f"{len(pd_)}; min P(finite tree) "
          f"{min(min(d['termination']) for d in pd_):.6f}; samples: "
          + "; ".join(f"{d['set']}/{d['prior']} {d['samples']['distinct_forms']} forms"
                      for d in sorted(pd_, key=lambda d: (d['set'], d['prior'])) if 'samples' in d) + ".", ""]
    priors_show = [p for p in PRIORS_ALL]
    # ---- (a) and (d)
    for level in LEVELS_ORDER:
        rows = {sub: _adjudicate(D, C, ev, scores, cfg, level, sub) for sub in ("all", "published", "nonpub")}
        JL = J["levels"][level] = {}
        title = {"L1": "L1: provenance sources left out (main result)", "L2": "L2: the whole subfield left out",
                 "L0": "L0: all twelve sources (circular reference)"}[level]
        L += [f"## (a) {title}", ""]
        r = rows["all"]
        if not r:
            continue
        L += [f"{len(r)} datasets. Data-preferred form K* (largest evidence): published in "
              f"{np.mean([x['kstar_published'] for x in r]):.0%} of datasets, in the {level} training forms in "
              f"{np.mean([x['kstar_seen'] for x in r]):.0%}; its data posterior mass is "
              f"{np.median([x['pD_kstar'] for x in r]):.2f} (median).", ""]
        lines, summ = _table_a(r, priors_show)
        L += lines + [""]
        JL["all"] = {"summary": summ}
        if level == "L1":
            r0 = _adjudicate(D, C0, ev, scores, cfg, level, "all")
            _, s0 = _table_a(r0, priors_show)
            ks0 = [x["kstar_key"] for x in r0]
            nonv = np.mean([not inv[x["kstar"]] for x in r0])
            L += [f"Without the units filter (all {len(C0['keys'])} forms): K* is not scale invariant in "
                  f"{nonv:.0%} of datasets (most often " + ", ".join(f"`{k}` ({n})" for k, n in
                                                                    Counter(ks0).most_common(4))
                  + "); log BF against flat: " + ", ".join(f"{p} {_fmt(s0[p]['log_bf_flat']['mean'])}"
                                                          for p in priors_show) + ".", ""]
            JL["unfiltered"] = {"summary": s0, "kstar_not_invariant": float(nonv)}
        for ref in ("sym0", "pub"):
            lines, pr = _paired(r, priors_show, ref)
            L += [f"Paired differences against {ref} (mean ± SE over datasets):", ""] + lines + [""]
            JL["all"][f"vs_{ref}"] = pr
        lines, fm = _family_means(r, priors_show, "log_bf_flat")
        L += ["log Bayes factor against the flat prior, by family:", ""] + lines + [""]
        JL["all"]["log_bf_by_family"] = fm
        seen = [x for x in r if x["kstar_seen"]]
        novel = [x for x in r if not x["kstar_seen"]]
        L += ["log P(K*) when K* is / is not among the training forms of the set:", "",
              "| prior | K* seen | K* novel |", "|---|---|---|"]
        JL["all"]["seen_novel"] = {}
        for p in priors_show:
            a = _ms([x["priors"][p]["logp_kstar"] for x in seen if p in x["priors"]])
            b = _ms([x["priors"][p]["logp_kstar"] for x in novel if p in x["priors"]])
            JL["all"]["seen_novel"][p] = {"seen": a, "novel": b}
            L.append(f"| {p} | {_fmt(a[0], a[1])} (n={a[2]}) | {_fmt(b[0], b[1])} (n={b[2]}) |")
        L += [""]
        # (d)
        L += [f"### (d) circularity at {level}: candidate set restricted", ""]
        JL["subsets"] = {}
        for sub in ("published", "nonpub"):
            rs = rows[sub]
            if not rs:
                continue
            lines, summ = _table_a(rs, priors_show, [m for m in METRICS_A if m[0] != "rank_kstar"])
            lines2, pr = _paired(rs, priors_show, "sym0")
            name = {"published": "published forms only", "nonpub": "published forms removed (PySR and sym0 forms)"}[sub]
            L += [f"{name}: {len(rs)} datasets.", ""] + lines + ["", "Against sym0:", ""] + lines2 + [""]
            JL["subsets"][sub] = {"summary": summ, "vs_sym0": pr, "n": len(rs)}
        # difference all vs subsets on the gain over sym0 / flat
        L += ["Gain over sym0 in log BF against flat, by candidate set (mean over datasets in both):", "",
              "| prior | all | published only | published removed |", "|---|---|---|---|"]
        JL["gain_by_subset"] = {}
        for p in priors_show:
            cells = []
            for sub in ("all", "published", "nonpub"):
                d = [x["priors"][p]["log_bf_flat"] - x["priors"]["sym0"]["log_bf_flat"] for x in rows[sub]
                     if p in x["priors"]]
                mm, se, n = _ms(d)
                cells.append(_fmt(mm, se))
                JL["gain_by_subset"].setdefault(p, {})[sub] = {"mean": mm, "se": se, "n": n}
            L.append(f"| {p} | " + " | ".join(cells) + " |")
        L += [""]
        if level == "L1":
            # ---- (b)
            L += ["## (b) Calibration (L1)", "",
                  "Every (dataset, candidate) pair of the adjudication sets, binned by the prior's renormalised mass. "
                  "If the data were drawn from the prior, the mean data posterior would equal the mean prior mass "
                  "in every bin.", ""]
            J["calibration"] = {}
            for p in ("tree_ad3", "hpy3_depth", "sym0", "pub"):
                if p not in ("pub",) and p not in scores[next(iter(scores))]["logp"]:
                    continue
                lines, cal = _calibration(r, scores, D, C, cfg, "L1", p)
                J["calibration"][p] = cal
                L += lines + [""]
                if p in ("tree_ad3", "hpy3_depth"):
                    L += _forms_table(cal["convention_artefacts"], f"convention artefacts ({p}): prior ≫ data") + [""]
                    L += _forms_table(cal["neglected"], f"neglected forms ({p}): data ≫ prior") + [""]
            J["datasets"] = [{k: v for k, v in x.items() if k != "_cal"} for x in r]
    # ---- (c)
    L += ["## (c) SR benchmark (L1 priors)", "",
          "Each split's proposal pool: PySR on the training points of the split, plus forward samples of sym0, "
          "tree_ad3 and hpy3_depth (L1 sets). Each prior selects the MAP form (log prior + Laplace evidence of the "
          "training points) and averages (BMA) over the pool; held-out log predictive density per held-out point "
          "(scaled data) and RMSE. pysr_best: PySR's own choice (model_selection = best), refitted.", ""]
    res = _sr(D, C, ev, scores, cfg)
    J["sr"] = {}
    for s in cfg["sr_splits"]:
        lines, o = _sr_table(res, s)
        L += [f"Split {s}:", ""] + lines + [""]
        J["sr"][s] = o
    J["sr_rows"] = res
    if sub_dir is not None:
        lines, JV = _variants_section(D, C, ev, scores, cfg, sub_dir, subfield_json)
        L += lines
        J["variants"] = JV
    L += ["## Caveats", "",
          "- Evidence is a Laplace approximation (hsr.likelihood); held-out densities are floored at "
          "LPD_FLOOR per point.",
          "- Data are scaled by their root-mean-square on the full dataset (shared by all candidates and splits).",
          "- Forms are scored by their code tree's probability (not the mass of all equivalent trees; "
          "see equivtrees.md); each prior is renormalised over the candidate set.",
          "- The candidate sets contain PySR forms found on all of a dataset's points (adjudication only; the SR "
          "benchmark pools use PySR runs on the training points).", ""]
    os.makedirs(os.path.dirname(out_md) or ".", exist_ok=True)
    with open(out_md, "w") as fh:
        fh.write("\n".join(L))
    _dump(J, out_json, indent=1)


LEVELS_ORDER = ("L1", "L2", "L0")


# ------------------------------------------------------- robustness variants
def _load_sub(sub_dir):
    """{(set, subfield): {prior: log P array}} of the subfield-only fits (rule datatest_subprior)."""
    out = {}
    for root, _, files in os.walk(sub_dir):
        for f in files:
            if f.endswith(".npz"):
                z = np.load(os.path.join(root, f))
                d = json.loads(str(z["diag"]))
                out.setdefault((d["set"], d["subfield"]), {})[d["prior"]] = z["logp"]
    return out


def _vsum(V, ref, fam_of, fams=None):
    """Summary of one evaluated variant against the reference evaluations ref {name: eval}."""
    a = V["adj"]
    ds = [d for d in a if fams is None or fam_of[d] in fams]
    out = {}
    for m in ("log_bf_flat", "heldout_cv", "heldout_hi", "heldout_lo"):
        out[m] = _ms([a[d][m] for d in ds])
    for r in ("sym0", "pub"):
        out[f"bf_minus_{r}"] = _ms([a[d]["log_bf_flat"] - ref[r]["adj"][d]["log_bf_flat"] for d in ds])
    out["bf_family_balanced"] = dv.family_balanced(a, fam_of, "log_bf_flat", fams)
    out["seen"] = _ms([a[d]["logp_kstar"] for d in ds if V["seen"][d]])
    out["novel"] = _ms([a[d]["logp_kstar"] for d in ds if not V["seen"][d]])
    sr = {}
    for s in ("cv0", "hi", "lo"):
        ks = [k for k in V["sr"] if k[1] == s and (fams is None or fam_of[k[0]] in fams)]
        bd = [V["sr"][k]["bma"] - ref["sym0"]["sr"][k]["bma"] for k in ks]
        md = [V["sr"][k]["map"] - ref["sym0"]["sr"][k]["map"] for k in ks]
        bf = [V["sr"][k]["bma"] - ref["flat"]["sr"][k]["bma"] for k in ks]
        sr[s] = {"bma": _ms([V["sr"][k]["bma"] for k in ks]), "bma_minus_sym0": _ms(bd), "map_minus_sym0": _ms(md),
                 "bma_minus_flat": _ms(bf), "map_win": int(sum(x > 1e-9 for x in md)),
                 "map_loss": int(sum(x < -1e-9 for x in md))}
    out["sr"] = sr
    return out


def _vrow(name, S):
    f = lambda t: _fmt(t[0], t[1])          # noqa: E731
    return (f"| {name} | {f(S['log_bf_flat'])} | {f(S['bf_minus_sym0'])} | {f(S['bf_minus_pub'])} | "
            f"{_fmt(S['bf_family_balanced'])} | {f(S['seen'])} | {f(S['novel'])} | {f(S['heldout_cv'])} | "
            f"{f(S['heldout_hi'])} | {f(S['heldout_lo'])} |")


def _srrow(name, S):
    cells = []
    for s in ("cv0", "hi", "lo"):
        x = S["sr"][s]
        cells += [_fmt(*x["bma_minus_sym0"][:2]), _fmt(*x["bma_minus_flat"][:2]), _fmt(*x["map_minus_sym0"][:2]),
                  f"{x['map_win']}/{x['map_loss']}"]
    return f"| {name} | " + " | ".join(cells) + " |"


VHEAD = ["| prior | log BF vs flat | − sym0 | − pub | family-balanced | log P(K*) seen | log P(K*) novel | "
         "held-out folds | extrap. hi | extrap. lo |", "|---|---|---|---|---|---|---|---|---|---|"]
SRHEAD = ["| prior | " + " | ".join(f"{s}: BMA − sym0 | {s}: BMA − flat | {s}: MAP − sym0 | {s}: MAP win/loss"
                                    for s in ("interp.", "top", "bottom")) + " |",
          "|---|" + "---|" * 12]


def _variants_section(D, C, ev, scores, cfg, sub_dir, subfield_json):
    VC = cfg["variants"]
    sub = _load_sub(sub_dir)
    with open(subfield_json) as fh:
        SFJ = json.load(fh)
    w_sub = {p: SFJ["results"][f"r0/equal/{p}"]["loso"]["weights"]["w"] for p in VC["subfield_priors"]}
    cache = dv.Cache(D, C, ev, scores, cfg)
    fam_of = {d["id"]: d["family"] for d in D["datasets"]}
    amb = set(VC["ambiguous_families"])
    clear = sorted({f for f in fam_of.values() if f not in amb})
    alpha = cfg["pub_alpha"]
    tgrid = sorted(set(VC["tau_curve"]) | set(VC["tau_lofo"]) | set(VC["tau_prespecified"].values()))
    out_lines = ["## Robustness variants: tempered, subfield-conditioned and flat-mixture priors", "",
                 "No refitting of candidates: the saved evidence and held-out densities of the run above. Each variant "
                 "is renormalised over the candidate set (adjudication) or the pool (SR benchmark). Pre-specified tau "
                 "(results/grammar/lookalike_tempering.md, design A, equal weighting, leave-one-truth-form-out median): "
                 + ", ".join(f"{p} {t}" for p, t in VC["tau_prespecified"].items()) + ". LOFO: the parameter "
                 "maximising the family-balanced mean log BF against flat on the other 12 families, applied to the "
                 f"held-out family (tau grid {VC['tau_lofo']}; mixture weight grid {VC['w_mix']}). Subfield prior: "
                 "w P_f + (1 - w) P_pooled as hsr.subfield.mix, P_f trained on the L1 set's models of the data's "
                 "subfield (seed 0, equal weighting, as the subfield experiment's r0), shared w from "
                 "results/grammar/subfield.json: " + ", ".join(f"{p} {w}" for p, w in w_sub.items()) + ". Subfield of "
                 "each family: config datatest.families.*.subfield; ambiguous families (left out in the sensitivity "
                 "rows): " + ", ".join(f"{f} ({VC['ambiguous_why'][f]})" for f in sorted(amb)) + ".", ""]
    JV = {"tau_prespecified": VC["tau_prespecified"], "w_sub": w_sub, "ambiguous": sorted(amb), "levels": {}}
    for level in ("L1", "L2"):
        def base(p):
            def fn(ds, idx):
                S = scores[D["families"][ds["family"]]["sets"][level]]
                return dt.prior_logp(p, idx, S, ds["subfield"], alpha)
            return fn
        R = {}

        def run(name, fn):
            ev_ = dv.evaluate(cache, fn)
            R[name] = ev_
        for p in ["flat", "pub"] + [q for q in VC["priors"]]:
            run(p, base(p))
        for p in VC["priors"]:
            for t in tgrid:
                run(f"{p}^{t}", (lambda b, t: lambda ds, idx: dv.temper(b(ds, idx), t))(base(p), t))
            for w in VC["w_mix"]:
                run(f"mix({p},{w})", (lambda b, w: lambda ds, idx: dv.mix_flat(b(ds, idx), w))(base(p), w))
        if level == "L1":
            for p in VC["subfield_priors"]:
                def sfn(ds, idx, p=p):
                    st = D["families"][ds["family"]]["sets"]["L1"]
                    S = scores[st]
                    lf = sub[(st, ds["subfield"])][p][idx]
                    return dv.mix_sub(lf, dt.prior_logp(p, idx, S, ds["subfield"], alpha), w_sub[p])
                run(f"sub({p})", sfn)
                for t in VC["tau_lofo"]:
                    run(f"sub({p})^{t}", (lambda b, t: lambda ds, idx: dv.temper(b(ds, idx), t))(sfn, t))
        # seen flags of K* at this level
        seen = {}
        for a in cache.adj:
            S = scores[D["families"][a["ds"]["family"]]["sets"][level]]
            seen[a["ds"]["id"]] = bool(S["seen"][a["A"][a["kstar"]]])
        for v in R.values():
            v["seen"] = seen
        choices = {}
        heads = []
        for p in VC["priors"]:
            names = [f"{p}^{t}" for t in VC["tau_lofo"]]
            R[f"{p}^LOFO"], choices[f"{p}^LOFO"] = dv.lofo(R, names, fam_of)
            R[f"{p}^LOFO"]["seen"] = seen
            names = [f"mix({p},{w})" for w in VC["w_mix"]]
            R[f"mix({p},LOFO)"], choices[f"mix({p},LOFO)"] = dv.lofo(R, names, fam_of)
            R[f"mix({p},LOFO)"]["seen"] = seen
            heads += [p, f"{p}^{VC['tau_prespecified'][p]}", f"{p}^LOFO", f"mix({p},LOFO)"]
            if level == "L1" and p in VC["subfield_priors"]:
                names = [f"sub({p})^{t}" for t in VC["tau_lofo"]]
                R[f"sub({p})^LOFO"], choices[f"sub({p})^LOFO"] = dv.lofo(R, names, fam_of)
                R[f"sub({p})^LOFO"]["seen"] = seen
                heads += [f"sub({p})", f"sub({p})^LOFO"]
        summ = {n: _vsum(R[n], R, fam_of) for n in ["flat", "pub"] + heads}
        JL = JV["levels"][level] = {"summary": summ,
                                    "choices": {k: {f: c for f, c in v.items()} for k, v in choices.items()}}
        out_lines += [f"### {level}: adjudication", ""] + VHEAD
        out_lines += [_vrow(n, summ[n]) for n in ["flat", "pub"] + heads] + [""]
        out_lines += ["LOFO choices (held-out family: parameter): " + "; ".join(
            f"{k} " + ", ".join(f"{f}: {c.split('^')[-1] if '^' in c else c.split(',')[-1].rstrip(')')}"
                                for f, c in sorted(v.items())) for k, v in choices.items()) + ".", ""]
        out_lines += [f"### {level}: SR benchmark (held-out log density per point; pools as above)", ""] + SRHEAD
        out_lines += [_srrow(n, summ[n]) for n in ["flat", "pub"] + heads] + [""]
        # tempering curve
        out_lines += [f"### {level}: tempering curve (sensitivity; mean log BF vs flat / family-balanced)", "",
                      "| prior | " + " | ".join(f"tau {t}" for t in VC["tau_curve"]) + " |",
                      "|---|" + "---|" * len(VC["tau_curve"])]
        JL["tau_curve"] = {}
        for p in VC["priors"]:
            cells = []
            JL["tau_curve"][p] = {}
            for t in VC["tau_curve"]:
                m = _ms([v["log_bf_flat"] for v in R[f"{p}^{t}"]["adj"].values()])[0]
                fb = dv.family_balanced(R[f"{p}^{t}"]["adj"], fam_of, "log_bf_flat")
                JL["tau_curve"][p][str(t)] = {"mean": m, "family_balanced": fb,
                                              "bma_minus_sym0_hi": _vsum(R[f"{p}^{t}"], R, fam_of)["sr"]["hi"][
                                                  "bma_minus_sym0"][0]}
                cells.append(f"{m:.2f} / {fb:.2f}")
            out_lines.append(f"| {p} | " + " | ".join(cells) + " |")
        out_lines += [""]
        if level == "L1":
            names = ["flat", "pub"] + [n for n in heads if n.startswith("sub(") or n in VC["subfield_priors"]]
            sc = {n: _vsum(R[n], R, fam_of, clear) for n in names}
            JL["unambiguous_families"] = sc
            out_lines += [f"### L1, unambiguous families only ({', '.join(clear)})", ""] + VHEAD
            out_lines += [_vrow(n, sc[n]) for n in names] + [""]
    return out_lines, JV


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"fetch": fetch, "spec": spec, "design": design, "pysr": pysr, "pysr_keys": pysr_keys, "prior": prior,
     "candidates": candidates, "invariance": invariance, "subprior": subprior, "evidence": evidence, "score": score, "report": report}[cmd](*args)

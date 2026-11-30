"""Equivalent trees (hsr.equivtrees): the tree priors' mass on non-canonical
trees, the mass of each test form's whole class of trees, and the scores of
three proper fixes. Steps (rules in workflow/rules/equivtrees.smk; the fnprior
environment):

  fit          train every prior on a run's training forms (as hpyv_score.py
               and fnprior_score.py do, seed 0) and pickle its snapshots,
               with the run's test forms and their codes
  sample       forward samples of every prior
  canon        R and R* (hsr.equivtrees.Classifier) of every distinct
               sampled tree and every test code (one shard of them)
  merge        the canon shards as one map
  constrained  (iii): forbidden configurations, properness of the
               constrained priors and their residual mass on non-canonical
               trees (importance weights on the forward samples)
  enum         per test form (one shard): rearrangement class N(K), its exact
               mass E(K), the sampled remainder, and every fix's log P
  report       results/grammar/equivtrees.md / .json
"""
import json
import math
import os
import pickle
import sys
import tempfile
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hsr import equivtrees as eq  # noqa: E402
from hsr import treecode as tc  # noqa: E402

SPEC_ARGS = ("n", "drop_L", "drop_R", "graph", "depth_cap", "source")


def _load(p):
    with open(p) as fh:
        return json.load(fh)


def _dump(obj, p):
    with open(p, "w") as fh:
        json.dump(obj, fh)


# -------------------------------------------------------------------- fit
def fit(folds_path, out, variants_json, priors_csv, sweeps, keep):
    from hsr.adaptor import TreeAdaptor
    from hsr.fixed_prior import key_to_tree
    from hsr.fnprior_tools import train
    from hsr.pyp import ContextSpec, TreeHPY
    F = _load(folds_path)
    fold = F["folds"][0]
    variants = json.loads(variants_json)
    sweeps, keep = int(sweeps), int(keep)
    train_keys = fold["train"]
    codes = {}
    for k in set(train_keys) | set(fold["test"]):
        codes[k] = key_to_tree(k)
    trees = [codes[k] for k in train_keys if codes[k] is not None]
    priors = {}
    fn_check = None
    for name in priors_csv.split(","):
        t0 = time.time()
        if name == "fnprior_kn":
            from hsr.fnprior_tools import score
            with tempfile.TemporaryDirectory() as tmp:
                kp = train(train_keys, False, 2, tmp, "eq")
                priors[name] = eq.Prior.from_fnprior(name, kp)
                # the tree table reproduces fnprior's own score of every test form
                tk = sorted(k for k in set(fold["test"]) if codes[k] is not None)
                own = score(kp, tk)
                dev = [abs(o - priors[name].logp(codes[k])) for k, o in zip(tk, own) if o is not None]
                fn_check = {"n": len(dev), "max_abs_diff": max(dev) if dev else None}
                print("fnprior table vs score", fn_check, flush=True)
        else:
            var = variants[name]
            spec = ContextSpec(**{k: var[k] for k in SPEC_ARGS if k in var})
            if var.get("model", "hpy") == "adaptor":
                m = TreeAdaptor(spec, mode=var["mode"], seed=0).fit(trees, None, sweeps, keep)
            else:
                m = TreeHPY(spec, seed=0).fit(trees, None, sweeps, keep)
            priors[name] = eq.Prior.from_model(name, m)
        print(name, f"{time.time() - t0:.0f}s", flush=True)
    train_set = set(train_keys)
    novel = fold.get("novel") or [k not in train_set for k in fold["test"]]
    test = {"keys": fold["test"], "novel": [bool(x) for x in novel],
            "sources": fold.get("test_sources") or [""] * len(fold["test"]),
            "codes": {k: (eq.prefix(codes[k]) if codes[k] is not None else None) for k in set(fold["test"])}}
    train_codes = Counter(eq.prefix(codes[k]) for k in train_keys if codes[k] is not None)
    with open(out, "wb") as fh:
        pickle.dump({"priors": priors, "test": test, "train_codes": dict(train_codes),
                     "n_train": len(train_keys), "fnprior_check": fn_check}, fh)


def _models(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


# ----------------------------------------------------------------- sample
def sample(models, out, n, seed):
    M = _models(models)
    n, seed = int(n), int(seed)
    res = {"n": n, "seed": seed, "priors": {}}
    for j, (name, pr) in enumerate(M["priors"].items()):
        t0 = time.time()
        S = pr.sample(n, seed=seed + 1000 * j)
        c = Counter(eq.prefix(t) for t in S if t is not None)
        res["priors"][name] = {"none": sum(t is None for t in S), "counts": dict(c)}
        pr.clear_memo()
        print(name, len(c), "distinct", f"{time.time() - t0:.0f}s", flush=True)
    _dump(res, out)


# ------------------------------------------------------------------ canon
def _all_trees(samples, models):
    S = _load(samples)
    M = _models(models)
    keys = set()
    for d in S["priors"].values():
        keys |= set(d["counts"])
    keys |= {c for c in M["test"]["codes"].values() if c is not None}
    return sorted(keys)


def canon(samples, models, shard, out, cpu_limit, max_nodes):
    i, n = (int(x) for x in shard.split("of"))
    mine = _all_trees(samples, models)[i::n]
    C = eq.Classifier(float(cpu_limit), int(max_nodes), wall=eq.WALL_FACTOR * float(cpu_limit))
    res = {}
    t0 = time.time()
    for j, p in enumerate(mine):
        st, rep = C.rstar(eq.unprefix(p))
        r = C.R.get(p) or C.r(eq.unprefix(p))
        res[p] = {"r_status": r[0], "r": r[1], "key": r[2], "status": st, "rep": rep}
        if j % 500 == 0:
            print(f"{j}/{len(mine)} {time.time() - t0:.0f}s", flush=True)
    _dump({"shard": shard, "cpu_limit": float(cpu_limit), "max_nodes": int(max_nodes), "map": res}, out)


def merge(out, *parts):
    res = {}
    meta = None
    for p in parts:
        d = _load(p)
        meta = {k: d[k] for k in ("cpu_limit", "max_nodes")}
        res.update(d["map"])
    _dump({**(meta or {}), "map": res}, out)


def _is_canonical(rec, p):
    return rec["r_status"] == "ok" and rec["r"] == p


def _mass(counts, n_none, n, cmap):
    """Fractions of the forward samples by kind."""
    m = Counter()
    m["none (over 200 nodes or outside the space)"] = n_none
    for p, c in counts.items():
        rec = cmap[p]
        if rec["r_status"] == "ok":
            m["canonical" if rec["r"] == p else "noncanonical"] += c
        else:
            m[rec["r_status"]] += c
    return {k: v / n for k, v in m.items()}


# ------------------------------------------------------------ constrained
def constrained(models, samples, canon_path, out, min_count):
    M = _models(models)
    S = _load(samples)
    cmap = _load(canon_path)["map"]
    canon_trees = [eq.unprefix(p) for p in M["train_codes"]]
    nonc = Counter()
    for d in S["priors"].values():
        for p, c in d["counts"].items():
            rec = cmap[p]
            if _is_canonical(rec, p):
                canon_trees.append(eq.unprefix(p))
            elif rec["r_status"] == "ok" or rec["r_status"] == "nox":
                nonc[eq.unprefix(p)] += c
    forb = eq.learn_forbidden(canon_trees, nonc, int(min_count))
    res = {"min_count": int(min_count), "forbidden": sorted([list(c) for c in forb], key=str), "priors": {}}
    test_codes = [c for c in M["test"]["codes"].values() if c is not None]
    for name, pr in M["priors"].items():
        cp = eq.ConstrainedPrior(pr, forb)
        term = cp.termination(0)
        # importance weights P'(T) / P(T) on the forward samples of P
        n = S["n"]
        m = Counter()
        tot = 0.0
        for p, c in S["priors"][name]["counts"].items():
            t = eq.unprefix(p)
            lp, lq = pr.logp(t), cp.logp(t)
            w = math.exp(lq - lp) if np.isfinite(lq) else 0.0
            rec = cmap[p]
            kind = ("canonical" if rec["r"] == p else "noncanonical") if rec["r_status"] == "ok" else rec["r_status"]
            m[kind] += c * w / n
            tot += c * w / n
            cp.clear_memo()
            pr.clear_memo()
        n_forb = sum(1 for c in test_codes if not np.isfinite(cp.logp(eq.unprefix(c))))
        cp.clear_memo()
        res["priors"][name] = {"termination": {k: term[k] for k in ("p_finite", "total_min", "total_max")},
                               "mass": dict(m), "sampled_support_mass": tot, "test_codes_forbidden": n_forb}
        print(name, "P(finite)", round(term["p_finite"], 6), "test codes forbidden", n_forb, dict(m), flush=True)
    _dump(res, out)


# ------------------------------------------------------------------- enum
def enum(models, samples, canon_path, constrained_path, shard, out, cap, ins_cap, extra_nodes, n_check):
    i, n = (int(x) for x in shard.split("of"))
    cap, ins_cap, extra_nodes, n_check = int(cap), int(ins_cap), int(extra_nodes), int(n_check)
    total_cap = 2 * cap + 10 * ins_cap
    M = _models(models)
    S = _load(samples)
    cmap = _load(canon_path)["map"]
    forb = {tuple(c) for c in _load(constrained_path)["forbidden"]}
    priors = M["priors"]
    cons = {name: eq.ConstrainedPrior(pr, forb) for name, pr in priors.items()}
    N = S["n"]
    by_rep = {name: defaultdict(list) for name in priors}
    for name, d in S["priors"].items():
        for p, c in d["counts"].items():
            rec = cmap[p]
            if rec["status"] == "ok":
                by_rep[name][rec["rep"]].append((p, c))
    codes = sorted({c for c in M["test"]["codes"].values() if c is not None})[i::n]
    cpu = _load(canon_path).get("cpu_limit", eq.CPU_LIMIT)
    C = eq.Classifier(cpu, _load(canon_path).get("max_nodes", eq.MAX_NODES), wall=eq.WALL_FACTOR * cpu)
    rng = np.random.default_rng(i)
    res = {}
    t0 = time.time()
    for j, p in enumerate(codes):
        t = eq.unprefix(p)
        rec = cmap[p]
        rep = rec["rep"] if rec["status"] == "ok" else None
        seeds = [(t, cap)] + ([(eq.unprefix(rep), cap)] if rep is not None and rep != p else [])
        n_ins = 0
        if rep is not None and ins_cap > 0:
            # one redundant step away (a constant subtree, an absorbed scale or
            # offset, a sign): kept only if the full pipeline puts it in the class
            for v in eq.insertions(eq.unprefix(rep)):
                if C.rstar(v)[1] == rep:
                    seeds.append((v, ins_cap))
                    n_ins += 1
        members, complete, n_fail = set(), True, 0
        for sd, cp_ in seeds:
            if len(members) >= total_cap:
                complete = False
                break
            lab, comp = eq.rearrangements(sd, cap=cp_, extra_nodes=extra_nodes)
            complete &= comp
            ls = eq.label(sd)
            for u in lab:
                if u == ls or eq.same_expression(u, ls):
                    members.add(eq.unlabel(u))
                else:
                    n_fail += 1
        members = sorted(members, key=eq.prefix)
        mset = {eq.prefix(u) for u in members}
        # full-pipeline check of a few members: same class as the code
        agree = None
        if rep is not None and n_check > 0:
            pick = rng.choice(len(members), size=min(n_check, len(members)), replace=False)
            agree = [C.rstar(members[k])[1] == rep for k in pick]
        o = {"nodes": tc.size(t), "rep": rep, "status": rec["status"], "code_canonical": _is_canonical(rec, p),
             "n_members": len(members), "n_insertion_seeds": n_ins, "complete": complete, "n_not_identical": n_fail,
             "full_check": agree, "lp_code": {}, "lp_rep": {}, "lp_members": {}, "remainder": {},
             "lp_code_constrained": {}, "lp_rep_constrained": {}}
        for name, pr in priors.items():
            lps = [pr.logp(u) for u in members]
            o["lp_code"][name] = pr.logp(t)
            o["lp_rep"][name] = pr.logp(eq.unprefix(rep)) if rep is not None else None
            o["lp_members"][name] = float(np.logaddexp.reduce(lps)) if lps else -math.inf
            o["remainder"][name] = (sum(c for q, c in by_rep[name].get(rep, []) if q not in mset) / N
                                    if rep is not None else 0.0)
            cp = cons[name]
            o["lp_code_constrained"][name] = cp.logp(t)
            o["lp_rep_constrained"][name] = cp.logp(eq.unprefix(rep)) if rep is not None else None
            pr.clear_memo()
            cp.clear_memo()
        res[p] = o
        if j % 20 == 0:
            print(f"{j}/{len(codes)} {time.time() - t0:.0f}s members {len(members)}", flush=True)
    _dump({"shard": shard, "cap": cap, "extra_nodes": extra_nodes, "forms": res}, out)


# ----------------------------------------------------------------- report
BINS = [(1, 5), (6, 9), (10, 14), (15, 19), (20, 10**6)]


def _bin(nodes):
    for a, b in BINS:
        if a <= nodes <= b:
            return f"{a}-{b}" if b < 10**6 else f"{a}+"


def _mean(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def _fmt(v, d=2):
    return "" if v is None else f"{v:.{d}f}"


def run_tables(run, models, samples, canon_path, constrained_path, enum_parts):
    M = _models(models)
    S = _load(samples)
    cmap = _load(canon_path)["map"]
    cons = _load(constrained_path)
    forms = {}
    for p in enum_parts:
        forms.update(_load(p)["forms"])
    names = list(M["priors"])
    N = S["n"]
    mass = {nm: _mass(S["priors"][nm]["counts"], S["priors"][nm]["none"], N, cmap) for nm in names}
    # normalisers (upper bounds: unclassified samples counted in)
    unknown = ("timeout", "large", "invalid", "uncodable")
    z_valid = {nm: mass[nm].get("canonical", 0) + mass[nm].get("noncanonical", 0)
               + sum(mass[nm].get(u, 0) for u in unknown) for nm in names}
    z_canon = {nm: mass[nm].get("canonical", 0) + sum(mass[nm].get(u, 0) for u in unknown) for nm in names}
    T = M["test"]
    pairs = []
    for k, nv, src in zip(T["keys"], T["novel"], T["sources"]):
        c = T["codes"].get(k)
        if c is None or c not in forms:
            continue
        pairs.append((k, nv, src, forms[c]))
    scores = {fx: {nm: [] for nm in names} for fx in ("current", "i_form", "ii_canonical", "iii_constrained")}
    delta = {nm: [] for nm in names}
    delta_e = {nm: [] for nm in names}
    rows = []
    for k, nv, src, o in pairs:
        for nm in names:
            lc = o["lp_code"][nm]
            lclass = np.logaddexp(o["lp_members"][nm], math.log(o["remainder"][nm]) if o["remainder"][nm] > 0 else -math.inf)
            lrep = o["lp_rep"][nm] if o["lp_rep"][nm] is not None else lc
            lclass = max(lclass, lc) if o["rep"] is None else lclass
            scores["current"][nm].append(lc)
            scores["i_form"][nm].append(lclass - math.log(z_valid[nm]))
            scores["ii_canonical"][nm].append(lrep - math.log(z_canon[nm]))
            lcc = o["lp_rep_constrained"][nm] if o["lp_rep_constrained"][nm] is not None else o["lp_code_constrained"][nm]
            scores["iii_constrained"][nm].append(lcc)
            delta[nm].append(lclass - lc)
            delta_e[nm].append(o["lp_members"][nm] - lc)
        rows.append((nv, o["nodes"], o))
    novel = np.array([r[0] for r in rows], bool)
    nodes = np.array([r[1] for r in rows])
    summary = {}
    for fx, d in scores.items():
        summary[fx] = {}
        for nm in names:
            v = np.array(d[nm], float)
            fin = np.isfinite(v)
            a, s, nv_ = _mean(v), _mean(v[~novel]), _mean(v[novel])
            summary[fx][nm] = {"all": a, "seen": s, "novel": nv_, "gap": None if s is None or nv_ is None else s - nv_,
                               "n_minus_inf": int((~fin).sum())}
    by_size = {}
    for nm in names:
        dv, de = np.array(delta[nm]), np.array(delta_e[nm])
        by_size[nm] = {}
        for grp, msk in (("seen", ~novel), ("novel", novel)):
            for a, b in BINS:
                sel = msk & (nodes >= a) & (nodes <= b)
                by_size[nm][f"{grp} {_bin(a)}"] = {"n": int(sel.sum()), "delta": _mean(dv[sel]),
                                                   "delta_rearr": _mean(de[sel])}
            by_size[nm][f"{grp} all"] = {"n": int(msk.sum()), "delta": _mean(dv[msk]), "delta_rearr": _mean(de[msk])}
    # canonical vs non-canonical codes: how much of the gap is the code not
    # being its own form's canonical tree (log P(R*(code)) - log P(code))
    canon_code = np.array([bool(r[2]["code_canonical"]) for r in rows], bool)
    by_code = {}
    for nm in names:
        dv, de = np.array(delta[nm]), np.array(delta_e[nm])
        rep_gain = np.array([(r[2]["lp_rep"][nm] - r[2]["lp_code"][nm]) if r[2]["lp_rep"][nm] is not None else 0.0
                             for r in rows])
        by_code[nm] = {}
        for grp, msk in (("seen", ~novel), ("novel", novel)):
            for cn, cm in (("canonical code", canon_code), ("non-canonical code", ~canon_code)):
                sel = msk & cm
                by_code[nm][f"{grp}, {cn}"] = {"n": int(sel.sum()), "delta": _mean(dv[sel]),
                                               "delta_rearr": _mean(de[sel]), "rep_minus_code": _mean(rep_gain[sel])}
    os_ = [r[2] for r in rows]
    checks = [x for o in os_ for x in (o["full_check"] or [])]
    diag = {"pairs": len(pairs), "pairs_uncoded": sum(1 for k in T["keys"] if T["codes"].get(k) is None),
            "distinct_codes": len(forms),
            "codes_not_canonical": sum(1 for o in forms.values() if not o["code_canonical"]),
            "codes_status": dict(Counter(o["status"] for o in forms.values())),
            "members_median": float(np.median([o["n_members"] for o in forms.values()])),
            "members_max": int(max(o["n_members"] for o in forms.values())),
            "closures_capped": sum(1 for o in forms.values() if not o["complete"]),
            "rearrangements_not_identical": sum(o["n_not_identical"] for o in forms.values()),
            "full_check_agree": [int(sum(checks)), len(checks)],
            "fnprior_table_check": M.get("fnprior_check"),
            "members_by_size": {_bin(a): _mean([o["n_members"] for o in forms.values() if a <= o["nodes"] <= b])
                                for a, b in BINS}}
    return {"run": run, "n_samples": N, "mass": mass, "z_valid": z_valid, "z_canonical": z_canon,
            "constrained": {nm: cons["priors"][nm] for nm in names}, "n_forbidden": len(cons["forbidden"]),
            "summary": summary, "delta_by_size": by_size, "delta_by_code": by_code, "diag": diag, "priors": names,
            "pairs_code_noncanonical": int((~canon_code).sum())}


def report(md, js, notes, *args):
    """notes: hand-written findings (markdown) put after the summary table;
    args: groups of 'run models samples canon constrained enum1,enum2,...'."""
    runs = []
    for j in range(0, len(args), 6):
        run, models, samples, canon_path, cons, enums = args[j:j + 6]
        runs.append(run_tables(run, models, samples, canon_path, cons, enums.split(",")))
    _dump({"runs": runs}, js)
    L = ["# Equivalent trees: prior mass outside each form's canonical tree", "",
         "Generated by `snakemake equivtrees` (workflow/rules/equivtrees.smk, workflow/scripts/equivtrees.py, "
         "hsr/equivtrees.py). Every tree prior gives probability to expression trees; a form is scored by the "
         "probability of one tree, its code C(K). Many trees denote the same form (a + x and x + a, a/x and "
         "a*inv(x), ...). A tree T is canonical if R(T) = C(F(T)) = T, F the corpus canonicaliser "
         "(hsr.canonical.canonicalise, then generalise); a form's class is every tree with the same fixed point R*.",
         "", "P(class) = E + remainder: E is the exact mass of the trees reachable from the code by exact "
         "rearrangements (commutativity and associativity of + and *, A-(B+C) = (A-B)-C and the like, "
         "A/B = A*inv(B), inv(inv(A)) = A, inv(A/B) = B/A; each checked to be the same sympy expression), and "
         "the remainder is the fraction of forward samples in the class but not among those trees "
         "(unbiased).", ""]
    L += ["## Summary", "",
          "Non-canonical share: forward-sample mass on trees that have a form but are not its canonical tree. "
          "Delta: mean log P(class) - log P(code) over seen / novel test pairs. Headline score: fix (ii), the "
          "prior conditioned on canonical trees, log P(R*(code)) - log P(canonical) (adopted with the canon "
          "branch); current: log P(code); (i): the form-level prior. All, seen, novel: mean log P per test pair; "
          "gap: mean seen minus mean novel.", "",
          "| run | prior | non-canonical share | delta seen | delta novel | (ii) all / seen / novel | gap (ii) | all: current / (i) | gap: current / (i) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for R in runs:
        for p in R["priors"]:
            m = R["mass"][p]
            c, nc = m.get("canonical", 0), m.get("noncanonical", 0)
            ds = R["delta_by_size"][p]
            sm = R["summary"]
            L.append(f"| {R['run']} | {p} | {_fmt(nc / (c + nc), 3)} | {_fmt(ds['seen all']['delta'])} | "
                     f"{_fmt(ds['novel all']['delta'])} | "
                     + " / ".join(_fmt(sm["ii_canonical"][p][k]) for k in ("all", "seen", "novel")) + " | "
                     + _fmt(sm["ii_canonical"][p]["gap"]) + " | "
                     + " / ".join(_fmt(sm[f][p]["all"]) for f in ("current", "i_form")) + " | "
                     + " / ".join(_fmt(sm[f][p]["gap"]) for f in ("current", "i_form")) + " |")
    L.append("")
    with open(notes) as fh:
        L += [fh.read().rstrip(), ""]
    for R in runs:
        nm = R["priors"]
        L += [f"## {R['run']}", "", f"{R['n_samples']} forward samples per prior.", "",
              "### (a) Mass on trees by kind (forward samples)", ""]
        kinds = ["canonical", "noncanonical", "nox", "timeout", "large", "invalid", "uncodable",
                 "none (over 200 nodes or outside the space)"]
        L += ["| prior | " + " | ".join(kinds) + " | non-canonical share of trees with a form |",
              "|---|" + "---|" * (len(kinds) + 1)]
        for p in nm:
            m = R["mass"][p]
            c, nc = m.get("canonical", 0), m.get("noncanonical", 0)
            L.append(f"| {p} | " + " | ".join(_fmt(m.get(k, 0), 3) for k in kinds)
                     + f" | {_fmt(nc / (c + nc) if c + nc else None, 3)} |")
        L += ["", "nox: no variable (a constant); timeout/large/invalid/uncodable: no form found "
              "(CPU limit, too many nodes, canonicaliser failure, form not codable); these are counted as valid "
              "in the normalisers below, so that the fixed priors sum to at most one.", "",
              "### (b) log P(class) - log P(code), mean over test pairs, by node count", "",
              "Total (rearrangements only in brackets).", "",
              "| prior | " + " | ".join(k for k in R["delta_by_size"][nm[0]]) + " |",
              "|---|" + "---|" * len(R["delta_by_size"][nm[0]])]
        for p in nm:
            L.append(f"| {p} | " + " | ".join(f"{_fmt(v['delta'])} ({_fmt(v['delta_rearr'])})"
                                             for v in R["delta_by_size"][p].values()) + " |")
        L.append("| pairs | " + " | ".join(str(v["n"]) for v in R["delta_by_size"][nm[0]].values()) + " |")
        L += ["", f"The enumerated part of a class is capped, so for large forms E and the difference are lower "
              f"bounds. By whether the code is canonical ({R['pairs_code_noncanonical']} of {R['diag']['pairs']} "
              "pairs are not): total (rearrangements only) [log P(R*(code)) - log P(code)].", "",
              "| prior | " + " | ".join(k for k in R["delta_by_code"][nm[0]]) + " |",
              "|---|" + "---|" * len(R["delta_by_code"][nm[0]])]
        for p in nm:
            L.append(f"| {p} | " + " | ".join(f"{_fmt(v['delta'])} ({_fmt(v['delta_rearr'])}) [{_fmt(v['rep_minus_code'])}]"
                                             for v in R["delta_by_code"][p].values()) + " |")
        L.append("| pairs | " + " | ".join(str(v["n"]) for v in R["delta_by_code"][nm[0]].values()) + " |")
        d = R["diag"]
        L += ["", f"Distinct test codes {d['distinct_codes']} ({d['pairs']} pairs; {d['pairs_uncoded']} pairs not "
              f"codable, left out as in the headline scores). Codes that are not canonical (R(C(K)) differs from "
              f"C(K)): {d['codes_not_canonical']}; their status {d['codes_status']}. Rearrangement class size: "
              f"median {d['members_median']:.0f}, max {d['members_max']} (cap reached for "
              f"{d['closures_capped']}); mean by node count {json.dumps({k: round(v, 1) if v else v for k, v in d['members_by_size'].items()})}. "
              f"Rearrangements failing the sympy identity check: {d['rearrangements_not_identical']}. Full-pipeline "
              f"check of random members (same class as the code): {d['full_check_agree'][0]}/{d['full_check_agree'][1]}. "
              f"fnprior as a tree table vs fnprior's own score of the test forms: {d['fnprior_table_check']}.",
              "", "### Fixes: mean log P per test pair", "",
              "current: log P(code). (i) form-level: log P(class) - log P(valid). (ii) conditioned on canonical "
              "trees: log P(R*(code)) - log P(canonical). (iii) constrained coding: forbidden local configurations "
              f"({R['n_forbidden']}) get probability zero, the rest renormalised at each node.", "",
              "| fix | prior | all | seen | novel | gap | -inf pairs |", "|---|---|---|---|---|---|---|"]
        for fx, d2 in R["summary"].items():
            order = sorted(nm, key=lambda p: -(d2[p]["all"] or -1e9))
            for p in order:
                v = d2[p]
                L.append(f"| {fx} | {p} | {_fmt(v['all'])} | {_fmt(v['seen'])} | {_fmt(v['novel'])} | "
                         f"{_fmt(v['gap'])} | {v['n_minus_inf']} |")
        L += ["", "Normalisers: " + ", ".join(f"{p}: P(valid) {R['z_valid'][p]:.3f}, P(canonical) "
                                              f"{R['z_canonical'][p]:.3f}" for p in nm) + ".", "",
              "### (iii) constrained priors: properness and residual mass", "",
              "| prior | P(finite) | node total min / max | canonical | non-canonical | no variable | sampled-support mass | test codes forbidden |",
              "|---|---|---|---|---|---|---|---|"]
        for p in nm:
            c = R["constrained"][p]
            L.append(f"| {p} | {c['termination']['p_finite']:.6f} | {c['termination']['total_min']:.6f} / "
                     f"{c['termination']['total_max']:.6f} | {_fmt(c['mass'].get('canonical', 0), 3)} | "
                     f"{_fmt(c['mass'].get('noncanonical', 0), 3)} | {_fmt(c['mass'].get('nox', 0), 3)} | "
                     f"{_fmt(c['sampled_support_mass'], 3)} | {c['test_codes_forbidden']} |")
        L.append("")
    with open(md, "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    {"fit": fit, "sample": sample, "canon": canon, "merge": merge, "constrained": constrained, "enum": enum,
     "report": report}[sys.argv[1]](*sys.argv[2:])

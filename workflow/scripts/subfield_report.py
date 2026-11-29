"""Report of the subfield-conditioned prior (hsr.subfield): subfield.md / subfield.json.

    report(design.json.xz, out.md, out.json, cfg_json, run_id, scores_root)

cfg_json is the config section ``subfield`` plus ``variants`` and ``refs``
(committed reference reports: blend.json for LOSO, holdout.json, the paper-1
temporal.json) used by the Checks table.
"""
import json
import lzma
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from hsr import blend  # noqa: E402
from hsr import subfield as sf  # noqa: E402

VARIANTS = ("pooled", "cond", "cond_wf", "sub_only", "wrong", "wrong_rechosen")
VNAME = {"pooled": "unconditioned P_pooled", "cond": "conditioned, shared w", "cond_wf": "conditioned, per-subfield w_f",
         "sub_only": "subfield only (w = 1)", "wrong": "wrong subfield (shared w)",
         "wrong_rechosen": "wrong subfield (w re-chosen)"}


def _load(path):
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "rt") as fh:
        return json.load(fh)


class Scores:
    def __init__(self, D, root):
        self.root = root
        self.cache = {}
        self.missing = set()

    def get(self, fid, prior):
        """{support index: log P} of one fit and prior, or None if missing."""
        k = (fid, prior)
        if k not in self.cache:
            p = sf.score_path(fid, prior, self.root)
            if not os.path.exists(p):
                self.missing.add(p)
                self.cache[k] = None
            else:
                z = np.load(p)
                self.cache[k] = (dict(zip(z["idx"].tolist(), z["logp"].tolist())), json.loads(str(z["diag"])))
        return self.cache[k]

    def arr(self, fid, prior, pairs):
        g = self.get(fid, prior)
        if g is None:
            return None
        m = g[0]
        return np.array([m.get(k, np.nan) for k in pairs], float)


def _groups(D, cfg, S, byid, prior, tid, weighting, rep, split_by_source=True, only=None):
    """Groups (hsr.subfield.Group) of one test: one per test source, or None if a score file is missing."""
    T = D["tests"][tid]
    pool = sf.fit_id("pool", tid, weighting, rep)
    lp = S.arr(pool, prior, T["pairs"])
    if lp is None:
        return None
    subs = {}
    for f in D["subfields"]:
        fid = sf.resolve(byid, sf.fit_id(f"sub-{f}", tid, weighting, rep))
        if fid is None:
            subs[f] = None
            continue
        a = S.arr(fid, prior, T["pairs"])
        if a is None:
            return None
        subs[f] = a
    src = np.array(T["sources"], object)
    names = list(dict.fromkeys(T["sources"])) if split_by_source else ["all"]
    out = []
    for n in names:
        m = (src == n) if split_by_source else np.ones(len(src), bool)
        if only is not None and n not in only:
            continue
        out.append(sf.Group(n, [l for l, k in zip(T["labels"], m) if k], np.asarray(T["seen"])[m], lp[m],
                            {f: (None if v is None else v[m]) for f, v in subs.items()}))
    return out


def analyse(D, cfg, S, byid, prior, weighting, rep, grid):
    """Every test of one (prior, training weighting, replicate)."""
    R = cfg["replicates"][rep]
    subf = D["subfields"]
    res = {}
    if "loso" not in R["tests"]:
        return None
    G = []
    for s in D["sources"]:
        g = _groups(D, cfg, S, byid, prior, f"loso-{s}", weighting, rep)
        if g is None:
            return None
        G += g
    sel = sf.Selector(G, subf, grid, int(cfg["min_sources"]))
    w_all = sel.select()
    rows, nested = {}, {}
    for g in G:
        ws = sel.select(exclude=g.name)
        nested[g.name] = {"w": ws["w"], "w_f": ws["w_f_used"], "w_wrong": ws["w_wrong"]}
        rows[g.name] = sf.group_metrics(g, subf, ws)
    insample = {g.name: sf.group_metrics(g, subf, w_all) for g in G}
    jk = [nested[n]["w"] for n in nested]
    res["loso"] = {"weights": w_all, "nested_weights": nested, "jackknife_w": [min(jk), max(jk)],
                   "rows": rows, "summary": sf.summarise(rows), "insample_summary": sf.summarise(insample),
                   "curve": {"grid": [float(x) for x in grid[::20]],
                             "objective": [float(x) for x in sel.shared_curve()[::20]]}}
    # hold-out and temporal: weights chosen on all 12 LOSO sources
    for kind in ("holdout", "temporal"):
        if kind not in R["tests"]:
            continue
        tid = "holdout" if kind == "holdout" else f"temporal{cfg['temporal_cutoff']}"
        gs = _groups(D, cfg, S, byid, prior, tid, weighting, rep)
        if gs is None:
            continue
        rows = {g.name: sf.group_metrics(g, subf, w_all) for g in gs}
        res[kind] = {"rows": rows, "summary": sf.summarise(rows)}
        # per subfield of the test pairs
        bysub = {}
        allg = _groups(D, cfg, S, byid, prior, tid, weighting, rep, split_by_source=False)[0]
        for f in subf:
            m = allg.lab == f
            if not m.any():
                continue
            sub = sf.Group(f, list(allg.lab[m]), allg.seen[m], allg.l_pool[m], {h: v[m] for h, v in allg.l_sub.items()})
            bysub[f] = sf.group_metrics(sub, subf, w_all)
        res[kind]["by_subfield"] = bysub
    return res


def _f(x, d=2):
    return "" if x is None else f"{x:.{d}f}"


def _gain(s, v, key):
    a, b = s[v][key], s["pooled"][key]
    return None if a is None or b is None else a - b


def checks(D, cfg, S, byid):
    """P_pooled refit (r0) against the committed scores; properness of every fit."""
    refs = cfg.get("refs") or {}
    out = {"reproduce": [], "properness": {}}
    bl = _load(refs["blend"]) if refs.get("blend") and os.path.exists(refs["blend"]) else None
    ho = _load(refs["holdout"]) if refs.get("holdout") and os.path.exists(refs["holdout"]) else None
    tp = _load(refs["temporal"]) if refs.get("temporal") and os.path.exists(refs["temporal"]) else None
    cut = cfg["temporal_cutoff"]
    for prior in cfg["priors"]:
        for w in cfg["replicates"]["r0"]["weightings"]:
            diffs = {"loso": [], "holdout": [], "temporal": []}
            for s in D["sources"]:
                T = D["tests"][f"loso-{s}"]
                a = S.arr(sf.fit_id("pool", f"loso-{s}", w, "r0"), prior, T["pairs"])
                if a is None or bl is None:
                    continue
                ref = bl["components"].get(prior, {}).get(w, {}).get("loso_by_source", {}).get(s)
                if ref is not None:
                    diffs["loso"].append(abs(float(np.nanmean(a)) - ref))
            T = D["tests"]["holdout"]
            a = S.arr(sf.fit_id("pool", "holdout", w, "r0"), prior, T["pairs"])
            if a is not None and ho is not None:
                src = np.array(T["sources"], object)
                for n in dict.fromkeys(T["sources"]):
                    ref = ho[w]["stats"].get(prior, {}).get(n, {}).get("raw")
                    if ref is not None:
                        diffs["holdout"].append(abs(float(np.nanmean(a[src == n])) - ref))
            T = D["tests"][f"temporal{cut}"]
            a = S.arr(sf.fit_id("pool", f"temporal{cut}", w, "r0"), prior, T["pairs"])
            if a is not None and tp is not None:
                ref = tp.get(f"{cut}_{w}", {}).get("priors", {}).get(prior, {}).get("raw")
                if ref is not None:
                    diffs["temporal"].append(abs(float(np.nanmean(a)) - ref))
            out["reproduce"].append({"prior": prior, "weighting": w,
                                     **{k: {"n": len(v), "max_abs": (max(v) if v else None)} for k, v in diffs.items()}})
    fits = sf.real_fits(D, cfg)
    for prior in cfg["priors"]:
        for kind in ("pool", "sub"):
            vals = []
            for fit in fits:
                if fit["kind"] != kind:
                    continue
                g = S.get(fit["id"], prior)
                if g is None:
                    continue
                for t in g[1].get("termination") or []:
                    vals.append((t["p_finite"], max(abs(t["total_min"] - 1), abs(t["total_max"] - 1))))
            out["properness"].setdefault(prior, {})[kind] = {
                "n": len(vals), "p_finite_min": min((v[0] for v in vals), default=None),
                "max_sum_dev": max((v[1] for v in vals), default=None)}
    return out


def sizes(D, cfg):
    """Training models and pairs of every subfield fit (r0, equal) and the labelled pairs per source."""
    out = {}
    for fit in sf.enumerate_fits(D, cfg):
        if fit["kind"] != "sub" or fit["rep"] != "r0":
            continue
        parts = sf.sub_parts(D, fit["subfield"], fit["test"], cfg)
        out[fit["id"]] = {"sources": {n: len(v) for n, v in parts.items()}, "pairs": sum(len(v) for v in parts.values()),
                          "weighted": sf.train_length(D, fit, cfg), "alias": fit.get("alias")}
    return out


# ------------------------------------------------------------------ markdown
def _summary_table(lines, res, priors, kind, mask_keys=("all", "seen", "novel"), avg="equal"):
    lines.append("| prior | variant | " + " | ".join(f"{m}" for m in mask_keys) + " | "
                 + " | ".join(f"gain {m}" for m in mask_keys) + " |")
    lines.append("|---|---|" + "---|" * (2 * len(mask_keys)))
    for p in priors:
        if res.get(p) is None or kind not in res[p]:
            continue
        s = res[p][kind]["summary"]
        for v in VARIANTS:
            vals = [s[v][f"{m}_{avg}"] for m in mask_keys]
            gains = [_gain(s, v, f"{m}_{avg}") for m in mask_keys]
            lines.append(f"| {p} | {VNAME[v]} | " + " | ".join(_f(x) for x in vals) + " | "
                         + " | ".join("" if v == "pooled" else _f(x) for x in gains) + " |")


def _rows_table(lines, rows, labels_note=True):
    lines.append("| source | pairs | labels | novel | P_pooled | cond (shared w) | gain | cond (w_f) | gain | w = 1 | "
                 "wrong (shared w) | gain | gain novel (shared w) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in rows.items():
        lab = ", ".join(f"{k} {v}" for k, v in r["labels"].items())
        g = lambda v, m="all": (None if r[v][m] is None or r["pooled"][m] is None else r[v][m] - r["pooled"][m])  # noqa: E731
        lines.append(f"| {n} | {r['n']} | {lab} | {r['n_novel']} | {_f(r['pooled']['all'])} | {_f(r['cond']['all'])} | "
                     f"{_f(g('cond'))} | {_f(r['cond_wf']['all'])} | {_f(g('cond_wf'))} | {_f(r['sub_only']['all'])} | "
                     f"{_f(r['wrong']['all'])} | {_f(g('wrong'))} | {_f(g('cond', 'novel'))} |")


def verdict(R, priors, cfg):
    """Short verdict from the key numbers (r0, equal training weighting)."""
    out = []
    gl, gh, gt, gw, ws = [], [], [], [], []
    for p in priors:
        r = R.get(("r0", "equal", p))
        if not r:
            continue
        gl.append(_gain(r["loso"]["summary"], "cond", "all_equal"))
        gw.append(_gain(r["loso"]["summary"], "wrong", "all_equal"))
        ws.append(r["loso"]["weights"]["w"])
        if "holdout" in r:
            gh.append(_gain(r["holdout"]["summary"], "cond", "all_pooled"))
        if "temporal" in r:
            gt.append(_gain(r["temporal"]["summary"], "cond", "all_pooled"))
    if not gl:
        return ["No results yet."]
    rng = lambda xs: f"{min(xs):+.2f} to {max(xs):+.2f}" if xs else "n/a"   # noqa: E731
    wr = f"{min(ws):.2f} to {max(ws):.2f}"
    helps = min(gl) > 0.25 and (not gh or min(gh) > 0)
    out.append(("**Verdict: conditioning on the subfield helps.** " if helps else
                "**Verdict: conditioning on the subfield does not help enough to matter.** ")
               + f"Across {', '.join(priors)} (equal training weighting), the conditioned prior "
               f"w P_f + (1 - w) P_pooled with w chosen by LOSO (w = {wr}) changes log P per pair by "
               f"{rng(gl)} nats on honest LOSO (mean over sources), {rng(gh)} on the hold-out sources and "
               f"{rng(gt)} on the {cfg['temporal_cutoff']} temporal split (pairs pooled). "
               f"Conditioning on a wrong subfield at the same w changes it by {rng(gw)} on LOSO.")
    return out


def report(design_path, out_md, out_json, cfg_json, run_id_path, scores_root):
    cfg = json.loads(cfg_json)
    D = _load(design_path)
    S = Scores(D, scores_root)
    fits = sf.enumerate_fits(D, cfg)
    byid = {f["id"]: f for f in fits}
    grid = blend.w_grid()
    priors = list(cfg["priors"])
    R = {}
    for rep, RR in cfg["replicates"].items():
        for w in RR["weightings"]:
            for p in priors:
                R[(rep, w, p)] = analyse(D, cfg, S, byid, p, w, rep, grid)
    C = checks(D, cfg, S, byid)
    Z = sizes(D, cfg)
    run_id = open(run_id_path).read().strip() if os.path.exists(run_id_path) else "n/a"
    L = ["# Subfield-conditioned prior", ""]
    L += verdict(R, priors, cfg) + [""]
    L += [f"Generated by `snakemake --cores 1 subfield` (workflow/rules/subfield.smk; hsr/subfield.py; config `subfield`). "
          f"Fits: GitHub Actions run {run_id} (.github/workflows/subfield.yml). Scores are raw log P per model-form pair "
          "in nats (not renormalised); gains are against the unconditioned prior P_pooled.", ""]
    L += ["## Model", "",
          "P_cond(T | f) = w_f P_f(T) + (1 - w_f) P_pooled(T). P_pooled is the existing prior trained on every training "
          "source (retrained here on the committed training list of each run, which reproduces the committed scores; see "
          "Checks). P_f is the same prior class trained only on the models labelled f (same source order, model order "
          "and source weighting as the committed runs). Both are proper over the one space of coded trees, so P_cond is "
          "proper for every w in [0, 1]; P(finite tree) of every fit is in Checks.", "",
          "w is chosen on leave one source out (LOSO): when source s is left out, P_f and P_pooled are both trained "
          "without s; the objective is the mean over left-out sources of the mean log P_cond per pair (each source counts "
          "equally; hsr.blend.w_grid). **Nested** (honest) LOSO scores source s at the w chosen on the other 11 sources. "
          "The hold-out and temporal tests use the w chosen on all 12. Variants:", "",
          "- conditioned, shared w: one w for every subfield;",
          f"- conditioned, per-subfield w_f: w_f chosen on the LOSO sources with pairs of f (at least "
          f"{cfg['min_sources']} after leaving one out; otherwise the shared w);",
          "- subfield only (w = 1): P_f alone (diagnostic);",
          "- wrong subfield (shared w): every labelled pair conditioned on each subfield other than its own in turn "
          "(mean of log P over the wrong subfields), at the w chosen with the true labels;",
          "- wrong subfield (w re-chosen): the same, with w re-chosen by (nested) LOSO under wrong labels. Any gain left "
          "here is a generic ensemble effect of mixing two differently trained priors, not information in the label.", "",
          "Pairs labelled `mixed` (no subfield) are scored under P_pooled in every variant. Seen / novel: whether the "
          "pair's form is in P_pooled's training set.", ""]
    L += ["## Subfield labels", "", "| source | role | rule | pairs by subfield | justification |", "|---|---|---|---|---|"]
    for grp, role in (("sources", "training"), ("holdouts", "hold-out")):
        for n, Sx in D[grp].items():
            rule = cfg["labels"][n]
            from collections import Counter
            c = Counter(lab for lab, ks in zip(Sx["labels"], Sx["forms"]) for _ in ks)
            how = rule.get("label") if "by" not in rule else f"per model ({rule['by']})"
            why = " ".join(str(rule.get("why", "")).split())
            L.append(f"| {n} | {role} | {how} | " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + f" | {why} |")
    L += ["", "Subfields: " + "; ".join(f"`{k}` {v}" for k, v in cfg["names"].items()) + ".", ""]
    L += ["Size of P_f's training set (model-form pairs before source weighting; equal weighting):", "",
          "| subfield | all training sources | smallest LOSO fit (left-out source: pairs) |", "|---|---|---|"]
    for f in D["subfields"]:
        full = Z.get(sf.fit_id(f"sub-{f}", "holdout", "equal", "r0"))
        lo = [(k, v) for k, v in Z.items() if k.startswith(f"sub-{f}_loso-") and k.endswith("_equal_r0") and not v["alias"]]
        lo = min(lo, key=lambda kv: kv[1]["pairs"]) if lo else None
        L.append(f"| {f} | {full['pairs'] if full else ''} ({', '.join(f'{n} {k}' for n, k in full['sources'].items()) if full else ''}) | "
                 + (f"{lo[0].split('_')[1][5:]}: {lo[1]['pairs']}" if lo else "") + " |")
    L.append("")
    for rep, RR in cfg["replicates"].items():
        for w in RR["weightings"]:
            tag = f"{w} training weighting, replicate {rep}"
            if not any(R.get((rep, w, p)) for p in priors):
                L += [f"## {tag}", "", "(score files missing)", ""]
                continue
            L += [f"## {tag}", ""]
            L += ["### Weights chosen on LOSO", "",
                  "| prior | shared w | nested w range | " + " | ".join(f"w_{f}" for f in D["subfields"])
                  + " | wrong-label w |", "|---|---|---|" + "---|" * len(D["subfields"]) + "---|"]
            for p in priors:
                r = R.get((rep, w, p))
                if not r:
                    continue
                W = r["loso"]["weights"]
                L.append(f"| {p} | {_f(W['w'], 3)} | {_f(r['loso']['jackknife_w'][0], 3)} - {_f(r['loso']['jackknife_w'][1], 3)} | "
                         + " | ".join(_f(W["w_f"][f], 3) if W["w_f"][f] is not None else "(shared)" for f in D["subfields"])
                         + f" | {_f(W['w_wrong'], 3)} |")
            L.append("")
            for kind, title in (("loso", "LOSO, nested (honest)"), ("holdout", "Hold-out sources"),
                                ("temporal", f"Temporal split ({cfg['temporal_cutoff']})")):
                if not any(R.get((rep, w, p)) and kind in R[(rep, w, p)] for p in priors):
                    continue
                for avg, an in (("equal", "mean over test sources (each counts equally)"),
                                ("pooled", "mean over all test pairs")):
                    L += [f"### {title}: {an}", ""]
                    _summary_table(L, {p: R.get((rep, w, p)) for p in priors}, priors, kind, avg=avg)
                    L.append("")
                if rep == "r0":
                    for p in priors:
                        r = R.get((rep, w, p))
                        if not r or kind not in r:
                            continue
                        L += [f"#### {title}, {p}: per source", ""]
                        _rows_table(L, r[kind]["rows"])
                        L.append("")
                        if r[kind].get("by_subfield"):
                            L += [f"#### {title}, {p}: per subfield of the test pairs", ""]
                            _rows_table(L, r[kind]["by_subfield"])
                            L.append("")
    # replicate comparison
    L += ["## Order and seed check", "",
          "The HPY Gibbs samplers depend on the order of the training list by about 1 nat per pair at 20 sweeps "
          "(workflow/notes/mechprior.md). Replicate r1 refits every P_pooled and P_f with the training list shuffled and "
          "sampler seed 1 (equal weighting). Gain = conditioned (shared w) minus unconditioned, both within the replicate.", "",
          "| prior | test | r0 w | r1 w | r0 gain all | r1 gain all | r0 gain novel | r1 gain novel | r0 P_pooled | r1 P_pooled |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in priors:
        a, b = R.get(("r0", "equal", p)), R.get(("r1", "equal", p))
        if not a or not b:
            continue
        for kind, key in (("loso", "equal"), ("holdout", "pooled")):
            if kind not in a or kind not in b:
                continue
            sa, sb = a[kind]["summary"], b[kind]["summary"]
            L.append(f"| {p} | {kind} ({'mean over sources' if key == 'equal' else 'all pairs'}) | "
                     f"{_f(a['loso']['weights']['w'], 3)} | {_f(b['loso']['weights']['w'], 3)} | "
                     f"{_f(_gain(sa, 'cond', f'all_{key}'))} | {_f(_gain(sb, 'cond', f'all_{key}'))} | "
                     f"{_f(_gain(sa, 'cond', f'novel_{key}'))} | {_f(_gain(sb, 'cond', f'novel_{key}'))} | "
                     f"{_f(sa['pooled'][f'all_{key}'])} | {_f(sb['pooled'][f'all_{key}'])} |")
    L += ["", "## Checks", "",
          "P_pooled (replicate r0) against the committed scores: mean raw log P per pair of each LOSO source "
          "(blend.json), each hold-out source (holdout.json) and the temporal test (paper-1 temporal.json).", "",
          "| prior | weighting | LOSO sources | max abs diff | hold-out sources | max abs diff | temporal | max abs diff |",
          "|---|---|---|---|---|---|---|---|"]
    for c in C["reproduce"]:
        L.append(f"| {c['prior']} | {c['weighting']} | {c['loso']['n']} | {_f(c['loso']['max_abs'], 6)} | "
                 f"{c['holdout']['n']} | {_f(c['holdout']['max_abs'], 6)} | {c['temporal']['n']} | "
                 f"{_f(c['temporal']['max_abs'], 6)} |")
    L += ["", "Properness of every fit (hsr.treecheck.termination at the first and last retained sample; fnprior: its "
          "own conditionals): minimum P(finite tree) and the largest deviation from one of a position's total "
          "next-node probability.", "",
          "| prior | P_pooled fits | min P(finite) | max sum dev | P_f fits | min P(finite) | max sum dev |",
          "|---|---|---|---|---|---|---|"]
    def _e(x):
        return "" if x is None else f"{x:.1e}"
    for p, d in C["properness"].items():
        a, b = d.get("pool", {}), d.get("sub", {})
        L.append(f"| {p} | {a.get('n')} | {_f(a.get('p_finite_min'), 6)} | {_e(a.get('max_sum_dev'))} | "
                 f"{b.get('n')} | {_f(b.get('p_finite_min'), 6)} | {_e(b.get('max_sum_dev'))} |")
    if S.missing:
        L += ["", f"Missing score files: {len(S.missing)} (e.g. {sorted(S.missing)[0]})."]
    L.append("")
    with open(out_md, "w") as fh:
        fh.write("\n".join(L))
    J = {"run_id": run_id, "labels": {n: cfg["labels"][n] for n in cfg["labels"]},
         "results": {f"{rep}/{w}/{p}": v for (rep, w, p), v in R.items()}, "checks": C, "sizes": Z,
         "missing": sorted(S.missing)}
    with open(out_json, "w") as fh:
        json.dump(J, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"wrote {out_md}; missing score files: {len(S.missing)}")

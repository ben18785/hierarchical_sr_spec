"""Report of the mechanism-derived prior component (rule mechprior_report;
hsr.mechprior): P_lambda = (1 - lambda) P_lit + lambda P_mech on the LOSO
runs, the hold-out sources, the temporal splits and the mechanism-class
tests, lambda chosen by LOSO, variant B against its reference refit, the
mechanism corpora (including the foraging class) and the sensitivity of
P_mech to the generator settings.

    python mechprior_report.py out.md out.json cfg.json lit.json.gz trees_mech.json notes.md RUN_ID fits_dir \\
        corpus.json ...
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hsr import mechprior as mp  # noqa: E402
from hsr.gap_diagnostics import fmt as _f  # noqa: E402

LOSO_SOURCES = ["biomodels", "sabiork", "cellml", "curvelib", "biocat", "biomodels_nc", "thermal", "ecocurves",
                "modeldb", "nlmixr2lib", "allodb", "jws"]
HOLDOUT_SOURCES = ["rnls", "ratelaws", "ecocat2"]
MAX_FORMS = 30


def _d(x, ref):
    return "" if x is None or ref is None else f"{x - ref:+.2f}"


class Fits:
    """Scores of every fit: {fit: {prior: {key: log P}}} and properness diagnostics."""

    def __init__(self, d):
        self.dir = d
        self.cache, self.diag = {}, {}

    def get(self, fit, fname):
        k = (fit, fname)
        if k not in self.cache:
            with open(os.path.join(self.dir, fit, "support.json")) as fh:
                sup = json.load(fh)["support"]
            with open(os.path.join(self.dir, fit, fname)) as fh:
                d = json.load(fh)
            self.cache[k] = {p: dict(zip(sup, v[0])) for p, v in d["logprior"].items()}
            self.diag[k] = d.get("diag")
        return self.cache[k]

    def scores(self, fit, prior):
        fname = "fnprior.json" if prior.startswith("fnprior") else f"hpyv_{prior}.json"
        return self.get(fit, fname)[prior]


def _arr(keys, table):
    return np.array([-np.inf if table.get(k) is None else table[k] for k in keys], float)


def build_sets(cfg, B, fits, corpora):
    """Evaluation sets: {weighting: {set name: {subset: entry}}}; an entry has
    keys, pairs (weights), seen mask and the literature priors' log P."""
    lit = cfg["lit_priors"]
    out = {}
    for w in ("equal", "pooled"):
        S = {}

        def from_run(run):
            r = B["runs"][run]
            pos = {k: i for i, k in enumerate(r["keys"])}
            keys = [B["keys"][k] for k, *_ in r["test"]]
            lab = [x[1] for x in r["test"]]
            seen = np.array([not x[2] for x in r["test"]], bool)
            pairs = np.array([x[3] for x in r["test"]], float)
            l = {p: np.array([-np.inf if r["lit"][p][pos[k]] is None else r["lit"][p][pos[k]]
                              for k, *_ in r["test"]], float) for p in B["priors"]}
            return {"run": run, "keys": keys, "labels": np.array(lab), "seen": seen, "pairs": pairs, "lit": l}

        S["loso"] = {s: from_run(f"loso_{s}_{w}") for s in LOSO_SOURCES}
        h = from_run(f"holdout_{w}")
        S["holdout"] = {"all": h}
        for s in HOLDOUT_SOURCES:
            S["holdout"][s] = _sub(h, h["labels"] == s)
        S["temporal"] = {str(y): from_run(f"temporal_{y}_{w}") for y in (2010, 2015, 2020)}
        # mechanism-class tests: the corpora of the test settings, the literature priors refit (lit_mechtest_<w>)
        train = {B["keys"][i] for v in B["runs"][f"holdout_{w}"]["train"].values() for i, _ in v}
        S["mechtest"] = {}
        for d in corpora:
            if d["setting"] not in cfg["test"]:
                continue
            keys = list(d["freq"])
            e = {"run": f"mechtest_{w}", "keys": keys, "labels": np.array([d["class"]] * len(keys)),
                 "seen": np.array([k in train for k in keys], bool),
                 "pairs": np.array([d["freq"][k] for k in keys], float),
                 "lit": {p: _arr(keys, fits.scores(f"lit_mechtest_{w}", p)) for p in lit}}
            S["mechtest"][f"{d['setting']}:{d['class']}"] = e
        out[w] = S
    return out


def _sub(e, m):
    return {"run": e["run"], "keys": [k for k, x in zip(e["keys"], m) if x], "labels": e["labels"][m],
            "seen": e["seen"][m], "pairs": e["pairs"][m], "lit": {p: v[m] for p, v in e["lit"].items()}}


def mech_scores(e, pm, fits, cfg):
    """log P_mech of an entry's keys. pm: "A:<v>@<setting>" or "B" / "Bref"."""
    if pm in ("B", "Bref"):
        return _arr(e["keys"], fits.scores(f"{pm}_{e['run']}", cfg["src_variant"]))
    v, setting = pm[2:].split("@")
    return _arr(e["keys"], fits.scores(f"A_{setting}", v))


def wmean(x, w, m=None):
    if m is not None:
        x, w = x[m], w[m]
    ok = np.isfinite(x)
    if not ok.any():
        return None
    return float(np.average(x[ok], weights=w[ok]))


def metrics(y, e):
    return {"all": wmean(y, e["pairs"]), "seen": wmean(y, e["pairs"], e["seen"]),
            "novel": wmean(y, e["pairs"], ~e["seen"]), "pairs": int(e["pairs"].sum()),
            "novel_pairs": int(e["pairs"][~e["seen"]].sum())}


def evaluate(S, lit, pm, fits, cfg, lambdas, jackknife=True):
    """lambda curves of one (P_lit, P_mech) on every set of one weighting."""
    res = {"lambdas": list(lambdas)}
    lm = {}
    for name in ("holdout", "temporal", "mechtest", "loso"):
        for sub, e in S[name].items():
            lm[(name, sub)] = mech_scores(e, pm, fits, cfg)
    # LOSO selection on hsr.blend.w_grid, and the reported grid
    groups = {s: (e["lit"][lit], lm[("loso", s)], e["pairs"]) for s, e in S["loso"].items()}
    lam, obj, f = mp.select_lambda(groups)
    res["loso_lambda"] = lam
    res["loso_at_lambda"] = obj
    res["loso_curve"] = [f(x) for x in lambdas]
    if jackknife:
        jack = [mp.select_lambda({s: v for s, v in groups.items() if s != drop})[0] for drop in groups]
        res["loso_jackknife_lambda"] = [min(jack), max(jack)]
    nov = {s: (e["lit"][lit][~e["seen"]], lm[("loso", s)][~e["seen"]], e["pairs"][~e["seen"]])
           for s, e in S["loso"].items() if (~e["seen"]).any()}
    res["loso_novel_curve"] = [float(np.mean([np.average(mp.mix(a, b, x), weights=w) for a, b, w in nov.values()]))
                               for x in lambdas]
    res["loso_seen_curve"] = [float(np.mean([np.average(mp.mix(e["lit"][lit][e["seen"]], lm[("loso", s)][e["seen"]],
                                                                x), weights=e["pairs"][e["seen"]])
                                             for s, e in S["loso"].items()])) for x in lambdas]
    res["loso_by_source"] = {s: [wmean(mp.mix(e["lit"][lit], lm[("loso", s)], x), e["pairs"]) for x in lambdas]
                             for s, e in S["loso"].items()}
    for name in ("holdout", "temporal", "mechtest"):
        res[name] = {}
        for sub, e in S[name].items():
            l_mech = lm[(name, sub)]
            res[name][sub] = {"curve": [metrics(mp.mix(e["lit"][lit], l_mech, x), e) for x in lambdas],
                              "at_loso_lambda": metrics(mp.mix(e["lit"][lit], l_mech, lam), e),
                              "p_mech_alone": metrics(l_mech, e)}
    return res


def corpus_rows(corpora, train_keys, base_keys):
    rows = []
    for d in corpora:
        freq = d["freq"]
        kept = sum(freq.values())
        rows.append({"setting": d["setting"], "class": d["class"], "x1": d.get("x1"), "n": d["n_mechanisms"],
                     "kept": kept, "dropped": d["dropped"], "distinct": len(freq),
                     "seen_distinct": sum(k in train_keys for k in freq),
                     "seen_mechanisms": sum(v for k, v in freq.items() if k in train_keys),
                     "in_base_distinct": sum(k in base_keys for k in freq),
                     "in_base_mechanisms": sum(v for k, v in freq.items() if k in base_keys),
                     "generator": d["generator"], "seeds": [min(d["seeds"]), max(d["seeds"])]})
    return rows


def main(out_md, out_json, cfg_path, bundle_path, trees_mech_path, notes_path, run_id_path, fits_dir, *corpus_paths):
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    B = mp.load_bundle(bundle_path)
    corpora = []
    for p in corpus_paths:
        with open(p) as fh:
            d = json.load(fh)
        d["setting"] = os.path.basename(p)[:-len(f"_{d['class']}.json")]
        corpora.append(d)
    with open(trees_mech_path) as fh:
        tm = json.load(fh)
    trees = dict(zip(B["keys"], B["trees"]))
    trees.update(tm["trees"])
    fits = Fits(fits_dir)
    lambdas = cfg["lambdas"]
    lit_priors = cfg["lit_priors"]
    train_set = cfg["train"]
    a_main = [f"A:{v}@{train_set}" for v in cfg["mech_variants"]]
    a_sens = [f"A:{v}@{s}" for s in cfg["sensitivity"] for v in cfg["mech_variants"]]
    p_mechs = a_main + ["B", "Bref"] + a_sens
    sets = build_sets(cfg, B, fits, corpora)

    res = {"config": cfg, "lambdas": lambdas, "curves": {}, "variant_b": {}, "properness": {}}
    for w, S in sets.items():
        for lit in lit_priors:
            for pm in p_mechs:
                res["curves"][f"{w}|{lit}|{pm}"] = evaluate(S, lit, pm, fits, cfg, lambdas,
                                                            jackknife=pm not in a_sens)
        # variant B on its own against the reference refit and the original hpy2_src scores
        vb = {}
        for name in ("loso", "holdout", "temporal", "mechtest"):
            for sub, e in S[name].items():
                row = {"B": metrics(mech_scores(e, "B", fits, cfg), e),
                       "Bref": metrics(mech_scores(e, "Bref", fits, cfg), e)}
                if cfg["src_variant"] in e["lit"]:
                    row["hpy2_src (original fit)"] = metrics(e["lit"][cfg["src_variant"]], e)
                vb[f"{name}:{sub}"] = row
        res["variant_b"][w] = vb
    for (fit, fname), dg in fits.diag.items():
        if dg:
            res["properness"][f"{fit}/{fname}"] = min(min(t["p_finite"] for t in x["termination"]) for x in dg)

    # corpora
    lit_train = {w: {B["keys"][i] for v in B["runs"][f"holdout_{w}"]["train"].values() for i, _ in v}
                 for w in ("equal", "pooled")}
    base_keys = {k for d in corpora if d["setting"] == train_set for k in d["freq"]}
    res["corpora"] = corpus_rows(corpora, lit_train["equal"], base_keys)
    eco = sets["equal"]["holdout"]["ecocat2"]
    eco_novel = sorted({k for k, s in zip(eco["keys"], eco["seen"]) if not s})
    all_mech = {}
    for d in corpora:
        for k in d["freq"]:
            all_mech.setdefault(k, set()).add(f"{d['setting']}:{d['class']}")
    res["ecocat2_novel"] = {k: sorted(all_mech.get(k, [])) for k in eco_novel}
    res["uncoded_mechanism_keys"] = tm["check"].get("uncoded")
    res["n_mechanism_keys_coded"] = tm["check"].get("n_coded")
    with open(run_id_path) as fh:
        res["actions_run_id"] = fh.read().strip()
    with open(out_json, "w") as fh:
        json.dump(res, fh)
    write_md(out_md, res, cfg, sets, corpora, trees, lit_train, notes_path)


def write_md(out_md, res, cfg, sets, corpora, trees, lit_train, notes_path):
    lam = res["lambdas"]
    lit_priors = cfg["lit_priors"]
    tr = cfg["train"]
    main_pm = f"A:{cfg['mech_variants'][-1]}@{tr}"
    C = res["curves"]
    L = ["# Mechanism-derived prior component", "",
         "P_lambda(f) = (1 - lambda) P_lit(f) + lambda P_mech(f) (hsr.mechprior, hsr.blend). P_lit and P_mech are "
         "proper distributions over the one space of coded trees, so every P_lambda is proper (P(finite tree) of "
         "every P_mech fit below). Scores are raw log P per model-form pair (nats), as in holdout.md, temporal.md "
         "and blend.md; seen / novel: the form occurs / does not occur in the training data of the literature run.",
         "",
         f"* **P_lit**: {', '.join(lit_priors)}, the fits of the existing runs (LOSO, hold-out, temporal; "
         "read from results/mechprior/lit.json.gz) and, for the mechanism-class tests, refits on every training "
         "source (fits lit_mechtest_<weighting>).",
         f"* **P_mech, variant A** (`A:<variant>@<setting>`): {' and '.join(cfg['mech_variants'])} (config hpyv) "
         "trained on the mechanism forms alone, every class with equal weight (each class's mechanisms "
         f"replicated to the size of the largest class). Main setting `{tr}`; `{main_pm}` is the default in the "
         "tables below.",
         f"* **P_mech, variant B** (`B`): {cfg['src_variant']} trained jointly on the run's literature sources and "
         "one more source, the class-pooled mechanism forms of setting "
         f"`{tr}` scaled to the size of the run's largest training source (after weighting). Refit for every "
         f"run, with a reference refit `Bref` ({cfg['src_variant']} without the mechanism source, the same "
         "training list). `Bref` is also mixed with P_lit as a control: a mixture of two literature priors "
         "gains on novel forms by itself (blend.md), so the effect of the mechanism source is B against Bref.",
         "* **Mechanism classes**: enzyme (King-Altman), compartment (linear compartments), temperature "
         "(Arrhenius/Eyring) and foraging (functional responses from a forager's time budget; new here). "
         "See hsr/mechanisms.py for the generators and config mechprior.settings for every setting.",
         f"* **lambda by LOSO**: maximises the mean over the 12 left-out sources of the mean log P_lambda per pair "
         "(hsr.blend.w_grid; jackknife over sources in brackets). Every other number is at a fixed lambda "
         "of the grid or at the LOSO lambda, never tuned on the test set.",
         f"* **Mechanism-class tests are circular**: P_mech is trained on mechanisms. `heldout` uses generator "
         "settings that no training setting uses (larger mechanisms, other probabilities); `base0` is the "
         f"training generator itself (setting `{tr}` with other seeds; the committed corpora hsr/data/"
         "corpus_mech_<class>.json for the three old classes) and is fully circular. Neither is evidence of "
         "generalisation to the literature.",
         f"* GitHub Actions run {res['actions_run_id']} (.github/workflows/mechprior.yml). "
         "Built by `snakemake --cores 1 mechprior` (rules in workflow/rules/mechprior.smk).", ""]

    # ---- headline: lambda by LOSO
    L += ["## Lambda chosen by LOSO", "",
          "LOSO objective at lambda = 0 (P_lit alone) and at the chosen lambda; the gain is what the selection "
          "objective itself gains.", "",
          "| weighting | P_lit | P_mech | LOSO lambda (jackknife) | LOSO at 0 | LOSO at lambda | gain | best on grid |",
          "|---|---|---|---|---|---|---|---|"]
    for w in ("equal", "pooled"):
        for lit in lit_priors:
            for pm in [f"A:{v}@{tr}" for v in cfg["mech_variants"]] + ["B", "Bref"]:
                r = C[f"{w}|{lit}|{pm}"]
                g = int(np.argmax(r["loso_curve"]))
                L.append(f"| {w} | {lit} | {pm} | {r['loso_lambda']:.4f} ({r['loso_jackknife_lambda'][0]:.4f} - "
                         f"{r['loso_jackknife_lambda'][1]:.4f}) | {_f(r['loso_curve'][0])} | {_f(r['loso_at_lambda'])} "
                         f"| {r['loso_at_lambda'] - r['loso_curve'][0]:+.3f} | {lam[g]} |")
    L.append("")

    # ---- lambda curves (equal weighting, main P_mech)
    def curve_rows(r):
        rows = [("LOSO objective (all pairs)", r["loso_curve"]), ("LOSO seen pairs", r["loso_seen_curve"]),
                ("LOSO novel pairs", r["loso_novel_curve"])]
        for sub in ["all"] + HOLDOUT_SOURCES:
            for part in ("all", "seen", "novel"):
                rows.append((f"hold-out {sub} {part}", [c[part] for c in r["holdout"][sub]["curve"]]))
        for y in ("2010", "2015", "2020"):
            for part in ("all", "seen", "novel"):
                rows.append((f"temporal {y} {part}", [c[part] for c in r["temporal"][y]["curve"]]))
        for sub in r["mechtest"]:
            rows.append((f"mechanisms {sub} all (circular)", [c["all"] for c in r["mechtest"][sub]["curve"]]))
            rows.append((f"mechanisms {sub} novel (circular)", [c["novel"] for c in r["mechtest"][sub]["curve"]]))
        return rows

    for w in ("equal", "pooled"):
        L += [f"## Lambda curves, {w} weighting, P_mech = {main_pm}", "",
              "Mean log P_lambda per pair: the lambda = 0 column is P_lit alone; the others are differences from "
              "it (positive: the mechanism component helps). Mechanism-class rows are circular (see above).", ""]
        for lit in lit_priors:
            r = C[f"{w}|{lit}|{main_pm}"]
            L += [f"### P_lit = {lit} (LOSO lambda {r['loso_lambda']:.4f})", "",
                  "| set | " + " | ".join(f"lambda {x}" for x in lam) + " | at LOSO lambda |",
                  "|---|" + "---|" * (len(lam) + 1)]
            for name, v in curve_rows(r):
                at = ""
                if name.startswith("hold-out") or name.startswith("temporal") or name.startswith("mechanisms"):
                    parts = name.split(" ")
                    key = parts[1]
                    part = parts[2]
                    grp = {"hold-out": "holdout", "temporal": "temporal", "mechanisms": "mechtest"}[parts[0]]
                    at = _d(r[grp][key]["at_loso_lambda"][part], v[0])
                elif name.startswith("LOSO objective"):
                    at = _d(r["loso_at_lambda"], v[0])
                L.append(f"| {name} | {_f(v[0])} | " + " | ".join(_d(x, v[0]) for x in v[1:]) + f" | {at} |")
            L.append("")

    # ---- P_mech variants side by side
    i01 = lam.index(0.1) if 0.1 in lam else len(lam) // 2
    L += [f"## P_mech variants at lambda = {lam[i01]} (equal weighting)", "",
          "Change in mean log P per pair from P_lit alone. LOSO: the objective; hold-out: all hold-outs pooled; "
          "temporal: 2015; mechanisms: the held-out generator setting, all classes pooled over pairs (circular).",
          "", "| P_lit | P_mech | LOSO | LOSO novel | hold-out seen | hold-out novel | ecocat2 novel | temporal 2015 "
          "seen | temporal 2015 novel | mechanisms heldout |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lit in lit_priors:
        for pm in [f"A:{v}@{tr}" for v in cfg["mech_variants"]] + ["B", "Bref"] + \
                  [f"A:{v}@{s}" for s in cfg["sensitivity"] for v in cfg["mech_variants"]]:
            r = C[f"equal|{lit}|{pm}"]
            mt = _mech_pool(r, "heldout", i01)
            L.append(f"| {lit} | {pm} | {_d(r['loso_curve'][i01], r['loso_curve'][0])} | "
                     f"{_d(r['loso_novel_curve'][i01], r['loso_novel_curve'][0])} | "
                     f"{_dc(r['holdout']['all'], 'seen', i01)} | {_dc(r['holdout']['all'], 'novel', i01)} | "
                     f"{_dc(r['holdout']['ecocat2'], 'novel', i01)} | {_dc(r['temporal']['2015'], 'seen', i01)} | "
                     f"{_dc(r['temporal']['2015'], 'novel', i01)} | {mt} |")
    L.append("")

    # ---- variant B alone
    L += ["## Variant B alone: hpy2_src with and without the mechanism source", "",
          "Mean log P per pair, all / seen / novel. Bref is the reference refit on the same literature training "
          "list (the difference B - Bref is the effect of the mechanism source); the original hpy2_src fit of each "
          "run is shown for the Monte Carlo spread between refits.", ""]
    for w in ("equal", "pooled"):
        L += [f"### {w} weighting", "", "| set | B | Bref | B - Bref (all / seen / novel) | original fit |",
              "|---|---|---|---|---|"]
        vb = res["variant_b"][w]
        rows = [k for k in vb if not k.startswith("loso:")]
        lo = {p: np.mean([vb[f"loso:{s}"][p]["all"] for s in LOSO_SOURCES]) for p in ("B", "Bref")}
        L.append(f"| LOSO objective | {_f(lo['B'])} | {_f(lo['Bref'])} | {lo['B'] - lo['Bref']:+.2f} | |")
        for k in rows:
            b, br = vb[k]["B"], vb[k]["Bref"]
            o = vb[k].get("hpy2_src (original fit)")
            L.append(f"| {k} | {_f(b['all'])} / {_f(b['seen'])} / {_f(b['novel'])} | {_f(br['all'])} / "
                     f"{_f(br['seen'])} / {_f(br['novel'])} | {_d(b['all'], br['all'])} / {_d(b['seen'], br['seen'])} "
                     f"/ {_d(b['novel'], br['novel'])} | " + (f"{_f(o['all'])}" if o else "") + " |")
        L.append("")

    # ---- corpora
    L += ["## Mechanism corpora", "",
          "Per generator setting and class: mechanisms generated, kept (dropped by reason), distinct forms, forms "
          "seen in the literature training data (all 12 sources), and forms in the P_mech training corpora "
          f"(setting `{tr}`).", "",
          "| setting | class | x1 | mechanisms | kept | dropped | distinct forms | seen distinct | mechanisms with a "
          f"seen form | distinct in `{tr}` | mechanisms with a form in `{tr}` |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in res["corpora"]:
        dr = ", ".join(f"{k} {v}" for k, v in sorted(row["dropped"].items(), key=lambda kv: -kv[1])) or "none"
        L.append(f"| {row['setting']} | {row['class']} | {row['x1']} | {row['n']} | {row['kept']} | {dr} | "
                 f"{row['distinct']} | {row['seen_distinct']} | {row['seen_mechanisms']} "
                 f"({row['seen_mechanisms'] / max(1, row['kept']):.0%}) | {row['in_base_distinct']} | "
                 f"{row['in_base_mechanisms']} ({row['in_base_mechanisms'] / max(1, row['kept']):.0%}) |")
    L.append("")
    L += ["Generator settings (keyword arguments of each class's random generator; {} = its defaults):", ""]
    for s, v in cfg["settings"].items():
        L.append(f"* `{s}`: n = {v['n']} per class in {v['shards']} shards, seeds {v['seed']}..{v['seed'] + v['shards'] - 1}; "
                 + "; ".join(f"{c} {json.dumps(g)}" for c, g in v["gen"].items()))
    L.append("")

    # ---- foraging class
    for s in [tr] + [t for t in cfg["test"] if t != tr]:
        d = next((d for d in corpora if d["setting"] == s and d["class"] == "foraging"), None)
        if d is None:
            continue
        kept = sum(d["freq"].values())
        L += [f"### Foraging forms, setting `{s}`", "",
              "| form | mechanisms | share | constants | seen | nodes |", "|---|---|---|---|---|---|"]
        for k, v in list(d["freq"].items())[:MAX_FORMS]:
            t = trees.get(k)
            L.append(f"| `{k}` | {v} | {v / kept:.1%} | {d['n_consts'][k]} | "
                     f"{'yes' if k in lit_train['equal'] else 'no'} | {len(t) if t else ''} |")
        rest = list(d["freq"].items())[MAX_FORMS:]
        if rest:
            L.append(f"| ({len(rest)} further forms) | {sum(v for _, v in rest)} | | | "
                     f"{sum(k in lit_train['equal'] for k, _ in rest)} seen | |")
        L.append("")
    cov = res["ecocat2_novel"]
    hit = {k: v for k, v in cov.items() if v}
    L += ["### Coverage of the ecocat2 hold-out's novel forms", "",
          f"{len(cov)} distinct novel ecocat2 forms (absent from the 12 training sources); {len(hit)} of them "
          "occur among the forms of any mechanism class and setting"
          + (": " + "; ".join(f"`{k}` ({', '.join(v)})" for k, v in hit.items()) if hit else "") + ".", ""]

    # ---- sensitivity
    L += ["## Sensitivity of P_mech to the generator settings", "",
          f"Variant A trained on each setting (`{tr}` is the main one); P_lit = each literature prior, equal "
          f"weighting. LOSO lambda, and the change from P_lit alone at lambda = {lam[i01]} on the hold-outs "
          "(novel pairs), the temporal splits (novel pairs) and the held-out mechanism setting (all pairs; "
          "circular).", "",
          "| P_lit | P_mech | distinct training forms | LOSO lambda | LOSO change | hold-out novel | "
          "temporal 2010 / 2015 / 2020 novel | mechanisms heldout |", "|---|---|---|---|---|---|---|---|"]
    n_forms = {}
    for d in corpora:
        n_forms.setdefault(d["setting"], set()).update(d["freq"])
    for lit in lit_priors:
        for s in [tr] + cfg["sensitivity"]:
            for v in cfg["mech_variants"]:
                pm = f"A:{v}@{s}"
                r = C[f"equal|{lit}|{pm}"]
                L.append(f"| {lit} | {pm} | {len(n_forms.get(s, ()))} | {r['loso_lambda']:.4f} | "
                         f"{_d(r['loso_curve'][i01], r['loso_curve'][0])} | {_dc(r['holdout']['all'], 'novel', i01)} | "
                         + " / ".join(_dc(r["temporal"][y], "novel", i01) for y in ("2010", "2015", "2020"))
                         + f" | {_mech_pool(r, 'heldout', i01)} |")
    L.append("")

    # ---- properness
    pr = res["properness"]
    L += ["## Properness", "",
          f"P(finite tree) of the predictive of every P_mech and refit (hsr.treecheck.termination, first and last "
          f"retained sample): minimum {min(pr.values()):.6f} over {len(pr)} fits." if pr else "No diagnostics.", ""]
    if res.get("uncoded_mechanism_keys"):
        L += [f"Mechanism forms without a tree code (left out of training and tests): {res['uncoded_mechanism_keys']}.",
              ""]
    with open(notes_path) as fh:
        L += [fh.read().strip(), ""]
    with open(out_md, "w") as fh:
        fh.write("\n".join(L))


def _dc(sub, part, i):
    c = sub["curve"]
    return _d(c[i][part], c[0][part])


def _mech_pool(r, setting, i):
    """Change at grid index i on the pairs of every class of one test setting pooled."""
    num0 = num1 = den = 0.0
    for sub, v in r["mechtest"].items():
        if not sub.startswith(setting + ":"):
            continue
        c = v["curve"]
        if c[0]["all"] is None or c[i]["all"] is None:
            continue
        num0 += c[0]["all"] * c[0]["pairs"]
        num1 += c[i]["all"] * c[i]["pairs"]
        den += c[0]["pairs"]
    return f"{(num1 - num0) / den:+.2f}" if den else ""


if __name__ == "__main__":
    main(*sys.argv[1:])

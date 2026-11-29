# ===================================== mechanism-derived prior component (mechprior)
# P_lambda = (1 - lambda) P_lit + lambda P_mech (hsr.mechprior; config mechprior).
# P_mech is trained on large corpora of random mechanisms (hsr.mechanisms, every
# class including foraging); variant A is a tree prior trained on the mechanism
# forms alone, variant B is hpy2_src with the mechanisms as one more source.
#
# Conda paths here are relative to workflow/rules/.
#
# Steps and where they run:
#   mechprior_bundle   locally (reads the existing LOSO, hold-out and temporal run
#                      directories, which are not committed) -> committed
#                      results/mechprior/lit.json.gz
#   mechprior_shard, mechprior_corpus, mechprior_keys, mechprior_trees,
#   mechprior_trees_all, mechprior_folds, mechprior_hpyv, mechprior_fnprior,
#   mechprior_group    GitHub Actions (.github/workflows/mechprior.yml, started by a
#                      push that changes .github/mechprior-trigger)
#   mechprior_report   anywhere (cheap); reads the committed bundle, corpora, tree
#                      codes and fit scores
#
#     snakemake --cores 1 --rerun-triggers=mtime results/mechprior/lit.json.gz \
#         --allowed-rules mechprior_bundle
#     (Actions run; download its mechprior-results artifact into the checkout)
#     snakemake --cores 1 --rerun-triggers=mtime mechprior --allowed-rules mechprior_report mechprior
MP = config["mechprior"]
MP_SET = MP["settings"]
MP_CLASSES = MP["classes"]
MP_TRAIN_SETTINGS = [MP["train"]] + list(MP["sensitivity"])
MP_ALL_SETTINGS = MP_TRAIN_SETTINGS + list(MP["test"])
MP_LIT_RUNS = LOSO_RUNS + HOLDOUT_RUNS + TEMPORAL_RUNS
MP_MECHTEST = [f"mechtest_{w}" for w in ("equal", "pooled")]
MP_LIT_HPYV = [p for p in MP["lit_priors"] if not p.startswith("fnprior")]
MP_BUNDLE_PRIORS = list(MP["lit_priors"]) + [MP["src_variant"]]
MP_CORPORA = [f"results/mechprior/corpora/{s}_{c}.json" for s in MP_ALL_SETTINGS for c in MP_CLASSES]
MP_DIR = "results/mechprior"


def _mp_fits():
    """Every fit output, heaviest first (equal weighting), for balanced Actions groups."""
    fits = []
    for kind in ("B", "Bref"):
        for r in MP_LIT_RUNS + MP_MECHTEST:
            fits.append(f"{MP_DIR}/fits/{kind}_{r}/hpyv_{MP['src_variant']}.json")
    for r in MP_MECHTEST:
        fits += [f"{MP_DIR}/fits/lit_{r}/hpyv_{v}.json" for v in MP_LIT_HPYV]
        if any(p.startswith("fnprior") for p in MP["lit_priors"]):
            fits.append(f"{MP_DIR}/fits/lit_{r}/fnprior.json")
    for s in MP_TRAIN_SETTINGS:
        fits += [f"{MP_DIR}/fits/A_{s}/hpyv_{v}.json" for v in MP["mech_variants"]]
    return sorted(fits, key=lambda f: ("pooled" in f, f))


MP_FITS = _mp_fits()


def _mp_run_dir_files(runs):
    out = []
    for r in runs:
        pre = "hpyvt" if r.startswith("temporal_") else "hpyv"
        out += [f"results/grammar/{r}/folds.json", f"results/grammar/{r}/fnprior.json"]
        out += [f"results/grammar/{r}/{pre}_{v}.json" for v in MP_BUNDLE_PRIORS if not v.startswith("fnprior")]
    return out


def _mp_kind(r):
    return "loso" if r.startswith("loso_") else ("holdout" if r.startswith("holdout_") else "temporal")


rule mechprior:
    input:
        "results/grammar/mechprior.md",
        "results/grammar/mechprior.json",


rule mechprior_bundle:
    """Compact extract of the literature runs (training counts, test pairs,
    novelty, tree codes, the literature priors' log P of every test form)."""
    input:
        runs=_mp_run_dir_files(MP_LIT_RUNS),
        trees=["results/grammar/hpyv/trees.json", "results/grammar/hpyv/trees_holdout.json",
               "results/grammar/temporal/trees.json"],
        code=["hsr/mechprior.py", "workflow/scripts/mechprior_steps.py"],
    output:
        f"{MP_DIR}/lit.json.gz",
    params:
        runs=" ".join(f"{r}={_mp_kind(r)}:results/grammar/{r}" for r in MP_LIT_RUNS),
        priors=" ".join(MP_BUNDLE_PRIORS),
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/mechprior_steps.py bundle {output} --trees {input.trees} "
        "--runs {params.runs} --priors {params.priors}"


rule mechprior_shard:
    """One shard of a mechanism corpus (compact: form frequencies and drop counts)."""
    input:
        code="hsr/mechanisms.py",
    output:
        temp(f"{MP_DIR}/corpora/shards/{{setting}}_{{cls}}_{{j}}.json"),
    wildcard_constraints:
        setting="|".join(MP_ALL_SETTINGS),
        cls="|".join(MP_CLASSES),
        j=r"\d+",
    params:
        n=lambda wc: MP_SET[wc.setting]["n"] // MP_SET[wc.setting]["shards"],
        seed=lambda wc: MP_SET[wc.setting]["seed"] + int(wc.j),
        gen=lambda wc: json.dumps(MP_SET[wc.setting]["gen"][wc.cls]).replace("'", ""),
        max_consts=MP["max_consts"],
        max_terms=MP["max_terms"],
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python -m hsr.mechanisms --class {wildcards.cls} --n {params.n} --seed {params.seed} "
        "--max-consts {params.max_consts} --max-terms {params.max_terms} --gen '{params.gen}' --summary --out {output}"


rule mechprior_corpus:
    input:
        lambda wc: [f"{MP_DIR}/corpora/shards/{wc.setting}_{wc.cls}_{j}.json"
                    for j in range(MP_SET[wc.setting]["shards"])],
    output:
        f"{MP_DIR}/corpora/{{setting}}_{{cls}}.json",
    wildcard_constraints:
        setting="|".join(MP_ALL_SETTINGS),
        cls="|".join(MP_CLASSES),
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/mechprior_steps.py merge {output} {input}"


rule mechprior_keys:
    input:
        bundle=f"{MP_DIR}/lit.json.gz",
        corpora=MP_CORPORA,
    output:
        temp(f"{MP_DIR}/mech_keys.json"),
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/mechprior_steps.py keys {output} {input.bundle} {input.corpora}"


rule mechprior_trees:
    """Tree codes (hpyv_trees.py, checked against fnprior's events) of the mechanism forms not in the bundle."""
    input:
        mkeys=f"{MP_DIR}/mech_keys.json",
        code=["workflow/scripts/hpyv_trees.py", "hsr/treecode.py", "hsr/fnprior_tools.py"],
    output:
        f"{MP_DIR}/trees_mech.json",
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/hpyv_trees.py {output} {input.mkeys}"


rule mechprior_trees_all:
    input:
        bundle=f"{MP_DIR}/lit.json.gz",
        trees=f"{MP_DIR}/trees_mech.json",
    output:
        f"{MP_DIR}/trees_all.json",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/mechprior_steps.py trees_all {output} {input.bundle} {input.trees}"


rule mechprior_cfg:
    """The mechprior config as a file, so that folds and the report depend on it."""
    output:
        f"{MP_DIR}/cfg.json",
    params:
        cfg=MP,
    run:
        with open(output[0], "w") as fh:
            json.dump(params.cfg, fh, indent=1, sort_keys=True)


rule mechprior_folds:
    input:
        bundle=f"{MP_DIR}/lit.json.gz",
        trees=f"{MP_DIR}/trees_all.json",
        cfg=f"{MP_DIR}/cfg.json",
        corpora=MP_CORPORA,
        code=["hsr/mechprior.py", "workflow/scripts/mechprior_steps.py"],
    output:
        folds=temp(f"{MP_DIR}/fits/{{fit}}/folds.json"),
        support=f"{MP_DIR}/fits/{{fit}}/support.json",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/mechprior_steps.py folds {output.folds} {wildcards.fit} {input.bundle} "
        "{input.trees} {input.cfg} {input.corpora}"


rule mechprior_hpyv:
    input:
        folds=f"{MP_DIR}/fits/{{fit}}/folds.json",
        trees=f"{MP_DIR}/trees_all.json",
        variant="results/grammar/hpyv/variants/{v}.json",
        code=["workflow/scripts/hpyv_score.py"] + HPYV_CODE,
    output:
        f"{MP_DIR}/fits/{{fit}}/hpyv_{{v}}.json",
    params:
        sweeps=HPYV["sweeps"],
        keep=HPYV["keep"],
    conda:
        "../envs/fnprior.yaml"
    shell:
        # the sources argument is unused: every fold carries train_labels
        "python workflow/scripts/hpyv_score.py {input.folds} {input.trees} {input.folds} {input.variant} {output} "
        "{params.sweeps} {params.keep}"


rule mechprior_fnprior:
    input:
        folds=f"{MP_DIR}/fits/{{fit}}/folds.json",
        code="workflow/scripts/fnprior_score.py",
    output:
        f"{MP_DIR}/fits/{{fit}}/fnprior.json",
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/fnprior_score.py {input.folds} {output}"


rule mechprior_group:
    """Every groups-th fit (one GitHub Actions matrix job)."""
    input:
        lambda wc: MP_FITS[int(wc.g)::MP["groups"]],
    output:
        touch(f"{MP_DIR}/fits/group_{{g}}.done"),
    wildcard_constraints:
        g=r"\d+",


rule mechprior_report:
    input:
        bundle=f"{MP_DIR}/lit.json.gz",
        corpora=MP_CORPORA,
        trees=f"{MP_DIR}/trees_mech.json",
        fits=MP_FITS,
        supports=sorted({os.path.join(os.path.dirname(f), "support.json") for f in MP_FITS}),
        cfg=f"{MP_DIR}/cfg.json",
        notes="workflow/notes/mechprior.md",
        code=["workflow/scripts/mechprior_report.py", "hsr/mechprior.py", "hsr/blend.py"],
    output:
        md="results/grammar/mechprior.md",
        json="results/grammar/mechprior.json",
    params:
        run_id=f"{MP_DIR}/RUN_ID",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/mechprior_report.py {output.md} {output.json} {input.cfg} "
        "{input.bundle} {input.trees} {input.notes} {params.run_id} {MP_DIR}/fits {input.corpora}"

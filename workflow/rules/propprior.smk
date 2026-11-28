# ================================================ property-tilted priors (propprior)
# P_beta(T) = P_tree(T) exp(beta . phi(T)) / Z(beta) (hsr.propprior; config
# propprior): phi a vector of semantic properties of the form (positive,
# monotone, saturating, limits at 0 and infinity, ...), beta fitted by
# leave-one-source-out, Z(beta) = E_{P_tree}[exp(beta . phi)] by Monte Carlo
# from forward samples of P_tree. Included from workflow/Snakefile (uses its
# LOSO, LOSO_RUNS, MECH_RUNS, MECH_CLASSES, TEMPORAL_RUNS, HPYV, HOLDOUTS,
# LA_SPEC); conda paths are relative to workflow/rules/.
#
# Three steps, as the look-alike test:
#   1. propprior_input (local): a compact, committed extract of each run's
#      folds.json (support, tree codes, training list, test pairs) in
#      results/propprior/inputs/<run>.json.xz.
#   2. propprior_sample (GitHub Actions, .github/workflows/propprior.yml,
#      started by a push that changes .github/propprior-trigger): retrain one
#      base prior on one run's training forms, score the support, draw two sets
#      of forward samples and compute phi. Artifacts are downloaded into
#      results/propprior/samples/<run>/<prior>.json.gz and the run id committed
#      as results/propprior/RUN_ID.
#   3. propprior_report (local, cheap): results/grammar/propprior.md/json.
#
#     snakemake --use-conda --cores 1 --rerun-triggers=mtime propprior_inputs \
#         --allowed-rules propprior_input propprior_inputs
#     gh run download <id> -D tmp; (copy tmp/propprior-samples-*/* to results/propprior/samples/)
#     snakemake --use-conda --cores 1 --rerun-triggers=mtime propprior \
#         --allowed-rules propprior_report propprior
PP = config["propprior"]
PP_PRIORS = list(PP["priors"])
PP_RUNS = LOSO_RUNS + MECH_RUNS + TEMPORAL_RUNS
PP_SAMPLES = expand("results/propprior/samples/{run}/{prior}.json.gz", run=PP_RUNS, prior=PP_PRIORS)
PP_SCORE_FILE = {p: ("fnprior.json" if p.startswith("fnprior") else "hpyv_" + p + ".json") for p in PP_PRIORS}


def _pp_trees(wc):
    if wc.run.startswith("mechholdout_"):
        return "results/grammar/hpyv/trees_mech.json"
    if wc.run.startswith("temporal_"):
        return "results/grammar/temporal/trees.json"
    return "results/grammar/hpyv/trees.json"


def _pp_check():
    """Committed run scores to compare the retrained base priors with (read if present; not inputs)."""
    out = {}
    for r in PP_RUNS:
        files = {p: (f.replace("hpyv_", "hpyvt_") if r.startswith("temporal_") else f) for p, f in PP_SCORE_FILE.items()}
        out[r] = {"dir": f"results/grammar/{r}", "files": files}
    return out


PP_SPEC = {
    "priors": PP_PRIORS,
    "weightings": ["equal", "pooled"],
    "ridge": PP["ridge"],
    "n_samples": PP["n_samples"],
    "loso_sources": LOSO,
    "holdouts": HOLDOUTS,
    "mech_classes": MECH_CLASSES,
    "cutoffs": TEMPORAL["cutoffs"],
    "inputs_dir": "results/propprior/inputs",
    "samples_dir": "results/propprior/samples",
    "run_id": "results/propprior/RUN_ID",
    "check": _pp_check(),
    "lookalike": {"designs": LA_SPEC["designs"], "deltas": LA_SPEC["deltas"],
                  "temporal_cutoff": config["lookalike"]["temporal_cutoff"]} if PP.get("lookalike", True) else None,
}


rule propprior:
    input:
        "results/grammar/propprior.md",


rule propprior_inputs:
    input:
        expand("results/propprior/inputs/{run}.json.xz", run=PP_RUNS),


rule propprior_input:
    """Compact extract of one run's folds (committed; the runners' input)."""
    input:
        folds="results/grammar/{run}/folds.json",
        trees=_pp_trees,
        sources="results/grammar/hpyv/sources.json",
        code=["workflow/scripts/propprior_steps.py", "workflow/scripts/hpyv_score.py"],
    output:
        "results/propprior/inputs/{run}.json.xz",
    wildcard_constraints:
        run="[^/]+",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/propprior_steps.py input {input.folds} {input.trees} "
        "{input.sources} {output}"


rule propprior_variant:
    """One base prior's settings (config hpyv.variants; fnprior_kn: fnprior itself)."""
    output:
        "results/propprior/variants/{prior}.json",
    params:
        spec=lambda wc: HPYV["variants"].get(wc.prior, {}),
    run:
        with open(output[0], "w") as fh:
            json.dump({"name": wildcards.prior, **params.spec}, fh, indent=1)


rule propprior_phi_config:
    output:
        "results/propprior/phi_config.json",
    params:
        phi=PP["phi"],
    run:
        with open(output[0], "w") as fh:
            json.dump(dict(params.phi), fh, indent=1)


rule propprior_sample:
    """Retrain one base prior on one run, score its support, draw two forward-sample
    sets and compute phi (GitHub Actions)."""
    input:
        inp="results/propprior/inputs/{run}.json.xz",
        variant="results/propprior/variants/{prior}.json",
        phi="results/propprior/phi_config.json",
        code=["workflow/scripts/propprior_steps.py", "hsr/propprior.py", "workflow/scripts/hpyv_score.py",
              "workflow/scripts/hpyv_calib.py"] + HPYV_CODE,
    output:
        "results/propprior/samples/{run}/{prior}.json.gz",
    wildcard_constraints:
        run="[^/]+",
    params:
        sweeps=HPYV["sweeps"],
        keep=HPYV["keep"],
        n=PP["n_samples"],
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/propprior_steps.py sample {input.inp} {input.variant} {output} "
        "{params.sweeps} {params.keep} {params.n} {input.phi}"


rule propprior_samples:
    input:
        PP_SAMPLES,


rule propprior_report:
    input:
        inputs=expand("results/propprior/inputs/{run}.json.xz", run=PP_RUNS),
        samples=PP_SAMPLES,
        run_id="results/propprior/RUN_ID",
        lookalike=(["results/lookalike/design.json", "results/lookalike_c7/design.json"] + LA_SHARDS + LA7_SHARDS
                   if PP_SPEC["lookalike"] else []),
        code=["workflow/scripts/propprior_report.py", "workflow/scripts/propprior_steps.py", "hsr/propprior.py",
              "workflow/scripts/lookalike_steps.py", "hsr/lookalike.py"],
    output:
        md="results/grammar/propprior.md",
        json="results/grammar/propprior.json",
    params:
        spec=lambda wc: json.dumps(PP_SPEC).replace("'", ""),
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/propprior_steps.py report {output.md} {output.json} '{params.spec}'"

# ==================================== equivalent trees (rules equivtrees_*)
# Prior mass on trees that are not the canonical code of their own form, the
# mass of each test form's whole class of equivalent trees, and three proper
# fixes (hsr.equivtrees; config equivtrees). Heavy (sympy on every sampled
# tree): run on GitHub Actions (.github/workflows/equivtrees.yml, started by a
# push that changes .github/equivtrees-trigger); the report is built from the
# downloaded intermediate files:
#
#     snakemake --cores 1 --rerun-triggers mtime equivtrees --allowed-rules equivtrees_report equivtrees
EQT = config["equivtrees"]
EQT_RUNS = EQT["runs"]
EQT_CODE = ["workflow/scripts/equivtrees.py", "hsr/equivtrees.py", "hsr/treecode.py", "hsr/pyp.py",
            "hsr/adaptor.py", "hsr/treecheck.py", "hsr/canonical.py", "hsr/fnprior_tools.py"]
EQT_DIR = "results/equivtrees/{run}"


def _eqt_shards(n):
    return [f"{i}of{n}" for i in range(n)]


rule equivtrees:
    input:
        "results/grammar/equivtrees.md",


rule equivtrees_fit:
    """Every prior of config equivtrees.priors trained on the run's training forms (seed 0, as hpyv_scores)."""
    input:
        folds="results/grammar/{run}/folds.json",
        code=EQT_CODE,
    output:
        EQT_DIR + "/models.pkl",
    params:
        variants=lambda wc: json.dumps(HPYV["variants"]),
        priors=",".join(EQT["priors"]),
        sweeps=HPYV["sweeps"],
        keep=HPYV["keep"],
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/equivtrees.py fit {input.folds} {output} '{params.variants}' {params.priors} "
        "{params.sweeps} {params.keep}"


rule equivtrees_sample:
    input:
        models=EQT_DIR + "/models.pkl",
    output:
        EQT_DIR + "/samples.json",
    params:
        n=EQT["n_samples"],
        seed=EQT["seed"],
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/equivtrees.py sample {input.models} {output} {params.n} {params.seed}"


rule equivtrees_canon_shard:
    input:
        samples=EQT_DIR + "/samples.json",
        models=EQT_DIR + "/models.pkl",
    output:
        EQT_DIR + "/canon/{shard}.json",
    wildcard_constraints:
        shard=r"\d+of\d+",
    params:
        cpu=EQT["cpu_limit"],
        nodes=EQT["max_nodes"],
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/equivtrees.py canon {input.samples} {input.models} {wildcards.shard} {output} "
        "{params.cpu} {params.nodes}"


rule equivtrees_canon:
    input:
        expand(EQT_DIR + "/canon/{shard}.json", shard=_eqt_shards(EQT["canon_shards"]), allow_missing=True),
    output:
        EQT_DIR + "/canon.json",
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/equivtrees.py merge {output} {input}"


rule equivtrees_constrained:
    input:
        models=EQT_DIR + "/models.pkl",
        samples=EQT_DIR + "/samples.json",
        canon=EQT_DIR + "/canon.json",
    output:
        EQT_DIR + "/constrained.json",
    params:
        min_count=EQT["forbid_min_count"],
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/equivtrees.py constrained {input.models} {input.samples} {input.canon} {output} "
        "{params.min_count}"


rule equivtrees_enum_shard:
    input:
        models=EQT_DIR + "/models.pkl",
        samples=EQT_DIR + "/samples.json",
        canon=EQT_DIR + "/canon.json",
        cons=EQT_DIR + "/constrained.json",
    output:
        EQT_DIR + "/enum/{shard}.json",
    wildcard_constraints:
        shard=r"\d+of\d+",
    params:
        cap=EQT["class_cap"],
        ins_cap=EQT["insertion_cap"],
        extra=EQT["extra_nodes"],
        check=EQT["full_checks"],
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/equivtrees.py enum {input.models} {input.samples} {input.canon} {input.cons} "
        "{wildcards.shard} {output} {params.cap} {params.ins_cap} {params.extra} {params.check}"


def _eqt_report_args(wc=None):
    out = []
    for r in EQT_RUNS:
        d = f"results/equivtrees/{r}"
        enums = ",".join(f"{d}/enum/{s}.json" for s in _eqt_shards(EQT["enum_shards"]))
        out += [r, f"{d}/models.pkl", f"{d}/samples.json", f"{d}/canon.json", f"{d}/constrained.json", enums]
    return " ".join(out)


rule equivtrees_report:
    input:
        models=expand(EQT_DIR + "/models.pkl", run=EQT_RUNS),
        samples=expand(EQT_DIR + "/samples.json", run=EQT_RUNS),
        canon=expand(EQT_DIR + "/canon.json", run=EQT_RUNS),
        cons=expand(EQT_DIR + "/constrained.json", run=EQT_RUNS),
        enum=expand(EQT_DIR + "/enum/{shard}.json", run=EQT_RUNS, shard=_eqt_shards(EQT["enum_shards"])),
        notes="workflow/notes/equivtrees.md",
        code="workflow/scripts/equivtrees.py",
    output:
        md="results/grammar/equivtrees.md",
        json="results/grammar/equivtrees.json",
    params:
        args=_eqt_report_args(),
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/equivtrees.py report {output.md} {output.json} {input.notes} {params.args}"

# ======================================== prior wash-out test (washout_*)
# How quickly do data overrule the learned prior? hsr.washout (config washout).
# Every step runs on GitHub Actions (.github/workflows/washout.yml, started by a
# push that changes .github/washout-trigger, whose last line names the core run
# the priors and folds come from: [core=<run id>]):
#   washout_design   true forms, nested trajectories, priors over the candidates
#   washout_small    Laplace evidence of every candidate at ns_small (shards)
#   washout_screen   candidates kept per true form for ns_large
#   washout_large    Laplace evidence of the kept candidates at ns_large (shards)
#   washout_report   results/grammar/washout.md / .json / .pdf / .png
# The outputs are downloaded from the run's artifacts and committed (design,
# screen, RUN_ID and the report; not the shards).
WO = config["washout"]
WO_REPORT_ONLY = ("jobs", "pair")
WO_CFG = json.dumps({k: v for k, v in WO.items() if k not in WO_REPORT_ONLY}).replace("'", "")
WO_RUN = f"results/grammar/{WO['run']}"
WO_SMALL = [f"results/washout/small/{i}of{WO['shards_small']}.npz" for i in range(WO["shards_small"])]
WO_LARGE = [f"results/washout/large/{i}of{WO['shards_large']}.npz" for i in range(WO["shards_large"])]
WO_CODE = ["hsr/washout.py", "hsr/lookalike.py", "workflow/scripts/washout_steps.py"]


rule washout:
    input:
        "results/grammar/washout.md",


rule washout_design:
    """True forms, nested simulated trajectories and the priors over the candidate set."""
    input:
        lookalike="results/lookalike/design.json",
        folds=f"{WO_RUN}/folds.json",
        priors=expand(f"{WO_RUN}/{{f}}.json", f=sorted(set(WO["priors"].values()))),
        code=WO_CODE + ["hsr/simulate.py"],
    output:
        "results/washout/design.json.gz",
    params:
        cfg=WO_CFG,
        prior_dir=WO_RUN,
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/washout_steps.py design {output} {input.lookalike} "
        "{input.folds} {params.prior_dir} '{params.cfg}'"


rule washout_small:
    """Laplace log evidence of candidates i::n at the small sizes on every trajectory."""
    input:
        design="results/washout/design.json.gz",
        code=WO_CODE + ["hsr/likelihood.py"],
    output:
        "results/washout/small/{i}of{n}.npz",
    conda:
        "../envs/hsr.yaml"
    shell:
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH={ROOT} python workflow/scripts/washout_steps.py "
        "small {input.design} {output} {wildcards.i} {wildcards.n}"


rule washout_screen:
    """Candidates kept for the large sizes, per true form."""
    input:
        design="results/washout/design.json.gz",
        small=WO_SMALL,
        code=WO_CODE,
    output:
        "results/washout/screen.json",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/washout_steps.py screen {input.design} {output} {input.small}"


rule washout_large:
    """Laplace log evidence of the kept candidates (shard i::n of their union) at the large sizes."""
    input:
        design="results/washout/design.json.gz",
        screen="results/washout/screen.json",
        code=WO_CODE + ["hsr/likelihood.py"],
    output:
        "results/washout/large/{i}of{n}.npz",
    conda:
        "../envs/hsr.yaml"
    shell:
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH={ROOT} python workflow/scripts/washout_steps.py "
        "large {input.design} {input.screen} {output} {wildcards.i} {wildcards.n}"


rule washout_report:
    """Wash-out tables and figure."""
    input:
        design="results/washout/design.json.gz",
        screen="results/washout/screen.json",
        small=WO_SMALL,
        large=WO_LARGE,
        code=WO_CODE,
    output:
        md="results/grammar/washout.md",
        json="results/grammar/washout.json",
        pdf="results/grammar/washout.pdf",
        png="results/grammar/washout.png",
    params:
        stem="results/grammar/washout",
        run_id="results/washout/RUN_ID",
        pair=json.dumps(WO["pair"]).replace("'", ""),
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/washout_steps.py report {output.md} {output.json} {params.stem} "
        "{input.design} {input.screen} {params.run_id} results/washout/small results/washout/large '{params.pair}'"

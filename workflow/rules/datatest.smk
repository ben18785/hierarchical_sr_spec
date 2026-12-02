# ===================================== data-adjudicated test of the priors (datatest_*)
# Real biology/ecology x-y datasets adjudicate between candidate forms found
# without the literature (PySR, sym0 samples) and the published forms; the priors,
# retrained without the sources that analysed the data, are scored on how much
# mass they give the forms the data prefer (hsr.datatest; config/datatest.yaml).
# Conda paths here are relative to workflow/rules/.
#
# Every step runs on GitHub Actions (.github/workflows/datatest.yml, started by a
# push that changes .github/datatest-trigger); the committed outputs come from its
# artifacts. Steps:
#   datatest_cfg, datatest_fetch (CRAN tarballs, sha256-pinned), datatest_spec,
#   datatest_extract (R), datatest_design                 -> data, design
#   datatest_pysr, datatest_pysr_keys                       -> PySR forms per data version
#   datatest_prior                                          -> one prior on one prior set (+ samples)
#   datatest_candidates                                     -> candidate sets
#   datatest_evidence, datatest_score                       -> evidence shards, prior scores
#   datatest_report                                         -> results/grammar/datatest.md/json
configfile: "config/datatest.yaml"

DT = dict(config["datatest"])
if config.get("datatest_pilot"):
    # pilot (--config datatest_pilot=1): config datatest.pilot overrides, merged one level deep
    for _k, _v in DT["pilot"].items():
        DT[_k] = {**DT[_k], **_v} if isinstance(_v, dict) and isinstance(DT.get(_k), dict) else _v
DT_DIR = "results/datatest"
DT_RAW = f"{DT_DIR}/raw"
DT_CODE = ["hsr/datatest.py", "workflow/scripts/datatest_steps.py", "workflow/scripts/datatest_variants.py"]
DT_NP = DT["pysr"]["shards"]
DT_NE = DT["evidence_shards"]


def _dt_sets():
    """{set id: level} as hsr.datatest.set_ids (no imports at parse time)."""
    sets = {"L0": "L0"}
    for F in DT["families"].values():
        sets["L1-" + "+".join(sorted(F["provenance"]))] = "L1"
        sets[f"L2-{F['subfield']}"] = "L2"
    return sets


DT_SETS = _dt_sets()
DT_SUBPAIRS = sorted({("L1-" + "+".join(sorted(F["provenance"])), F["subfield"]) for F in DT["families"].values()})
DT_SUBSCORES = [f"{DT_DIR}/subscores/{s}/{f}/{p}.npz" for s, f in DT_SUBPAIRS for p in DT["variants"]["subfield_priors"]]
DT_SAMPLES = [f"{DT_DIR}/priors/{s}/{p}.json" for s, lev in sorted(DT_SETS.items())
              for p in DT["samples"].get(f"priors_{lev}", [])]


rule datatest:
    input:
        "results/grammar/datatest.md",
        "results/grammar/datatest.json",


rule datatest_cfg:
    output:
        f"{DT_DIR}/cfg.json",
    run:
        with open(output[0], "w") as fh:
            json.dump({**DT, "variants": config["hpyv"]["variants"]}, fh, indent=1)


rule datatest_vcfg:
    """Settings of the robustness variants (report only; kept apart from cfg.json so that a report
    on an earlier run's artifacts uses the current settings)."""
    output:
        f"{DT_DIR}/vcfg.json",
    run:
        with open(output[0], "w") as fh:
            json.dump(DT["variants"], fh, indent=1)


rule datatest_fetch:
    """Pinned CRAN source tarballs (config datatest.cran; sha256 checked)."""
    input:
        cfg=f"{DT_DIR}/cfg.json",
        code=DT_CODE,
    output:
        f"{DT_RAW}/manifest.json",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py fetch {DT_RAW} {input.cfg}"


rule datatest_spec:
    input:
        cfg=f"{DT_DIR}/cfg.json",
        code=DT_CODE,
    output:
        f"{DT_DIR}/r_spec.json",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py spec {output} {input.cfg}"


rule datatest_extract:
    """Raw x-y points of every R-read object (data/ of the tarballs; R's datasets package)."""
    input:
        man=f"{DT_RAW}/manifest.json",
        spec=f"{DT_DIR}/r_spec.json",
        code="workflow/scripts/datatest_extract.R",
    output:
        "hsr/data/datatest/datasets.csv",
    conda:
        "../envs/r.yaml"
    shell:
        "Rscript workflow/scripts/datatest_extract.R {DT_RAW} {input.spec} {output}"


rule datatest_design:
    """Chosen datasets (scaled), splits, prior sets and published forms; data manifest."""
    input:
        csv="hsr/data/datatest/datasets.csv",
        man=f"{DT_RAW}/manifest.json",
        cfg=f"{DT_DIR}/cfg.json",
        code=DT_CODE,
    output:
        design=f"{DT_DIR}/design.json",
        man="hsr/data/datatest/manifest.json",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py design {input.csv} {input.man} "
        "{output.design} {output.man} {input.cfg}"


rule datatest_pysr:
    """PySR (no prior) on one shard of the (dataset, data version) tasks; every hall-of-fame equation."""
    input:
        design=f"{DT_DIR}/design.json",
        cfg=f"{DT_DIR}/cfg.json",
        code=DT_CODE,
    output:
        f"{DT_DIR}/pysr/raw_{{i}}of{DT_NP}.json",
    conda:
        "../envs/pysr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py pysr {input.design} {wildcards.i} {DT_NP} "
        "{output} {input.cfg}"


rule datatest_pysr_keys:
    """Canonical generalised keys of the PySR equations (CPU-time limit per equation)."""
    input:
        raw=f"{DT_DIR}/pysr/raw_{{i}}of{DT_NP}.json",
        code=DT_CODE,
    output:
        f"{DT_DIR}/pysr/keys_{{i}}of{DT_NP}.json",
    params:
        lim=DT["samples"]["cpu_limit"],
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py pysr_keys {input.raw} {output} {params.lim}"


rule datatest_prior:
    """One prior trained on one prior set (committed subfield design: per-model forms and labels);
    forward samples canonicalised where config datatest.samples asks for them. The fitted prior is
    pickled next to the JSON output (<prior>.pkl, read by datatest_score; not declared as an output so
    that downstream jobs on Actions need only the small JSON files)."""
    input:
        design=f"{DT_DIR}/design.json",
        sf="results/subfield/design.json.xz",
        cfg=f"{DT_DIR}/cfg.json",
        code=DT_CODE,
    output:
        js=f"{DT_DIR}/priors/{{set}}/{{prior}}.json",
    wildcard_constraints:
        prior="|".join(DT["priors"]),
    resources:
        mem_mb=lambda wc: DT["mem_mb"][wc.prior],
    conda:
        "../envs/fnprior.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py prior {input.design} {input.sf} "
        "'{wildcards.set}' {wildcards.prior} {DT_DIR}/priors/{wildcards.set}/{wildcards.prior}.pkl {output.js} {input.cfg}"


rule datatest_candidates:
    input:
        design=f"{DT_DIR}/design.json",
        cfg=f"{DT_DIR}/cfg.json",
        pkeys=[f"{DT_DIR}/pysr/keys_{i}of{DT_NP}.json" for i in range(DT_NP)],
        samples=DT_SAMPLES,
        code=DT_CODE,
    output:
        f"{DT_DIR}/candidates.json.xz",
    conda:
        "../envs/fnprior.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py candidates {input.design} {output} {input.cfg} "
        "{input.pkeys} -- {input.samples}"


rule datatest_subprior:
    """P_f of the subfield experiment on an L1 prior set: one prior trained on the set's models of one
    subfield; raw log P of every candidate."""
    input:
        design=f"{DT_DIR}/design.json",
        cands=f"{DT_DIR}/candidates.json.xz",
        sf="results/subfield/design.json.xz",
        cfg=f"{DT_DIR}/cfg.json",
        code=DT_CODE,
    output:
        f"{DT_DIR}/subscores/{{set}}/{{subfield}}/{{prior}}.npz",
    resources:
        mem_mb=lambda wc: DT["mem_mb"][wc.prior],
    conda:
        "../envs/fnprior.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py subprior {input.design} {input.cands} {input.sf} "
        "'{wildcards.set}' {wildcards.subfield} {wildcards.prior} {output} {input.cfg}"


rule datatest_invariance:
    """Units filter: scale invariance of every candidate (hsr.properties; applied in the report)."""
    input:
        cands=f"{DT_DIR}/candidates.json.xz",
        code=DT_CODE,
    output:
        f"{DT_DIR}/invariant.json",
    threads: 4
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py invariance {input.cands} {output} {threads}"


rule datatest_evidence:
    input:
        design=f"{DT_DIR}/design.json",
        cands=f"{DT_DIR}/candidates.json.xz",
        cfg=f"{DT_DIR}/cfg.json",
        code=DT_CODE,
    output:
        f"{DT_DIR}/evidence/{{i}}of{DT_NE}.npz",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py evidence {input.design} {input.cands} "
        "{wildcards.i} {DT_NE} {output} {input.cfg}"


rule datatest_score:
    input:
        design=f"{DT_DIR}/design.json",
        cands=f"{DT_DIR}/candidates.json.xz",
        sf="results/subfield/design.json.xz",
        cfg=f"{DT_DIR}/cfg.json",
        priors=lambda wc: [f"{DT_DIR}/priors/{wc.set}/{p}.json" for p in DT["priors"]],
        code=DT_CODE,
    output:
        f"{DT_DIR}/scores/{{set}}.npz",
    params:
        pkls=lambda wc: " ".join(f"'{DT_DIR}/priors/{wc.set}/{p}.pkl'" for p in DT["priors"]),
    conda:
        "../envs/fnprior.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py score {input.design} {input.cands} {input.sf} "
        "'{wildcards.set}' {output} {input.cfg} {params.pkls}"


rule datatest_report:
    input:
        design=f"{DT_DIR}/design.json",
        cands=f"{DT_DIR}/candidates.json.xz",
        inv=f"{DT_DIR}/invariant.json",
        sub=DT_SUBSCORES,
        sfj="results/grammar/subfield.json",
        vcfg=f"{DT_DIR}/vcfg.json",
        cfg=f"{DT_DIR}/cfg.json",
        ev=[f"{DT_DIR}/evidence/{i}of{DT_NE}.npz" for i in range(DT_NE)],
        scores=[f"{DT_DIR}/scores/{s}.npz" for s in sorted(DT_SETS)],
        pkeys=[f"{DT_DIR}/pysr/keys_{i}of{DT_NP}.json" for i in range(DT_NP)],
        priors=[f"{DT_DIR}/priors/{s}/{p}.json" for s in sorted(DT_SETS) for p in DT["priors"]],
        code=DT_CODE,
    output:
        md="results/grammar/datatest.md",
        js="results/grammar/datatest.json",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/datatest_steps.py report {input.design} {input.cands} {input.inv} "
        "{output.md} {output.js} {DT_DIR}/RUN_ID {input.cfg} {DT_DIR}/evidence {DT_DIR}/scores {DT_DIR}/pysr "
        "{DT_DIR}/priors {DT_DIR}/subscores {input.sfj} {input.vcfg}"

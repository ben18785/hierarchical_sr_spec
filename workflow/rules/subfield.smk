# ======================================== subfield-conditioned prior (subfield_*)
# Does conditioning the prior on the user's subfield help?
#     P_cond(T | f) = w_f P_f(T) + (1 - w_f) P_pooled(T)
# (hsr.subfield; config subfield). P_pooled is retrained on the committed
# training list of each run it reproduces (results/propprior/inputs), P_f on the
# models labelled f (config subfield.labels); w by leave one source out.
#
# Three steps, as learncurve:
#   1. subfield_design (local, cheap; committed): labels, test pairs and the
#      tree codes of every scored form, from the learncurve design and the
#      committed propprior extracts:
#        snakemake --use-conda --cores 1 --rerun-triggers=mtime results/subfield/design.json.xz \
#            --allowed-rules subfield_design
#   2. subfield_score (GitHub Actions, .github/workflows/subfield.yml, started by
#      a push that changes .github/subfield-trigger): one prior on one fit.
#      Artifacts go to results/subfield/scores/<fit>/<prior>.npz, the run id to
#      results/subfield/RUN_ID:
#        gh run download <id> -p 'subfield-scores-*' -D tmp && cp -R tmp/*/* results/subfield/scores/
#   3. subfield_report (local, cheap): results/grammar/subfield.md/json:
#        snakemake --use-conda --cores 1 --rerun-triggers=mtime subfield \
#            --allowed-rules subfield_report subfield
import sys as _sf_sys

_sf_sys.path.insert(0, ROOT)
from hsr import subfield as _sf  # noqa: E402

SF = config["subfield"]
SF_DESIGN = "results/subfield/design.json.xz"
SF_REFS = {"blend": "results/grammar/blend.json", "holdout": "results/grammar/holdout.json",
           "temporal": "results/paper1/data/temporal.json"}
SF_CFG_D = {**SF, "variants": {p: config["hpyv"]["variants"][p] for p in SF["priors"] if p in config["hpyv"]["variants"]},
            "refs": SF_REFS}
SF_CFG = json.dumps(SF_CFG_D).replace("'", "")
SF_RUNS = sorted({r for w in SF["weightings"] for r in _sf.test_runs(SF, w).values()})


def _sf_fits():
    if not os.path.exists(os.path.join(ROOT, SF_DESIGN)):
        return {}
    import lzma
    with lzma.open(os.path.join(ROOT, SF_DESIGN), "rt") as fh:
        D = json.load(fh)
    return {f["id"]: f for f in _sf.real_fits(D, SF_CFG_D)}


SF_FITS = _sf_fits()
SF_SCORES = [_sf.score_path(f, p) for f in SF_FITS for p in SF["priors"]]
SF_CODE = ["hsr/subfield.py", "hsr/learncurve.py", "workflow/scripts/subfield_steps.py"]


rule subfield:
    input:
        "results/grammar/subfield.md",


rule subfield_design:
    """Labels, test pairs and tree codes of the subfield experiment (committed; the runners' input)."""
    input:
        lc="results/learncurve/design.json",
        inputs=expand("results/propprior/inputs/{run}.json.xz", run=SF_RUNS),
        meta=["hsr/data/sources/bio_catalogue.csv", "hsr/data/sources/rnls_packages.tsv",
              "hsr/data/sources/ecocurves_curves.csv"],
        code=SF_CODE,
    output:
        SF_DESIGN,
    params:
        cfg=lambda wc: SF_CFG,
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/subfield_steps.py design {input.lc} results/propprior/inputs "
        "hsr/data/sources {output} '{params.cfg}'"


def _sf_score_inputs(wc):
    f = SF_FITS.get(wc.fit)
    ext = [f"results/propprior/inputs/{f['run']}.json.xz"] if f and f["kind"] == "pool" else []
    return {"design": SF_DESIGN, "ext": ext}


rule subfield_score:
    """One prior trained on one fit's training list; raw log P of every scored form (GitHub Actions)."""
    input:
        unpack(_sf_score_inputs),
        code=SF_CODE + ["workflow/scripts/hpyv_calib.py"] + HPYV_CODE,
    output:
        "results/subfield/scores/{fit}/{prior}.npz",
    wildcard_constraints:
        prior="|".join(SF["priors"]),
    resources:
        mem_mb=lambda wc: SF["mem_mb"][wc.prior],
    params:
        cfg=lambda wc: SF_CFG,
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/subfield_steps.py score {input.design} results/propprior/inputs {output} "
        "{wildcards.fit} {wildcards.prior} '{params.cfg}'"


rule subfield_report:
    input:
        design=SF_DESIGN,
        scores=SF_SCORES,
        run_id="results/subfield/RUN_ID",
        refs=list(SF_REFS.values()),
        code=SF_CODE + ["workflow/scripts/subfield_report.py", "hsr/blend.py"],
    output:
        md="results/grammar/subfield.md",
        json="results/grammar/subfield.json",
    params:
        cfg=lambda wc: SF_CFG,
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/subfield_steps.py report {input.design} {output.md} "
        "{output.json} '{params.cfg}' {input.run_id} results/subfield/scores"

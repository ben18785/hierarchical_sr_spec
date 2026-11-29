# ========================================== learning curves (learncurve_*)
# Is the priors' performance on novel forms limited by the amount of training
# data? hsr.learncurve; config learncurve. Every tree prior (learncurve.priors)
# is retrained on nested subsamples of the models of every training source
# (fractions x reps) and on all but k sources (sources_axis), and scored on the
# hold-out sources, leave one source out and the temporal split.
#
# The design (support and the generalised forms of every model of every
# source, as support indices, with model years) is built locally and
# committed:
#
#     snakemake --use-conda --cores 1 --rerun-triggers=mtime results/learncurve/design.json \
#         --allowed-rules learncurve_design
#
# The fits run on GitHub Actions (.github/workflows/learncurve.yml; runners run
# only learncurve_trees and learncurve_score on the committed design), started
# by a push that changes .github/learncurve-trigger. Their artifacts are
# downloaded into results/learncurve/scores, the run id is committed as
# results/learncurve/RUN_ID, and the report is built locally:
#
#     gh run download <id> -p 'learncurve-scores-*' -D tmp && cp -R tmp/*/* results/learncurve/scores/
#     snakemake --use-conda --cores 1 --rerun-triggers=mtime learncurve \
#         --allowed-rules learncurve_report learncurve_plot learncurve
#
# After a corpus change (e.g. a canonicaliser fix), rebuild
# results/grammar/generalised.json and the design, commit it, push the trigger,
# and rebuild the report: every number follows from the design and the config.
import sys as _lc_sys

_lc_sys.path.insert(0, ROOT)
from hsr import learncurve as _lc  # noqa: E402

LC = config["learncurve"]
LC_CFG = json.dumps({**LC, "variants": {p: config["hpyv"]["variants"][p] for p in LC["priors"]
                                        if p in config["hpyv"]["variants"]}})
LC_FITS = _lc.enumerate_fits(LC)
LC_SCORES = [_lc.score_path(f["id"], p) for f in LC_FITS for p in LC["priors"]]
LC_CORPORA = (["hsr/data/corpus.json"] + [f"hsr/data/corpus_{n}.json" for n in _lc.SOURCE_ORDER if n != "biomodels"]
              + [f"hsr/data/corpus_{n}.json" for n in _lc.HOLDOUT_ORDER])


rule learncurve:
    input:
        "results/grammar/learncurve.md",
        "results/grammar/learncurve.pdf",


rule learncurve_design:
    """Support and the generalised forms (support indices) and years of every model of every source (committed)."""
    input:
        gen="results/grammar/generalised.json",
        dates="hsr/data/model_dates.json",
        corpora=LC_CORPORA,
        code=["hsr/learncurve.py", "hsr/temporal.py", "workflow/scripts/learncurve_steps.py"],
    output:
        "results/learncurve/design.json",
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/learncurve_steps.py design {input.gen} {input.dates} {output}"


rule learncurve_trees:
    """Tree coding of every support form of the design (as hpyv_trees)."""
    input:
        design="results/learncurve/design.json",
        code=["workflow/scripts/hpyv_trees.py", "hsr/treecode.py", "hsr/fnprior_tools.py"],
    output:
        "results/learncurve/trees.json",
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/hpyv_trees.py {output} {input.design}"


rule learncurve_score:
    """One prior trained on one fit's training list; raw log P of every distinct test form (GitHub Actions)."""
    input:
        design="results/learncurve/design.json",
        trees="results/learncurve/trees.json",
        code=["hsr/learncurve.py", "workflow/scripts/learncurve_steps.py", "hsr/pyp.py", "hsr/adaptor.py",
              "hsr/treecode.py", "hsr/treecheck.py", "hsr/fnprior_tools.py"],
    output:
        "results/learncurve/scores/{fit}/{prior}.npz",
    wildcard_constraints:
        prior="|".join(LC["priors"]),
    resources:
        mem_mb=lambda wc: LC["mem_mb"][wc.prior],
    params:
        cfg=LC_CFG,
    conda:
        "../envs/fnprior.yaml"
    shell:
        "python workflow/scripts/learncurve_steps.py score {input.design} {input.trees} {output} {wildcards.fit} "
        "{wildcards.prior} '{params.cfg}'"


rule learncurve_report:
    input:
        design="results/learncurve/design.json",
        scores=LC_SCORES,
        run_id="results/learncurve/RUN_ID",
        code=["hsr/learncurve.py", "workflow/scripts/learncurve_steps.py"],
    output:
        md="results/grammar/learncurve.md",
        json="results/grammar/learncurve.json",
    params:
        cfg=LC_CFG,
    conda:
        "../envs/hsr.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/learncurve_steps.py report {input.design} {output.md} "
        "{output.json} '{params.cfg}' {input.run_id} results/learncurve/scores"


rule learncurve_plot:
    input:
        json="results/grammar/learncurve.json",
        code="workflow/scripts/learncurve_steps.py",
    output:
        pdf="results/grammar/learncurve.pdf",
        png="results/grammar/learncurve.png",
    conda:
        "../envs/plot.yaml"
    shell:
        "PYTHONPATH={ROOT} python workflow/scripts/learncurve_steps.py plot {input.json} {output.pdf}"

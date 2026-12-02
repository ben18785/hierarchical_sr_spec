# Handoff: where paper-1 work stands (2026-12-01)

This file is for an agent picking up the work. It records state that is not obvious from the code.
Read `docs/paper1_outline.tex` (the paper plan, with current numbers in blue and to-dos in red) and
`docs/prior_models.tex` (a careful description of every prior) first.

## The project in one paragraph

`hsr` is a hierarchical symbolic regression package. The work is split into two papers. **Paper 1**
(current focus) is a learned prior over model forms for biology and ecology. It uses a corpus of model-form
pairs from 12 training sources, a family of proper priors over expression trees, and an evaluation on forms
the priors were not trained on. **Paper 2** is hierarchical SR that uses this prior as its base measure;
it is on hold until the paper-1 prior is chosen.

## Ground rules (from the user; still in force)

- **Branches.**
  - Work on feature branches only. Never commit to `prototype` (the default branch). Pushing feature
    branches is fine.
  - Main integration branch: `themes`. Merge feature branches into it once their tests pass.
  - The `canon` branch is the exception: **the user reviews it before any merge**.
- **Compute.**
  - Fits and benchmarks go on GitHub Actions, not the user's Mac.
  - Cheap local Snakemake report steps are OK at 1–2 cores. Four cores caused an out-of-memory failure, and
    the Mac ran low on memory again on 2026-11-26.
  - Don't restart a killed background job unless the user asks.
- **BioModels (EBI)** is blocked from GitHub runners. Raw BioModels data are fetched locally only, and the
  workflow has `--config biomodels_offline=true` for rebuilding from the cache.
- **Reproducibility.** Everything goes through the Snakemake workflow (`workflow/Snakefile`,
  `config/config.yaml`) with pinned envs. Every table in the paper should come from a Snakemake target.
- **Priors** must be well-defined and proper, not heuristics.
- **Scope:** stay within biological and ecological modelling.
- **External text:** no bare GitHub @mentions in GitHub text, and no personal details in external requests.

## How to run things locally

- **Python:** the main checkout's venv, `/Users/bcl206/Documents/GitHub/hierarchical_sr_spec/.venv/bin/`.
  It has `python`, `pytest` and `snakemake`. Run from a worktree with `PYTHONPATH=$PWD`.
- **Tests:** `pytest -q tests/`. On Actions, `.github/workflows/tests.yml` installs `.[test,fnprior,corpus]`.
  The full suite takes about 48 min there; it last passed on `themes` (run 45717082613).
- **Snakemake in a fresh worktree** wants to re-fetch every raw source.
  - Either link the raw caches into `results/corpora` from a worktree that has them, or use
    `--rerun-triggers mtime --allowed-rules ...` to run only the report steps.
  - The holdouts worktree (`.claude/worktrees/agent-a44c7f87e610b2445`) holds the rnls, ratelaws and ecocat2
    raw caches. Don't delete it until those caches are copied somewhere durable.

- **Merging an experiment branch re-fires its Actions workflow on both `paper1` and `themes` pushes**, because the merge changes the
  `.github/<name>-trigger` file. Cancel the duplicate run straight after pushing (`gh run list --branch themes`,
  then `gh run cancel <id>`); `learncurve` alone is about 137 CPU hours.

## Branch state

| branch | head | status |
|---|---|---|
| `themes` (= `paper1` = `canon-adopt`) | see `git log` | integrated: everything below, plus the `canon` canonicaliser (adopted 2026-12-01) with every downstream result rerun |
| `canon` | 8280189 | merged (via `canon-adopt`) |
| `prototype` | — | default branch; do not commit |

The worktrees under `.claude/worktrees/` (`holdouts`, `temporal`, `blend`, `lookalike`, `canon`, …) are
earlier agents' checkouts. Their branches are all merged into `themes`.

## Canon adoption (2026-12-01): every number below was rerun

The `canon` branch (deterministic, redundancy-free canonicalisation; corpora rewritten by a key map,
`results/grammar/canon_map.json`, `canon_changes.md`) was merged through branch `canon-adopt` and every downstream
result was rerun on GitHub Actions. The reports in `results/grammar/` are the post-canon numbers; where a bullet in
"Results so far" quotes a number, the report is authoritative.

- **ModelDB 125857**: its one key damaged by the old `_normalise_denominator` bug was re-reduced with the fixed
  canonicaliser (note in `canon_map.json` under `post_map_patches`).
- **New workflows.** `core.yml` (`.github/core-trigger`): the generalised map in 24 shards with per-key CPU limits
  (new rules `generalised_keys/_shard/generalised`, config `generalised`; status in
  `results/grammar/generalised_status.json`: 5,820 of 5,821 keys reduced, one BioModels curated key dropped after a
  generalise time-out), folds, every prior's scores on the 34 runs (24 LOSO, 2 hold-out, 2 mechanism hold-out, 6
  temporal) plus calibration, and the reports and committed inputs built from them (look-alike, learncurve and
  subfield designs, propprior inputs, mechprior `lit.json.gz`, `results/paper1/data`). `reports.yml`
  (`.github/reports-trigger`, last line `[core=ID lookalike=ID lookalike_c7=ID propprior=ID]`): look-alike,
  tempering, propprior and paper-1 tables/figures from those runs' artifacts. `equivtrees.yml` now takes the map
  and folds from a core run (`[core=ID]` in its trigger). The run directories are no longer needed locally: they
  are the `core-run-*` artifacts of the core run.
- **Workflow fix.** `mechprior.yml` jobs used to upload the committed fits alongside their own, so the merged
  artifact mixed stale and fresh fits (run 46439398367 is invalid); each job now removes the committed files first.
- **Runs (all on `canon-adopt`).** core 46403442553; equivtrees 46439680842; look-alike A 46439398082, B 46439519095;
  learncurve 46439398216; subfield 46439398128; propprior 46439398280; mechprior 46513913375; reports 46513537587.
- **Main changes.** Every learned prior gains about 0.8-0.9 nats on LOSO and 0.7-1.0 on the hold-outs; rankings are
  unchanged. Novel sets shrank (hold-out 52 -> 42 novel pairs, ratelaws none; temporal 2015 1,170 -> 1,017).
  Equivtrees: the leak falls (tree_ad3 9% -> 7%, hpy3_depth 23% -> 18%); under fix (ii) tree_ad3 now gains on the
  temporal split. Subfield: gains nearly unchanged, but the report's automatic verdict flipped to "does not help
  enough to matter" (its rule needs every LOSO gain > 0.25; fnprior_kn is 0.23). Look-alike: on seen truths the
  learned priors no longer beat `sym0` on P(true). Mechprior B: the B - Bref effect on literature tests is within about ±0.5 nats (LOSO +0.02, hold-out -0.03).
- **Stale:** `results/grammar/hpy_variants.md` (needs the seed and transfer runs, which have no Actions workflow).

## Results so far (all in `results/grammar/`)

Scores are raw log P per test model-form pair, in nats. They are not renormalised.

- **Hold-out sources** (`holdout.md`): curated catalogues never trained on.
  - The sources are rnls (110 pairs, 14 novel), ratelaws (344, 1) and ecocat2 (89, 32).
  - Adaptors score −6.3, `hpy3_depth` −7.0, `fnprior` −7.9 and `sym0` −15.2. The PCFGs don't beat `sym0`.
  - **Gap between seen and novel forms**, about 17 nats for `fnprior`: roughly 10 from size, 2 from rarer
    symbols and 4–5 from structure. The structural part is about 13 nats for the adaptors.
  - Gain over `sym0` is +7.2 on seen forms and +7.6 on novel ones.
- **Temporal split** (`temporal.md`): cutoffs 2010, 2015 and 2020, each with equal and pooled weighting.
  - `tree_ad3` is best on all and on novel pairs in all 6 settings.
  - ModelDB makes up 65–80% of the test pairs. The ranking holds without ModelDB.
  - "525 of 944 novel 2010 forms are redundant" is **probably inflated** by false positives in the
    redundancy test (see the canon notes below).
- **Blend** (`blend.md`): `w·P_adaptor + (1−w)·P_context`, with w chosen by leave-one-source-out.
  - w comes out at about 0.72–0.84 and is stable.
  - It gains 0.4–1.2 nats on novel forms and costs 0.05–0.1 nats on seen forms.
- **Mechanism-derived forms** (`mechanism_forms.md`, `mechanisms.md`): random enzyme (King–Altman),
  compartment (time courses) and temperature (Arrhenius/Eyring) mechanisms.
  - Training already covers 93%, 86% and 29% of mechanisms respectively. The novel forms are the complex
    ones.
  - Log P per mechanism for enzyme / compartment / temperature: `hpy3_depth` −6.2 / −5.6 / −19.9,
    `tree_ad3` −6.0 / −5.5 / −27.6, `sym0` −17.9 / −14.3 / −35.3.
- **Look-alike test** (`lookalike.md`): evidence fits ran on Actions (run 45719012957,
  `.github/workflows/lookalike.yml`).
  - The design has 49 true forms and 588 datasets, with about 5,100 candidates per dataset.
  - The truth is within 5 nats of the best evidence on 43% of datasets.
  - **Seen truths:** the learned priors raise P(true) from 0.03 (flat prior) to 0.13 (`hpy3_depth`), and the
    truth's mean rank goes from 53 to 6.4.
  - **Novel truths:** the priors make things worse, with P(true) at 0.03 against 0.06 flat. Hold-out novel
    forms get almost zero.
  - The adaptors are no better than `hpy2`/`fnprior` here.
  - **Follow-ups on branch `lookalike2`** (`lookalike.md`, `lookalike_tempering.md`; both cover both designs
    and both weightings):
    - **Design B** (`lookalike_c7`: up to 7 constants and 25 nodes; 5,792 candidates, 73 true forms including all
      41 eligible mechanism forms, 876 datasets; Actions run 45902288688, 7.6 CPU h). Seen truths: P(true)
      0.04 flat → 0.17 `hpy3_depth`. Novel truths: 0.017 flat → 0.007. Same picture as design A, sharper.
    - **Pooled weighting** changes little: within ±0.01 in P(true) for the tree priors; the PCFGs gain slightly.
    - **Tempering** P^τ/Z: leave-one-truth-form-out picks τ ≈ 0.1–0.2 for the tree priors (0–0.1 for the
      PCFGs). Seen truths alone prefer τ ≈ 0.4–0.5; novel truths prefer τ ≈ 0–0.1. Mean log P(true) is
      dominated by datasets where the truth fits badly, so the chosen τ is small.
  - **Caveats:**
    - With so many candidates, a wrong form usually fits best by chance.
    - The evidence is a Laplace approximation only; the true-form fit fails on 6% (A) / 11% (B) of datasets.
    - The truth's posterior rank (median) is in the tens to hundreds, so the absolute numbers are small.
  - The Actions workflow is started by a push that changes `.github/lookalike-trigger`; a last line with
    `[design=c7]` runs design B instead of the base design.
    `gh workflow run` doesn't work because the workflow isn't on `prototype`, and merging it there needs
    the user's OK.

- **Property-tilted prior** (`propprior.md`, branch `propprior`, merged; Actions run 46198190567):
  P_beta(T) = P_tree(T) exp(beta . phi(T)) / Z(beta). phi is 10 semantic properties (positive, monotone,
  saturating, limits at 0 and infinity, ...), each the fraction of 64 constant draws for which it holds.
  Model "signed" adds the same 10 with random-sign constants. beta is fitted by LOSO; Z is estimated by Monte Carlo.
  - **The tilt barely helps.** On honest LOSO the gain is -0.15 to +0.28 nats per pair. It helps only `fnprior_kn`
    (the signed model gains +0.16 equal, +0.28 pooled). `tree_ad3` and `hpy3_depth` lose about 0.1 nats.
  - Hold-out, mechanism and temporal gains are mostly -0.3 to +0.4 nats. The exception is `fnprior_kn` on
    enzyme and compartment mechanisms, which gains +0.6 to +0.7.
  - The novel-form penalty is unchanged.
  - Look-alike P(true) moves by at most 0.006.
  - Reading: the tree priors already carry the semantic regularities. This is a negative result worth one paragraph.
  - Retrained base priors match the committed scores exactly. 158 sin forms have phi that differ by at most 3 of 64
    draws between runner CPUs (libm at x = 1e16); this is tolerated and reported.

- **Learning curves** (`learncurve.md/.pdf`, branch `learncurve`, merged; Actions run 46197264410, 1,530 fits):
  each prior was retrained on 10–100% of every source and on 2–12 sources.
  - **Novel forms:** no curve has flattened. The last doubling of the data gains 0.4–1 nat per pair (2 for
    `hpy3_depth` on the hold-out sources). That is about the spread between priors, but small next to the
    roughly 17-nat gap between seen and novel forms.
  - **Seen forms:** flat for `fnprior_kn` and `hpy2`. Still rising, by 0.3–0.6 nats per doubling, for the adaptors.
  - **Number of sources:** most of the novel-form gain comes from 2 → 6 sources; 8 → 12 is nearly level.
  - The 100% fits reproduce `holdout.md` exactly.

- **Mechanism-derived prior component** (branch `mechprior`, `mechprior.md/json`; Actions run 46212658788):
  P_λ = (1−λ) P_lit + λ P_mech, P_mech trained on 20,000 random mechanisms per class (enzyme, compartment,
  temperature and the new foraging class: functional responses from a forager's time budget).
  - **Variant A** (hpy2 / hpy3_depth on the mechanism forms only): LOSO picks λ ≈ 0.02–0.17. Gains are small
    (LOSO +0.02 to +0.17 nats) and come from seen forms and LOSO-novel forms; hold-out and temporal novel forms lose
    about log(1−λ), because their novel forms are not mechanism-like. The mechanism-class tests gain a lot (+0.7 to
    +16 nats at λ = 0.1; temperature most), but they are circular.
  - **Variant B** (hpy2_src with the mechanisms as a 13th source): the mixture gains (LOSO +0.4, hold-out novel
    +2.5) are the same with the reference refit Bref (no mechanism source), so they come from mixing in a second
    literature prior. B − Bref is small on the literature tests and +0.2 to +9 nats on the mechanism tests.
  - **Foraging class**: 28 forms in the base setting, 10 of them seen; covers none of ecocat2's 32 novel forms.
  - **Sensitivity** (settings `small`, `probs`): λ and the curves barely move.
  - **Sampler order effect:** the HPY Gibbs samplers depend on the order of the training list by about 1 nat per pair
    at 20 sweeps (see `workflow/notes/mechprior.md`). Worth checking before relying on small differences.

- **Equivalent trees** (`equivtrees.md`, branch `equivtrees`; Actions run 46230076382). The tree priors
  give probability to trees, but each form is scored by one code tree.
  - **Leak:** mass on trees that have a form but are not its canonical tree. It is 9% for `tree_ad3`, 22% for
    `hpy3_depth`, 30% for `hpy2`/`fnprior_kn` and 59% for `sym0` (plus 59% of `sym0`'s mass on constants).
  - **Cost to a test form with a canonical code:** 0.1-0.9 nats (seen) and 0.7-2.1 nats (novel). These are
    lower bounds and grow with size.
  - **Non-canonical test codes:** 26% of hold-out and 39% of temporal codes are not canonical (shared
    constants, unreduced keys). They cost 4-20 nats and account for half of the novel pairs. The `canon`
    branch matters here.
  - **Fixes:**
    - The form-level prior (i) gains +1-2 nats overall and +5-9 nats on novel pairs, and shrinks the
      seen/novel gap by 3-9 nats.
    - Conditioning on canonical trees (ii) gets most of that on the hold-outs, cheaply.
    - Local constraints (iii) do not help.
    - Rankings are unchanged.

- **Subfield-conditioned prior** (`subfield.md/json`, branch `subfield`, merged; Actions run 46246486791):
  P(T | f) = w P_f + (1−w) P_pooled, where f is one of five subfields: biochemistry, systems, pharmacology,
  ecology, thermal. Labels and justifications are in config `subfield.labels`. w is chosen by LOSO and is about
  0.42–0.49.
  - **It helps.** Gains in nats per pair:

    | test | all | novel |
    |---|---|---|
    | honest LOSO | +0.28 to +0.41 | +0.44 to +0.94 |
    | hold-out sources | +0.23 to +0.39 | up to +1.5 for `tree_ad3` |
    | temporal 2015 (pairs pooled) | +0.48 to +0.77 | |

  - **The gain comes from the label.** With wrong labels and w re-chosen, the LOSO gain falls to +0.02 to +0.10.
    The shuffled-order replicate (seed 1) changes the LOSO gains by 0.02 or less. The P_pooled refits reproduce
    the committed scores exactly.
  - **The subfield-only prior (w = 1) is worse** by 1–2 nats, and per-subfield w_f is no better than a shared w.
  - **Caveat on properness.** Some subfield-only `fnprior_kn` fits on tiny training sets have P(finite) of 0.994,
    and their next-node probabilities miss summing to 1 by up to 0.04. `tree_ad3` P_f reaches P(finite) 0.998.
    `hpy3_depth` and `hpy2` are proper to 1e-15 and show the same gain. fnprior's small-data properness needs a fix.
  - **Small-data subfields:** in LOSO, leaving out sabiork, thermal or nlmixr2lib leaves P_f almost untrained.
    The hold-out sources cover only biochemistry, ecology and pharmacology, and temporal is about 95% systems
    (modeldb).

- **Prior wash-out** (`washout.md/json/pdf/png`, branch `washout` off `canon-adopt`; fits in Actions run
  46654198519, 16 CPU h; report rebuilt by report-only runs with `[reuse=46654198519]` in
  `.github/washout-trigger`). How many observations until data overrule the prior?
  - **Design:** 40 real corpus forms in tree_ad3 quantile bands of the 687 eligible: low (bottom 20%, 9 of 18 novel),
    mid (40–60%) and high (top 20%). Noise 0.02 / 0.1 / 0.3, with 3 replicates. Nested data, n = 5 … 500. The candidate
    set is look-alike design A (5,134 forms) with Laplace evidence. All candidates are fitted at n ≤ 50; at n ≥ 100
    only the screened ones are (the cap of 1,000 per form was binding).
  - **Main metric (pairwise):** the truth against its conventional look-alike. That is tree_ad3's favourite among
    the candidates within 2 nats of the truth's evidence at n = 10, which is adversarial to the learned prior.
    n_pair is the n from which the truth's posterior odds against it stay > 1.
    - The evidence gap grows to about 1.5 nats by n = 20, 9 by n = 50, 20 by n = 100 and 110 by n = 500.
    - Low-prior truths (tree_ad3 log-odds about 11 against them): median n_pair is 58 under tree_ad3, against 53
      for sym0 and 13 flat. The cost against sym0 is +3 observations (log2 ratio 0.11). The truth beats the
      look-alike by n = 500 in 84% (tree_ad3), 87% (sym0) and 95% (flat) of trajectories.
    - High-prior truths: 19 (tree_ad3), 31 (sym0), 12 (flat), so the prior saves about 6 observations against sym0.
    - About 0.1 log2 units of n per nat of prior log-odds.
    - Tempering at tau = 0.5 roughly halves the extra cost for low-prior truths (n_pair 34).
  - **Whole candidate set:** the truth rarely gets P > 0.5 by n = 500, even under a flat prior (15%), because
    nested look-alikes lose only an Occam factor. P(true) at n ≥ 100 is an upper bound because of the screen cap.
- **Data-adjudicated test** (`datatest.md/json`, branch `datatest` off `canon-adopt`; Actions runs 46672586130 (fits,
  50.3 CPU h) and 46705855139 (units filter and report, 4.3 CPU h); `.github/workflows/datatest.yml`,
  `workflow/rules/datatest.smk`, `config/datatest.yaml`, `hsr/datatest.py`). Reviewer critique: the prior learns
  what people publish, not what describes data.
  - 233 raw x-y datasets (13 families: FoRAGE, R datasets Indometh/Theoph/Orange/Loblolly/CO2/DNase/Puromycin,
    rTPC, drc, growthrates, nlsMicrobio, sars, nlraa), committed in `hsr/data/datatest/` with a manifest
    (CRAN tarballs sha256-pinned, licences).
  - Candidates without the literature: PySR (no prior) hall-of-fame forms and sym0 samples, plus the published forms;
    units filter (scale-invariant forms only; without it `x1`, `sqrt(x1)` win 86% of datasets through the RMS
    scaling). Priors retrained with the analysing sources left out (L1) and with the whole subfield left out (L2).
  - **Result (L1):** the learned priors beat sym0 (log BF vs flat −2.0 to −2.3 vs −4.2) but lose to a flat prior
    over the candidate set and to the most-published baseline (−0.6). K* is novel to the training set in 68% of
    datasets and gets log P ≈ −25 (seen K*: ≈ −5, as good as flat). Same with the published forms only (−0.9 to
    −1.1 vs 0) and with them removed. Calibration: forms with mass > 0.01 are chosen 5-10x less often than the
    prior says (`c0*x1`, `c0*x1**2`, `c0*x1**3`, power laws); data mass sits on forms with mass < 1e-6.
  - SR benchmark: the learned priors improve BMA held-out density over sym0 (+0.2 to +0.5 nats per point) but a
    flat prior does better still (+0.4 to +0.75); MAP choices are about even.
  - Caveat: the adjudication sets contain PySR forms fitted to all points of the same data (selection bias toward
    them in evidence and CV); Laplace evidence only.
  - **Robustness variants** (report run 46747185908 on the same artifacts; subfield-only fits 0.14 CPU h in run
    46743038511): tempering P^tau with tau pre-specified from the look-alike report (0.15-0.2) brings the learned priors
    to -0.25 to -0.41 log BF vs flat (L1) and makes them beat pub by +0.2 to +0.35, but not flat; leave-one-family-out
    picks tau = 0 (= flat) for every family for hpy2/hpy3_depth/fnprior_kn and 0-0.05 for the adaptors. The
    subfield-conditioned prior (shared w 0.40-0.47) changes little (-2.1 to -2.4 vs flat). A LOFO mixture with flat
    (w 0.1-0.3) reaches 0.00 to +0.01 (L1) and +0.03/+0.04 (L2). SR benchmark: all tempered/mixed variants are within
    0.03 nats per point of flat (BMA).

## Open work, in rough priority order

1. **`canon` is adopted** (see the section above). Known gaps left in the canonicaliser: sign-flipped Hill forms and
   `c0/(c1 + x1) + c2` vs `(c0 + c1*x1)/(c2 + x1)` are not merged; fixing a scaling constant at 1 assumes it is positive.
2. **Look-alike follow-ups:** pooled weighting, the larger cap and tempering are done (branch `lookalike2`).
   Left: a more accurate evidence than Laplace; deciding whether a tempered prior (τ from LOTO) is used in
   paper 1.
3. **Prior sensitivity:** tempering is in `lookalike_tempering.md`; other sensitivity checks are still open.
4. **Paper-1 outline:** fill the red `\todo{}` items in `docs/paper1_outline.tex` from the reports above.
   Generate the tables with Snakemake targets rather than typing them. The user will need to create a new
   Overleaf project for paper 1; the old Overleaf clone at `~/Documents/GitHub/hierarchical_sr_overleaf`
   is the general write-up.
5. **After the paper-1 prior is chosen:** retrain the fixed priors on the 12 sources and rerun the paper-2
   grids on Actions.

## Main Snakemake targets

`paper1` (every paper-1 table and figure, in `results/paper1`; see its README), `holdout`, `temporal`, `blend`, `mechanisms`, `mechprior` (report only; fits from Actions, `.github/workflows/mechprior.yml`), `lookalike` (report only; the fits come from Actions
artifacts) and `canon_changes` (on `canon` only). Config sections with matching names are in
`config/config.yaml`.

# Mechanism-derived prior component

P_lambda(f) = (1 - lambda) P_lit(f) + lambda P_mech(f) (hsr.mechprior, hsr.blend). P_lit and P_mech are proper distributions over the one space of coded trees, so every P_lambda is proper (P(finite tree) of every P_mech fit below). Scores are raw log P per model-form pair (nats), as in holdout.md, temporal.md and blend.md; seen / novel: the form occurs / does not occur in the training data of the literature run.

* **P_lit**: hpy3_depth, fnprior_kn, tree_ad3, the fits of the existing runs (LOSO, hold-out, temporal; read from results/mechprior/lit.json.gz) and, for the mechanism-class tests, refits on every training source (fits lit_mechtest_<weighting>).
* **P_mech, variant A** (`A:<variant>@<setting>`): hpy2 and hpy3_depth (config hpyv) trained on the mechanism forms alone, every class with equal weight (each class's mechanisms replicated to the size of the largest class). Main setting `base`; `A:hpy3_depth@base` is the default in the tables below.
* **P_mech, variant B** (`B`): hpy2_src trained jointly on the run's literature sources and one more source, the class-pooled mechanism forms of setting `base` scaled to the size of the run's largest training source (after weighting). Refit for every run, with a reference refit `Bref` (hpy2_src without the mechanism source, the same training list). `Bref` is also mixed with P_lit as a control: a mixture of two literature priors gains on novel forms by itself (blend.md), so the effect of the mechanism source is B against Bref.
* **Mechanism classes**: enzyme (King-Altman), compartment (linear compartments), temperature (Arrhenius/Eyring) and foraging (functional responses from a forager's time budget; new here). See hsr/mechanisms.py for the generators and config mechprior.settings for every setting.
* **lambda by LOSO**: maximises the mean over the 12 left-out sources of the mean log P_lambda per pair (hsr.blend.w_grid; jackknife over sources in brackets). Every other number is at a fixed lambda of the grid or at the LOSO lambda, never tuned on the test set.
* **Mechanism-class tests are circular**: P_mech is trained on mechanisms. `heldout` uses generator settings that no training setting uses (larger mechanisms, other probabilities); `base0` is the training generator itself (setting `base` with other seeds; the committed corpora hsr/data/corpus_mech_<class>.json for the three old classes) and is fully circular. Neither is evidence of generalisation to the literature.
* GitHub Actions run 46212658788 (.github/workflows/mechprior.yml). Built by `snakemake --cores 1 mechprior` (rules in workflow/rules/mechprior.smk).

## Lambda chosen by LOSO

LOSO objective at lambda = 0 (P_lit alone) and at the chosen lambda; the gain is what the selection objective itself gains.

| weighting | P_lit | P_mech | LOSO lambda (jackknife) | LOSO at 0 | LOSO at lambda | gain | best on grid |
|---|---|---|---|---|---|---|---|
| equal | hpy3_depth | A:hpy2@base | 0.0431 (0.0339 - 0.0474) | -9.25 | -9.14 | +0.105 | 0.03 |
| equal | hpy3_depth | A:hpy3_depth@base | 0.0400 (0.0219 - 0.0522) | -9.25 | -9.22 | +0.024 | 0.03 |
| equal | hpy3_depth | B | 0.2405 (0.1900 - 0.2700) | -9.25 | -8.80 | +0.450 | 0.3 |
| equal | hpy3_depth | Bref | 0.2150 (0.1650 - 0.2405) | -9.25 | -8.79 | +0.453 | 0.3 |
| equal | fnprior_kn | A:hpy2@base | 0.0350 (0.0230 - 0.0431) | -9.66 | -9.63 | +0.033 | 0.03 |
| equal | fnprior_kn | A:hpy3_depth@base | 0.1550 (0.1043 - 0.1750) | -9.66 | -9.50 | +0.168 | 0.1 |
| equal | fnprior_kn | B | 0.3318 (0.2142 - 0.4050) | -9.66 | -9.59 | +0.078 | 0.3 |
| equal | fnprior_kn | Bref | 0.2600 (0.2059 - 0.3650) | -9.66 | -9.60 | +0.059 | 0.3 |
| equal | tree_ad3 | A:hpy2@base | 0.0522 (0.0411 - 0.0573) | -8.51 | -8.39 | +0.115 | 0.03 |
| equal | tree_ad3 | A:hpy3_depth@base | 0.0171 (0.0078 - 0.0208) | -8.51 | -8.49 | +0.022 | 0.01 |
| equal | tree_ad3 | B | 0.2650 (0.2142 - 0.2950) | -8.51 | -8.01 | +0.493 | 0.3 |
| equal | tree_ad3 | Bref | 0.2550 (0.2000 - 0.2750) | -8.51 | -8.01 | +0.492 | 0.3 |
| pooled | hpy3_depth | A:hpy2@base | 0.0600 (0.0522 - 0.0630) | -9.39 | -9.28 | +0.104 | 0.03 |
| pooled | hpy3_depth | A:hpy3_depth@base | 0.0660 (0.0356 - 0.0794) | -9.39 | -9.33 | +0.053 | 0.1 |
| pooled | hpy3_depth | B | 0.2950 (0.2400 - 0.3150) | -9.39 | -9.00 | +0.385 | 0.3 |
| pooled | hpy3_depth | Bref | 0.2350 (0.1750 - 0.2600) | -9.39 | -9.04 | +0.348 | 0.3 |
| pooled | fnprior_kn | A:hpy2@base | 0.1091 (0.0474 - 0.1300) | -10.14 | -10.06 | +0.088 | 0.1 |
| pooled | fnprior_kn | A:hpy3_depth@base | 0.1750 (0.1141 - 0.1900) | -10.14 | -9.89 | +0.254 | 0.1 |
| pooled | fnprior_kn | B | 0.7311 (0.6750 - 0.7850) | -10.14 | -9.69 | +0.459 | 0.5 |
| pooled | fnprior_kn | Bref | 0.5800 (0.5374 - 0.6300) | -10.14 | -9.79 | +0.360 | 0.5 |
| pooled | tree_ad3 | A:hpy2@base | 0.0547 (0.0497 - 0.0600) | -8.36 | -8.26 | +0.096 | 0.03 |
| pooled | tree_ad3 | A:hpy3_depth@base | 0.0293 (0.0163 - 0.0356) | -8.36 | -8.33 | +0.028 | 0.03 |
| pooled | tree_ad3 | B | 0.2200 (0.1700 - 0.2350) | -8.36 | -8.02 | +0.336 | 0.3 |
| pooled | tree_ad3 | Bref | 0.2000 (0.1550 - 0.2227) | -8.36 | -8.05 | +0.312 | 0.3 |

## Lambda curves, equal weighting, P_mech = A:hpy3_depth@base

Mean log P_lambda per pair: the lambda = 0 column is P_lit alone; the others are differences from it (positive: the mechanism component helps). Mechanism-class rows are circular (see above).

### P_lit = hpy3_depth (LOSO lambda 0.0400)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -9.25 | +0.02 | +0.02 | +0.01 | -0.09 | -0.29 | +0.02 |
| LOSO seen pairs | -5.61 | +0.01 | +0.01 | +0.01 | -0.08 | -0.26 |  |
| LOSO novel pairs | -24.03 | +0.07 | +0.10 | +0.10 | -0.07 | -0.35 |  |
| hold-out all all | -7.04 | +0.01 | +0.02 | +0.03 | -0.01 | -0.14 | +0.02 |
| hold-out all seen | -5.19 | +0.01 | +0.02 | +0.04 | +0.02 | -0.08 | +0.03 |
| hold-out all novel | -24.52 | -0.01 | -0.02 | -0.08 | -0.31 | -0.63 | -0.03 |
| hold-out rnls all | -7.29 | +0.04 | +0.05 | +0.06 | -0.05 | -0.26 | +0.06 |
| hold-out rnls seen | -5.67 | +0.04 | +0.06 | +0.07 | -0.03 | -0.22 | +0.07 |
| hold-out rnls novel | -18.33 | +0.00 | +0.01 | -0.02 | -0.19 | -0.47 | +0.01 |
| hold-out ratelaws all | -5.06 | +0.00 | +0.01 | +0.04 | +0.05 | -0.02 | +0.02 |
| hold-out ratelaws seen | -4.95 | +0.00 | +0.01 | +0.04 | +0.05 | -0.02 | +0.02 |
| hold-out ratelaws novel | -17.46 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.04 |
| hold-out ecocat2 all | -14.38 | -0.00 | -0.01 | -0.04 | -0.19 | -0.43 | -0.01 |
| hold-out ecocat2 seen | -5.82 | +0.00 | +0.01 | +0.01 | -0.08 | -0.26 | +0.01 |
| hold-out ecocat2 novel | -27.60 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.04 |
| temporal 2010 all | -12.27 | -0.00 | -0.01 | -0.05 | -0.22 | -0.47 | -0.02 |
| temporal 2010 seen | -9.52 | -0.00 | -0.01 | -0.05 | -0.20 | -0.44 | -0.01 |
| temporal 2010 novel | -34.93 | -0.00 | -0.02 | -0.09 | -0.34 | -0.67 | -0.03 |
| temporal 2015 all | -12.99 | -0.00 | -0.01 | -0.06 | -0.24 | -0.50 | -0.02 |
| temporal 2015 seen | -10.89 | -0.00 | -0.01 | -0.06 | -0.23 | -0.49 | -0.02 |
| temporal 2015 novel | -37.93 | -0.00 | -0.02 | -0.09 | -0.33 | -0.66 | -0.03 |
| temporal 2020 all | -13.54 | -0.00 | -0.02 | -0.07 | -0.26 | -0.54 | -0.02 |
| temporal 2020 seen | -12.32 | -0.00 | -0.02 | -0.07 | -0.26 | -0.53 | -0.02 |
| temporal 2020 novel | -38.04 | -0.01 | -0.02 | -0.10 | -0.34 | -0.67 | -0.03 |
| mechanisms heldout:enzyme all (circular) | -7.53 | +0.35 | +0.70 | +1.24 | +1.89 | +2.24 | +0.81 |
| mechanisms heldout:enzyme novel (circular) | -15.34 | +0.34 | +0.77 | +1.53 | +2.41 | +2.86 | +0.92 |
| mechanisms heldout:compartment all (circular) | -5.99 | +0.24 | +0.41 | +0.74 | +1.21 | +1.48 | +0.48 |
| mechanisms heldout:compartment novel (circular) | -12.74 | +1.15 | +1.69 | +2.43 | +3.22 | +3.61 | +1.85 |
| mechanisms heldout:temperature all (circular) | -22.14 | +13.76 | +14.70 | +15.80 | +16.85 | +17.35 | +14.96 |
| mechanisms heldout:temperature novel (circular) | -25.62 | +16.86 | +17.89 | +19.05 | +20.14 | +20.65 | +18.17 |
| mechanisms heldout:foraging all (circular) | -9.59 | +0.65 | +0.90 | +1.25 | +1.67 | +1.91 | +0.97 |
| mechanisms heldout:foraging novel (circular) | -26.84 | +2.54 | +3.30 | +4.30 | +5.32 | +5.81 | +3.53 |
| mechanisms base0:enzyme all (circular) | -6.16 | +0.32 | +0.62 | +1.10 | +1.67 | +1.99 | +0.72 |
| mechanisms base0:enzyme novel (circular) | -14.73 | +0.34 | +0.77 | +1.55 | +2.47 | +2.93 | +0.93 |
| mechanisms base0:compartment all (circular) | -5.62 | +0.17 | +0.34 | +0.68 | +1.18 | +1.47 | +0.41 |
| mechanisms base0:compartment novel (circular) | -11.29 | +0.80 | +1.27 | +1.97 | +2.74 | +3.10 | +1.42 |
| mechanisms base0:temperature all (circular) | -19.90 | +11.72 | +12.66 | +13.75 | +14.80 | +15.29 | +12.91 |
| mechanisms base0:temperature novel (circular) | -24.35 | +15.74 | +16.78 | +17.94 | +19.02 | +19.53 | +17.05 |
| mechanisms base0:foraging all (circular) | -6.61 | +0.49 | +0.64 | +0.88 | +1.21 | +1.41 | +0.69 |
| mechanisms base0:foraging novel (circular) | -23.19 | +3.44 | +4.19 | +5.15 | +6.15 | +6.64 | +4.40 |

### P_lit = fnprior_kn (LOSO lambda 0.1550)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -9.66 | +0.07 | +0.11 | +0.16 | +0.13 | -0.03 | +0.17 |
| LOSO seen pairs | -6.58 | +0.06 | +0.10 | +0.17 | +0.17 | +0.04 |  |
| LOSO novel pairs | -23.42 | +0.23 | +0.27 | +0.27 | +0.10 | -0.18 |  |
| hold-out all all | -7.91 | +0.06 | +0.11 | +0.21 | +0.29 | +0.22 | +0.25 |
| hold-out all seen | -6.29 | +0.06 | +0.12 | +0.24 | +0.36 | +0.32 | +0.30 |
| hold-out all novel | -23.14 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.17 |
| hold-out rnls all | -8.63 | +0.15 | +0.21 | +0.27 | +0.24 | +0.08 | +0.28 |
| hold-out rnls seen | -7.17 | +0.18 | +0.24 | +0.33 | +0.33 | +0.19 | +0.35 |
| hold-out rnls novel | -18.67 | -0.01 | -0.03 | -0.10 | -0.35 | -0.68 | -0.17 |
| hold-out ratelaws all | -5.99 | +0.03 | +0.09 | +0.22 | +0.38 | +0.38 | +0.29 |
| hold-out ratelaws seen | -5.88 | +0.03 | +0.09 | +0.22 | +0.39 | +0.39 | +0.29 |
| hold-out ratelaws novel | -17.90 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.17 |
| hold-out ecocat2 all | -14.42 | +0.03 | +0.06 | +0.08 | -0.00 | -0.21 | +0.07 |
| hold-out ecocat2 seen | -7.33 | +0.05 | +0.11 | +0.20 | +0.22 | +0.10 | +0.23 |
| hold-out ecocat2 novel | -25.37 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.17 |
| temporal 2010 all | -14.65 | +0.02 | +0.02 | +0.01 | -0.11 | -0.33 | -0.01 |
| temporal 2010 seen | -11.84 | +0.02 | +0.03 | +0.03 | -0.08 | -0.29 | +0.01 |
| temporal 2010 novel | -37.91 | +0.00 | -0.01 | -0.08 | -0.32 | -0.65 | -0.14 |
| temporal 2015 all | -15.74 | +0.01 | +0.02 | +0.00 | -0.14 | -0.38 | -0.03 |
| temporal 2015 seen | -13.53 | +0.01 | +0.02 | +0.01 | -0.12 | -0.36 | -0.02 |
| temporal 2015 novel | -41.91 | +0.02 | +0.00 | -0.06 | -0.30 | -0.63 | -0.12 |
| temporal 2020 all | -16.60 | +0.01 | +0.01 | -0.02 | -0.19 | -0.45 | -0.06 |
| temporal 2020 seen | -15.37 | +0.01 | +0.01 | -0.02 | -0.18 | -0.44 | -0.06 |
| temporal 2020 novel | -41.31 | +0.02 | +0.01 | -0.06 | -0.30 | -0.63 | -0.12 |
| mechanisms heldout:enzyme all (circular) | -8.80 | +0.90 | +1.41 | +2.15 | +2.98 | +3.41 | +2.46 |
| mechanisms heldout:enzyme novel (circular) | -16.44 | +0.76 | +1.42 | +2.40 | +3.42 | +3.91 | +2.79 |
| mechanisms heldout:compartment all (circular) | -7.36 | +0.71 | +1.08 | +1.64 | +2.32 | +2.70 | +1.89 |
| mechanisms heldout:compartment novel (circular) | -14.86 | +2.49 | +3.29 | +4.25 | +5.17 | +5.59 | +4.61 |
| mechanisms heldout:temperature all (circular) | -26.21 | +17.60 | +18.64 | +19.81 | +20.90 | +21.41 | +20.25 |
| mechanisms heldout:temperature novel (circular) | -29.70 | +20.82 | +21.92 | +23.12 | +24.22 | +24.73 | +23.56 |
| mechanisms heldout:foraging all (circular) | -10.51 | +0.71 | +1.07 | +1.63 | +2.32 | +2.68 | +1.89 |
| mechanisms heldout:foraging novel (circular) | -26.68 | +2.16 | +3.01 | +4.09 | +5.15 | +5.65 | +4.51 |
| mechanisms base0:enzyme all (circular) | -7.47 | +0.82 | +1.28 | +1.96 | +2.76 | +3.19 | +2.26 |
| mechanisms base0:enzyme novel (circular) | -15.86 | +0.82 | +1.51 | +2.50 | +3.53 | +4.03 | +2.90 |
| mechanisms base0:compartment all (circular) | -7.10 | +0.79 | +1.18 | +1.75 | +2.45 | +2.83 | +2.01 |
| mechanisms base0:compartment novel (circular) | -14.49 | +2.93 | +3.79 | +4.79 | +5.71 | +6.13 | +5.16 |
| mechanisms base0:temperature all (circular) | -24.96 | +16.55 | +17.58 | +18.75 | +19.84 | +20.35 | +19.19 |
| mechanisms base0:temperature novel (circular) | -29.56 | +20.83 | +21.92 | +23.13 | +24.22 | +24.73 | +23.56 |
| mechanisms base0:foraging all (circular) | -7.81 | +0.60 | +0.90 | +1.40 | +2.06 | +2.42 | +1.64 |
| mechanisms base0:foraging novel (circular) | -23.50 | +3.16 | +4.17 | +5.34 | +6.43 | +6.94 | +5.77 |

### P_lit = tree_ad3 (LOSO lambda 0.0171)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -8.51 | +0.02 | +0.02 | -0.00 | -0.13 | -0.35 | +0.02 |
| LOSO seen pairs | -4.65 | +0.00 | -0.00 | -0.02 | -0.14 | -0.34 |  |
| LOSO novel pairs | -23.99 | +0.11 | +0.14 | +0.14 | -0.01 | -0.28 |  |
| hold-out all all | -6.31 | -0.00 | -0.01 | -0.03 | -0.14 | -0.31 | -0.00 |
| hold-out all seen | -4.23 | -0.00 | -0.00 | -0.02 | -0.12 | -0.27 | -0.00 |
| hold-out all novel | -25.96 | -0.01 | -0.03 | -0.10 | -0.33 | -0.64 | -0.02 |
| hold-out rnls all | -6.89 | +0.00 | +0.00 | -0.02 | -0.14 | -0.35 | +0.00 |
| hold-out rnls seen | -4.90 | +0.00 | +0.00 | -0.01 | -0.13 | -0.33 | +0.00 |
| hold-out rnls novel | -20.55 | -0.01 | -0.02 | -0.07 | -0.25 | -0.51 | -0.01 |
| hold-out ratelaws all | -4.03 | -0.00 | -0.01 | -0.03 | -0.12 | -0.26 | -0.00 |
| hold-out ratelaws seen | -3.87 | -0.00 | -0.01 | -0.03 | -0.12 | -0.25 | -0.00 |
| hold-out ratelaws novel | -21.33 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.02 |
| hold-out ecocat2 all | -14.40 | -0.00 | -0.01 | -0.04 | -0.20 | -0.44 | -0.01 |
| hold-out ecocat2 seen | -5.24 | +0.00 | +0.00 | -0.00 | -0.09 | -0.27 | +0.00 |
| hold-out ecocat2 novel | -28.53 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.02 |
| temporal 2010 all | -8.05 | -0.00 | -0.01 | -0.05 | -0.23 | -0.49 | -0.00 |
| temporal 2010 seen | -5.40 | -0.00 | -0.01 | -0.05 | -0.22 | -0.48 | -0.00 |
| temporal 2010 novel | -29.97 | +0.01 | -0.00 | -0.07 | -0.31 | -0.63 | +0.01 |
| temporal 2015 all | -7.82 | -0.00 | -0.01 | -0.06 | -0.24 | -0.51 | -0.00 |
| temporal 2015 seen | -5.73 | -0.00 | -0.01 | -0.06 | -0.24 | -0.50 | -0.01 |
| temporal 2015 novel | -32.69 | +0.02 | +0.01 | -0.06 | -0.30 | -0.63 | +0.02 |
| temporal 2020 all | -7.33 | -0.01 | -0.02 | -0.07 | -0.28 | -0.56 | -0.01 |
| temporal 2020 seen | -6.19 | -0.01 | -0.02 | -0.07 | -0.27 | -0.55 | -0.01 |
| temporal 2020 novel | -30.30 | -0.01 | -0.03 | -0.10 | -0.35 | -0.68 | -0.02 |
| mechanisms heldout:enzyme all (circular) | -7.64 | +0.72 | +1.08 | +1.60 | +2.16 | +2.46 | +0.89 |
| mechanisms heldout:enzyme novel (circular) | -18.38 | +2.51 | +3.44 | +4.52 | +5.53 | +6.00 | +2.96 |
| mechanisms heldout:compartment all (circular) | -6.13 | +0.40 | +0.58 | +0.88 | +1.34 | +1.62 | +0.48 |
| mechanisms heldout:compartment novel (circular) | -13.13 | +1.98 | +2.51 | +3.16 | +3.82 | +4.13 | +2.23 |
| mechanisms heldout:temperature all (circular) | -30.54 | +22.19 | +23.13 | +24.21 | +25.25 | +25.75 | +22.64 |
| mechanisms heldout:temperature novel (circular) | -36.63 | +27.74 | +28.84 | +30.04 | +31.14 | +31.65 | +28.28 |
| mechanisms heldout:foraging all (circular) | -9.39 | +1.13 | +1.36 | +1.66 | +1.98 | +2.12 | +1.24 |
| mechanisms heldout:foraging novel (circular) | -27.12 | +4.54 | +5.25 | +6.05 | +6.75 | +7.03 | +4.88 |
| mechanisms base0:enzyme all (circular) | -5.96 | +0.48 | +0.76 | +1.17 | +1.65 | +1.91 | +0.61 |
| mechanisms base0:enzyme novel (circular) | -18.34 | +2.95 | +3.96 | +5.11 | +6.16 | +6.64 | +3.44 |
| mechanisms base0:compartment all (circular) | -5.45 | +0.21 | +0.34 | +0.60 | +1.04 | +1.32 | +0.27 |
| mechanisms base0:compartment novel (circular) | -10.68 | +1.12 | +1.48 | +1.96 | +2.48 | +2.72 | +1.29 |
| mechanisms base0:temperature all (circular) | -27.76 | +19.73 | +20.60 | +21.64 | +22.66 | +23.16 | +20.15 |
| mechanisms base0:temperature novel (circular) | -36.43 | +27.70 | +28.80 | +30.00 | +31.10 | +31.61 | +28.24 |
| mechanisms base0:foraging all (circular) | -6.97 | +1.17 | +1.35 | +1.60 | +1.88 | +2.02 | +1.26 |
| mechanisms base0:foraging novel (circular) | -28.98 | +8.55 | +9.63 | +10.83 | +11.91 | +12.42 | +9.08 |

## Lambda curves, pooled weighting, P_mech = A:hpy3_depth@base

Mean log P_lambda per pair: the lambda = 0 column is P_lit alone; the others are differences from it (positive: the mechanism component helps). Mechanism-class rows are circular (see above).

### P_lit = hpy3_depth (LOSO lambda 0.0660)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -9.39 | +0.03 | +0.05 | +0.05 | -0.04 | -0.23 | +0.05 |
| LOSO seen pairs | -6.07 | +0.03 | +0.04 | +0.06 | -0.01 | -0.18 |  |
| LOSO novel pairs | -23.64 | +0.08 | +0.11 | +0.11 | -0.06 | -0.33 |  |
| hold-out all all | -7.40 | +0.03 | +0.04 | +0.05 | +0.01 | -0.12 | +0.05 |
| hold-out all seen | -5.67 | +0.04 | +0.05 | +0.07 | +0.05 | -0.06 | +0.06 |
| hold-out all novel | -23.77 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.07 |
| hold-out rnls all | -8.40 | +0.10 | +0.13 | +0.13 | +0.04 | -0.15 | +0.14 |
| hold-out rnls seen | -6.68 | +0.12 | +0.15 | +0.17 | +0.10 | -0.07 | +0.17 |
| hold-out rnls novel | -20.17 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.07 |
| hold-out ratelaws all | -5.30 | +0.00 | +0.01 | +0.03 | +0.03 | -0.05 | +0.02 |
| hold-out ratelaws seen | -5.19 | +0.00 | +0.01 | +0.03 | +0.03 | -0.05 | +0.02 |
| hold-out ratelaws novel | -17.84 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.07 |
| hold-out ecocat2 all | -14.27 | +0.04 | +0.06 | +0.04 | -0.09 | -0.32 | +0.05 |
| hold-out ecocat2 seen | -6.86 | +0.08 | +0.11 | +0.14 | +0.08 | -0.08 | +0.13 |
| hold-out ecocat2 novel | -25.71 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.07 |
| temporal 2010 all | -10.98 | -0.00 | -0.01 | -0.05 | -0.23 | -0.49 | -0.03 |
| temporal 2010 seen | -8.47 | +0.00 | -0.01 | -0.05 | -0.22 | -0.47 | -0.03 |
| temporal 2010 novel | -31.70 | -0.00 | -0.02 | -0.09 | -0.33 | -0.66 | -0.06 |
| temporal 2015 all | -11.67 | -0.00 | -0.01 | -0.06 | -0.25 | -0.52 | -0.04 |
| temporal 2015 seen | -9.72 | -0.00 | -0.01 | -0.06 | -0.24 | -0.50 | -0.03 |
| temporal 2015 novel | -34.74 | +0.00 | -0.01 | -0.08 | -0.32 | -0.65 | -0.05 |
| temporal 2020 all | -12.10 | -0.00 | -0.01 | -0.07 | -0.26 | -0.54 | -0.04 |
| temporal 2020 seen | -10.97 | -0.00 | -0.01 | -0.06 | -0.25 | -0.53 | -0.04 |
| temporal 2020 novel | -34.79 | -0.00 | -0.02 | -0.09 | -0.34 | -0.67 | -0.05 |
| mechanisms heldout:enzyme all (circular) | -7.70 | +0.46 | +0.86 | +1.45 | +2.10 | +2.44 | +1.23 |
| mechanisms heldout:enzyme novel (circular) | -16.72 | +0.94 | +1.66 | +2.67 | +3.70 | +4.19 | +2.30 |
| mechanisms heldout:compartment all (circular) | -6.42 | +0.30 | +0.52 | +0.90 | +1.45 | +1.79 | +0.74 |
| mechanisms heldout:compartment novel (circular) | -13.20 | +1.29 | +1.90 | +2.70 | +3.54 | +3.95 | +2.40 |
| mechanisms heldout:temperature all (circular) | -31.02 | +22.33 | +23.42 | +24.62 | +25.71 | +26.22 | +24.20 |
| mechanisms heldout:temperature novel (circular) | -35.48 | +26.59 | +27.69 | +28.90 | +29.99 | +30.51 | +28.48 |
| mechanisms heldout:foraging all (circular) | -10.02 | +0.99 | +1.29 | +1.69 | +2.13 | +2.36 | +1.54 |
| mechanisms heldout:foraging novel (circular) | -28.78 | +3.96 | +4.97 | +6.14 | +7.22 | +7.73 | +5.73 |
| mechanisms base0:enzyme all (circular) | -6.09 | +0.36 | +0.68 | +1.16 | +1.70 | +1.99 | +0.98 |
| mechanisms base0:enzyme novel (circular) | -15.92 | +0.85 | +1.55 | +2.56 | +3.59 | +4.08 | +2.19 |
| mechanisms base0:compartment all (circular) | -6.04 | +0.26 | +0.48 | +0.88 | +1.45 | +1.79 | +0.72 |
| mechanisms base0:compartment novel (circular) | -11.75 | +0.94 | +1.48 | +2.22 | +3.02 | +3.41 | +1.94 |
| mechanisms base0:temperature all (circular) | -28.94 | +20.43 | +21.51 | +22.71 | +23.81 | +24.32 | +22.30 |
| mechanisms base0:temperature novel (circular) | -34.90 | +26.17 | +27.27 | +28.47 | +29.57 | +30.08 | +28.06 |
| mechanisms base0:foraging all (circular) | -6.72 | +0.60 | +0.79 | +1.05 | +1.37 | +1.56 | +0.95 |
| mechanisms base0:foraging novel (circular) | -24.60 | +4.29 | +5.28 | +6.44 | +7.53 | +8.03 | +6.03 |

### P_lit = fnprior_kn (LOSO lambda 0.1750)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -10.14 | +0.10 | +0.16 | +0.24 | +0.22 | +0.07 | +0.25 |
| LOSO seen pairs | -6.98 | +0.10 | +0.16 | +0.26 | +0.28 | +0.15 |  |
| LOSO novel pairs | -24.06 | +0.28 | +0.32 | +0.33 | +0.16 | -0.11 |  |
| hold-out all all | -8.26 | +0.07 | +0.12 | +0.21 | +0.27 | +0.20 | +0.25 |
| hold-out all seen | -6.61 | +0.08 | +0.13 | +0.24 | +0.34 | +0.30 | +0.30 |
| hold-out all novel | -23.80 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.19 |
| hold-out rnls all | -9.29 | +0.20 | +0.27 | +0.34 | +0.33 | +0.17 | +0.36 |
| hold-out rnls seen | -7.72 | +0.23 | +0.31 | +0.41 | +0.43 | +0.30 | +0.44 |
| hold-out rnls novel | -20.07 | -0.01 | -0.03 | -0.10 | -0.36 | -0.69 | -0.19 |
| hold-out ratelaws all | -6.17 | +0.03 | +0.07 | +0.18 | +0.31 | +0.30 | +0.25 |
| hold-out ratelaws seen | -6.07 | +0.03 | +0.07 | +0.18 | +0.31 | +0.31 | +0.25 |
| hold-out ratelaws novel | -17.25 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.19 |
| hold-out ecocat2 all | -15.03 | +0.08 | +0.12 | +0.16 | +0.08 | -0.13 | +0.15 |
| hold-out ecocat2 seen | -8.02 | +0.14 | +0.22 | +0.33 | +0.36 | +0.24 | +0.37 |
| hold-out ecocat2 novel | -25.85 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.19 |
| temporal 2010 all | -13.91 | +0.02 | +0.02 | +0.00 | -0.14 | -0.38 | -0.04 |
| temporal 2010 seen | -11.25 | +0.02 | +0.03 | +0.01 | -0.12 | -0.35 | -0.03 |
| temporal 2010 novel | -35.92 | +0.01 | -0.00 | -0.07 | -0.31 | -0.64 | -0.15 |
| temporal 2015 all | -14.87 | +0.02 | +0.02 | -0.00 | -0.15 | -0.40 | -0.05 |
| temporal 2015 seen | -12.81 | +0.02 | +0.02 | +0.00 | -0.14 | -0.38 | -0.04 |
| temporal 2015 novel | -39.38 | +0.02 | +0.01 | -0.06 | -0.30 | -0.62 | -0.14 |
| temporal 2020 all | -15.44 | +0.01 | +0.01 | -0.02 | -0.18 | -0.44 | -0.07 |
| temporal 2020 seen | -14.29 | +0.01 | +0.01 | -0.02 | -0.18 | -0.43 | -0.07 |
| temporal 2020 novel | -38.71 | +0.01 | -0.00 | -0.07 | -0.31 | -0.64 | -0.15 |
| mechanisms heldout:enzyme all (circular) | -9.01 | +1.08 | +1.63 | +2.38 | +3.20 | +3.63 | +2.78 |
| mechanisms heldout:enzyme novel (circular) | -17.54 | +1.42 | +2.31 | +3.43 | +4.50 | +5.01 | +3.97 |
| mechanisms heldout:compartment all (circular) | -7.61 | +0.87 | +1.27 | +1.86 | +2.57 | +2.94 | +2.20 |
| mechanisms heldout:compartment novel (circular) | -15.23 | +2.81 | +3.59 | +4.53 | +5.44 | +5.87 | +4.99 |
| mechanisms heldout:temperature all (circular) | -31.94 | +23.25 | +24.34 | +25.54 | +26.64 | +27.15 | +26.10 |
| mechanisms heldout:temperature novel (circular) | -36.19 | +27.30 | +28.40 | +29.60 | +30.70 | +31.21 | +30.16 |
| mechanisms heldout:foraging all (circular) | -11.20 | +1.23 | +1.66 | +2.28 | +3.00 | +3.37 | +2.63 |
| mechanisms heldout:foraging novel (circular) | -29.19 | +4.29 | +5.36 | +6.55 | +7.64 | +8.15 | +7.10 |
| mechanisms base0:enzyme all (circular) | -7.55 | +0.93 | +1.40 | +2.08 | +2.86 | +3.28 | +2.45 |
| mechanisms base0:enzyme novel (circular) | -16.74 | +1.33 | +2.21 | +3.32 | +4.39 | +4.89 | +3.86 |
| mechanisms base0:compartment all (circular) | -7.39 | +0.99 | +1.41 | +2.01 | +2.72 | +3.10 | +2.36 |
| mechanisms base0:compartment novel (circular) | -15.03 | +3.37 | +4.23 | +5.21 | +6.13 | +6.55 | +5.68 |
| mechanisms base0:temperature all (circular) | -30.41 | +21.90 | +22.99 | +24.19 | +25.29 | +25.80 | +24.75 |
| mechanisms base0:temperature novel (circular) | -36.09 | +27.36 | +28.45 | +29.66 | +30.76 | +31.27 | +30.22 |
| mechanisms base0:foraging all (circular) | -8.12 | +0.81 | +1.14 | +1.68 | +2.36 | +2.73 | +2.00 |
| mechanisms base0:foraging novel (circular) | -25.09 | +4.66 | +5.73 | +6.92 | +8.01 | +8.52 | +7.47 |

### P_lit = tree_ad3 (LOSO lambda 0.0293)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -8.36 | +0.02 | +0.03 | +0.01 | -0.11 | -0.32 | +0.03 |
| LOSO seen pairs | -4.95 | +0.02 | +0.02 | +0.01 | -0.09 | -0.28 |  |
| LOSO novel pairs | -22.20 | +0.06 | +0.07 | +0.05 | -0.13 | -0.40 |  |
| hold-out all all | -6.38 | +0.01 | +0.01 | -0.00 | -0.11 | -0.28 | +0.01 |
| hold-out all seen | -4.53 | +0.01 | +0.02 | +0.01 | -0.08 | -0.24 | +0.02 |
| hold-out all novel | -23.79 | -0.01 | -0.03 | -0.10 | -0.35 | -0.68 | -0.03 |
| hold-out rnls all | -7.40 | +0.03 | +0.04 | +0.04 | -0.06 | -0.26 | +0.04 |
| hold-out rnls seen | -5.70 | +0.04 | +0.05 | +0.06 | -0.02 | -0.20 | +0.05 |
| hold-out rnls novel | -19.06 | -0.01 | -0.03 | -0.10 | -0.34 | -0.65 | -0.03 |
| hold-out ratelaws all | -4.09 | -0.00 | -0.01 | -0.03 | -0.13 | -0.27 | -0.01 |
| hold-out ratelaws seen | -3.96 | -0.00 | -0.01 | -0.03 | -0.13 | -0.27 | -0.01 |
| hold-out ratelaws novel | -18.65 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.03 |
| hold-out ecocat2 all | -13.96 | +0.05 | +0.06 | +0.05 | -0.08 | -0.32 | +0.06 |
| hold-out ecocat2 seen | -6.07 | +0.09 | +0.12 | +0.15 | +0.10 | -0.07 | +0.12 |
| hold-out ecocat2 novel | -26.13 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.03 |
| temporal 2010 all | -7.42 | -0.00 | -0.01 | -0.06 | -0.25 | -0.52 | -0.01 |
| temporal 2010 seen | -4.90 | -0.00 | -0.01 | -0.06 | -0.24 | -0.51 | -0.01 |
| temporal 2010 novel | -28.22 | +0.00 | -0.01 | -0.08 | -0.32 | -0.65 | -0.01 |
| temporal 2015 all | -7.17 | -0.00 | -0.01 | -0.06 | -0.25 | -0.53 | -0.01 |
| temporal 2015 seen | -5.16 | -0.00 | -0.01 | -0.06 | -0.25 | -0.52 | -0.01 |
| temporal 2015 novel | -31.01 | +0.02 | +0.00 | -0.07 | -0.31 | -0.64 | +0.00 |
| temporal 2020 all | -6.61 | -0.01 | -0.02 | -0.07 | -0.27 | -0.56 | -0.02 |
| temporal 2020 seen | -5.52 | -0.01 | -0.02 | -0.07 | -0.27 | -0.55 | -0.02 |
| temporal 2020 novel | -28.58 | -0.01 | -0.03 | -0.10 | -0.35 | -0.68 | -0.03 |
| mechanisms heldout:enzyme all (circular) | -7.08 | +0.37 | +0.67 | +1.13 | +1.66 | +1.94 | +0.66 |
| mechanisms heldout:enzyme novel (circular) | -16.17 | +0.91 | +1.58 | +2.49 | +3.41 | +3.84 | +1.57 |
| mechanisms heldout:compartment all (circular) | -6.42 | +0.28 | +0.46 | +0.84 | +1.42 | +1.77 | +0.46 |
| mechanisms heldout:compartment novel (circular) | -12.71 | +1.26 | +1.76 | +2.41 | +3.13 | +3.49 | +1.74 |
| mechanisms heldout:temperature all (circular) | -29.70 | +21.01 | +22.09 | +23.29 | +24.39 | +24.90 | +22.07 |
| mechanisms heldout:temperature novel (circular) | -34.50 | +25.61 | +26.71 | +27.91 | +29.01 | +29.52 | +26.69 |
| mechanisms heldout:foraging all (circular) | -8.86 | +0.83 | +1.05 | +1.36 | +1.66 | +1.78 | +1.05 |
| mechanisms heldout:foraging novel (circular) | -24.88 | +3.19 | +3.81 | +4.53 | +5.16 | +5.41 | +3.80 |
| mechanisms base0:enzyme all (circular) | -5.53 | +0.28 | +0.51 | +0.87 | +1.31 | +1.54 | +0.50 |
| mechanisms base0:enzyme novel (circular) | -16.14 | +1.13 | +1.93 | +2.95 | +3.96 | +4.43 | +1.91 |
| mechanisms base0:compartment all (circular) | -5.82 | +0.16 | +0.31 | +0.66 | +1.22 | +1.56 | +0.31 |
| mechanisms base0:compartment novel (circular) | -10.80 | +0.72 | +1.06 | +1.56 | +2.17 | +2.50 | +1.05 |
| mechanisms base0:temperature all (circular) | -27.50 | +18.99 | +20.08 | +21.28 | +22.37 | +22.88 | +20.05 |
| mechanisms base0:temperature novel (circular) | -34.30 | +25.57 | +26.67 | +27.87 | +28.97 | +29.48 | +26.65 |
| mechanisms base0:foraging all (circular) | -6.58 | +0.88 | +1.08 | +1.34 | +1.60 | +1.71 | +1.08 |
| mechanisms base0:foraging novel (circular) | -26.66 | +6.32 | +7.36 | +8.53 | +9.62 | +10.12 | +7.34 |

## P_mech variants at lambda = 0.1 (equal weighting)

Change in mean log P per pair from P_lit alone. LOSO: the objective; hold-out: all hold-outs pooled; temporal: 2015; mechanisms: the held-out generator setting, all classes pooled over pairs (circular).

| P_lit | P_mech | LOSO | LOSO novel | hold-out seen | hold-out novel | ecocat2 novel | temporal 2015 seen | temporal 2015 novel | mechanisms heldout |
|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | A:hpy2@base | +0.09 | +0.25 | -0.04 | -0.08 | -0.11 | -0.06 | +0.01 | +0.76 |
| hpy3_depth | A:hpy3_depth@base | +0.01 | +0.10 | +0.04 | -0.08 | -0.11 | -0.06 | -0.09 | +1.81 |
| hpy3_depth | B | +0.42 | +1.61 | -0.03 | +2.54 | +3.35 | -0.02 | +0.96 | +0.05 |
| hpy3_depth | Bref | +0.43 | +1.67 | -0.05 | +2.30 | +3.00 | -0.01 | +0.98 | -0.01 |
| hpy3_depth | A:hpy2@small | +0.10 | +0.26 | -0.03 | -0.07 | -0.10 | -0.05 | +0.02 | +0.57 |
| hpy3_depth | A:hpy3_depth@small | +0.02 | +0.05 | +0.08 | -0.10 | -0.11 | -0.05 | -0.09 | +1.40 |
| hpy3_depth | A:hpy2@probs | +0.09 | +0.26 | -0.04 | -0.09 | -0.10 | -0.06 | +0.01 | +0.84 |
| hpy3_depth | A:hpy3_depth@probs | +0.00 | +0.08 | +0.08 | -0.08 | -0.11 | -0.06 | -0.08 | +1.89 |
| fnprior_kn | A:hpy2@base | +0.02 | +0.04 | +0.00 | +0.02 | -0.10 | -0.05 | -0.07 | +1.07 |
| fnprior_kn | A:hpy3_depth@base | +0.16 | +0.27 | +0.24 | -0.11 | -0.11 | +0.01 | -0.06 | +2.71 |
| fnprior_kn | B | +0.06 | +0.21 | +0.02 | +0.68 | +0.87 | -0.02 | +0.58 | +0.08 |
| fnprior_kn | Bref | +0.05 | +0.24 | -0.01 | +0.55 | +0.71 | -0.02 | +0.55 | +0.00 |
| fnprior_kn | A:hpy2@small | +0.04 | +0.04 | +0.03 | +0.05 | -0.10 | -0.04 | -0.06 | +0.94 |
| fnprior_kn | A:hpy3_depth@small | +0.17 | +0.21 | +0.32 | -0.11 | -0.11 | +0.02 | -0.08 | +2.34 |
| fnprior_kn | A:hpy2@probs | +0.02 | +0.05 | -0.00 | +0.01 | -0.10 | -0.05 | -0.07 | +1.17 |
| fnprior_kn | A:hpy3_depth@probs | +0.16 | +0.27 | +0.30 | -0.10 | -0.11 | +0.01 | -0.06 | +2.81 |
| tree_ad3 | A:hpy2@base | +0.11 | +0.61 | -0.05 | +0.11 | +0.01 | -0.06 | +0.02 | +1.37 |
| tree_ad3 | A:hpy3_depth@base | -0.00 | +0.14 | -0.02 | -0.10 | -0.11 | -0.06 | -0.06 | +2.52 |
| tree_ad3 | B | +0.44 | +2.10 | -0.04 | +2.60 | +3.01 | -0.04 | +0.94 | +0.49 |
| tree_ad3 | Bref | +0.45 | +2.16 | -0.05 | +2.40 | +2.72 | -0.04 | +0.91 | +0.32 |
| tree_ad3 | A:hpy2@small | +0.09 | +0.50 | -0.05 | +0.09 | +0.03 | -0.06 | +0.02 | +1.08 |
| tree_ad3 | A:hpy3_depth@small | -0.00 | +0.05 | -0.00 | -0.09 | -0.11 | -0.05 | -0.08 | +1.96 |
| tree_ad3 | A:hpy2@probs | +0.12 | +0.72 | -0.06 | +0.13 | +0.03 | -0.06 | +0.03 | +1.50 |
| tree_ad3 | A:hpy3_depth@probs | -0.01 | +0.16 | -0.01 | -0.09 | -0.11 | -0.06 | -0.06 | +2.59 |

## Variant B alone: hpy2_src with and without the mechanism source

Mean log P per pair, all / seen / novel. Bref is the reference refit on the same literature training list (the difference B - Bref is the effect of the mechanism source); the original hpy2_src fit of each run is shown for the Monte Carlo spread between refits.

### equal weighting

| set | B | Bref | B - Bref (all / seen / novel) | original fit |
|---|---|---|---|---|
| LOSO objective | -9.83 | -9.83 | +0.00 | |
| holdout:all | -7.75 / -6.21 / -22.26 | -8.07 / -6.53 / -22.64 | +0.32 / +0.32 / +0.38 | -8.37 |
| holdout:rnls | -8.71 / -7.32 / -18.27 | -8.88 / -7.44 / -18.75 | +0.16 / +0.12 / +0.49 | -9.92 |
| holdout:ratelaws | -5.82 / -5.72 / -17.82 | -6.20 / -6.09 / -18.49 | +0.38 / +0.38 / +0.68 | -6.13 |
| holdout:ecocat2 | -14.00 / -7.37 / -24.23 | -14.29 / -7.64 / -24.55 | +0.29 / +0.28 / +0.32 | -15.12 |
| temporal:2010 | -15.50 / -12.69 / -38.71 | -15.22 / -12.50 / -37.59 | -0.29 / -0.19 / -1.12 | -15.94 |
| temporal:2015 | -16.63 / -14.45 / -42.43 | -16.64 / -14.43 / -42.91 | +0.01 / -0.03 / +0.48 | -17.52 |
| temporal:2020 | -17.77 / -16.40 / -45.28 | -17.66 / -16.33 / -44.35 | -0.11 / -0.07 / -0.93 | -18.42 |
| mechtest:heldout:enzyme | -8.59 / -7.05 / -16.53 | -8.79 / -7.21 / -16.93 | +0.20 / +0.16 / +0.40 |  |
| mechtest:heldout:compartment | -7.96 / -6.22 / -16.67 | -7.97 / -6.41 / -15.82 | +0.01 / +0.19 / -0.85 |  |
| mechtest:heldout:temperature | -23.50 / -11.17 / -26.61 | -26.86 / -13.16 / -30.31 | +3.36 / +1.99 / +3.70 |  |
| mechtest:heldout:foraging | -9.96 / -5.29 / -25.38 | -10.41 / -5.49 / -26.66 | +0.45 / +0.20 / +1.28 |  |
| mechtest:base0:enzyme | -7.18 / -6.54 / -15.95 | -7.45 / -6.81 / -16.28 | +0.27 / +0.27 / +0.33 |  |
| mechtest:base0:compartment | -7.62 / -6.29 / -16.06 | -7.75 / -6.51 / -15.60 | +0.13 / +0.22 / -0.46 |  |
| mechtest:base0:temperature | -22.50 / -12.44 / -26.60 | -25.76 / -14.65 / -30.30 | +3.27 / +2.21 / +3.70 |  |
| mechtest:base0:foraging | -7.32 / -5.12 / -22.23 | -7.73 / -5.44 / -23.21 | +0.41 / +0.32 / +0.99 |  |

### pooled weighting

| set | B | Bref | B - Bref (all / seen / novel) | original fit |
|---|---|---|---|---|
| LOSO objective | -9.77 | -9.94 | +0.17 | |
| holdout:all | -7.96 / -6.54 / -21.42 | -8.09 / -6.69 / -21.28 | +0.13 / +0.16 / -0.13 | -8.37 |
| holdout:rnls | -8.96 / -7.68 / -17.76 | -8.95 / -7.64 / -17.89 | -0.02 / -0.04 / +0.13 | -9.82 |
| holdout:ratelaws | -6.13 / -6.01 / -20.07 | -6.31 / -6.21 / -17.59 | +0.18 / +0.20 / -2.48 | -6.30 |
| holdout:ecocat2 | -13.78 / -7.81 / -22.99 | -13.90 / -8.04 / -22.96 | +0.12 / +0.23 / -0.04 | -14.59 |
| temporal:2010 | -14.78 / -12.12 / -36.73 | -14.73 / -12.16 / -35.88 | -0.05 / +0.04 / -0.85 | -15.08 |
| temporal:2015 | -16.13 / -14.14 / -39.70 | -16.62 / -14.58 / -40.87 | +0.49 / +0.43 / +1.17 | -16.60 |
| temporal:2020 | -17.17 / -16.00 / -40.59 | -17.16 / -15.98 / -40.85 | -0.01 / -0.02 / +0.25 | -17.15 |
| mechtest:heldout:enzyme | -7.98 / -6.57 / -15.21 | -8.82 / -7.25 / -16.84 | +0.84 / +0.69 / +1.63 |  |
| mechtest:heldout:compartment | -8.60 / -7.02 / -16.50 | -8.06 / -6.45 / -16.13 | -0.54 / -0.58 / -0.37 |  |
| mechtest:heldout:temperature | -22.01 / -10.48 / -24.92 | -31.17 / -15.34 / -35.16 | +9.15 / +4.86 / +10.24 |  |
| mechtest:heldout:foraging | -9.64 / -5.19 / -24.32 | -10.45 / -5.51 / -26.76 | +0.81 / +0.32 / +2.44 |  |
| mechtest:base0:enzyme | -6.77 / -6.19 / -14.62 | -7.54 / -6.92 / -16.13 | +0.78 / +0.73 / +1.51 |  |
| mechtest:base0:compartment | -8.35 / -7.08 / -16.40 | -7.72 / -6.48 / -15.59 | -0.63 / -0.61 / -0.80 |  |
| mechtest:base0:temperature | -21.03 / -11.73 / -24.82 | -29.93 / -17.08 / -35.18 | +8.90 / +5.35 / +10.35 |  |
| mechtest:base0:foraging | -7.15 / -5.09 / -21.06 | -7.73 / -5.47 / -22.95 | +0.58 / +0.38 / +1.89 |  |

## Mechanism corpora

Per generator setting and class: mechanisms generated, kept (dropped by reason), distinct forms, forms seen in the literature training data (all 12 sources), and forms in the P_mech training corpora (setting `base`).

| setting | class | x1 | mechanisms | kept | dropped | distinct forms | seen distinct | mechanisms with a seen form | distinct in `base` | mechanisms with a form in `base` |
|---|---|---|---|---|---|---|---|---|---|---|
| base | enzyme | ligand concentration | 20000 | 19999 | no_x 1 | 22 | 9 | 18514 (93%) | 22 | 19999 (100%) |
| base | compartment | time | 20000 | 19012 | oscillatory 846, too_many_consts 142 | 30 | 6 | 16356 (86%) | 30 | 19012 (100%) |
| base | temperature | absolute temperature | 20000 | 5464 | too_many_terms 7808, zero_at_saturation 5078, too_many_consts 1650 | 8 | 2 | 1536 (28%) | 8 | 5464 (100%) |
| base | foraging | prey or predator density | 20000 | 18231 | no_x 1758, too_many_consts 11 | 28 | 10 | 16054 (88%) | 28 | 18231 (100%) |
| small | enzyme | ligand concentration | 20000 | 20000 | none | 15 | 8 | 19588 (98%) | 15 | 20000 (100%) |
| small | compartment | time | 20000 | 19713 | oscillatory 287 | 14 | 6 | 18290 (93%) | 14 | 19713 (100%) |
| small | temperature | absolute temperature | 20000 | 8008 | too_many_terms 5625, zero_at_saturation 4543, too_many_consts 1824 | 8 | 2 | 2310 (29%) | 8 | 8008 (100%) |
| small | foraging | prey or predator density | 20000 | 18182 | no_x 1818 | 21 | 10 | 17598 (97%) | 21 | 18182 (100%) |
| probs | enzyme | ligand concentration | 20000 | 20000 | none | 22 | 9 | 19267 (96%) | 21 | 19996 (100%) |
| probs | compartment | time | 20000 | 18216 | oscillatory 1404, too_many_consts 380 | 31 | 6 | 13681 (75%) | 30 | 18214 (100%) |
| probs | temperature | absolute temperature | 20000 | 3803 | too_many_terms 11250, zero_at_saturation 3135, too_many_consts 1812 | 8 | 2 | 455 (12%) | 8 | 3803 (100%) |
| probs | foraging | prey or predator density | 20000 | 17813 | no_x 2022, too_many_consts 165 | 28 | 10 | 13937 (78%) | 28 | 17813 (100%) |
| heldout | enzyme | ligand concentration | 4000 | 4000 | none | 26 | 9 | 3348 (84%) | 22 | 3990 (100%) |
| heldout | compartment | time | 4000 | 3672 | oscillatory 250, too_many_consts 78 | 38 | 6 | 3061 (83%) | 28 | 3643 (99%) |
| heldout | temperature | absolute temperature | 4000 | 591 | too_many_terms 2385, zero_at_saturation 806, too_many_consts 218 | 8 | 2 | 119 (20%) | 8 | 591 (100%) |
| heldout | foraging | prey or predator density | 4000 | 3673 | no_x 284, too_many_consts 43 | 33 | 10 | 2819 (77%) | 28 | 3353 (91%) |
| base0 | enzyme | ligand concentration | 1000 | 1000 | none | 17 | 8 | 932 (93%) | 17 | 1000 (100%) |
| base0 | compartment | time | 1000 | 947 | oscillatory 45, too_many_consts 8 | 22 | 6 | 818 (86%) | 22 | 947 (100%) |
| base0 | temperature | absolute temperature | 1000 | 283 | too_many_terms 413, zero_at_saturation 235, too_many_consts 69 | 8 | 2 | 82 (29%) | 8 | 283 (100%) |
| base0 | foraging | prey or predator density | 1000 | 908 | no_x 92 | 24 | 10 | 791 (87%) | 24 | 908 (100%) |

Generator settings (keyword arguments of each class's random generator; {} = its defaults):

* `base`: n = 20000 per class in 10 shards, seeds 1000..1009; compartment {}; enzyme {}; foraging {}; temperature {}
* `base0`: n = 1000 per class in 1 shards, seeds 0..0; compartment {}; enzyme {}; foraging {}; temperature {}
* `heldout`: n = 4000 per class in 2 shards, seeds 4000..4001; compartment {"max_comp": 5, "p_edge": 0.3, "p_elim": 0.4, "p_infusion": 0.4, "p_transit": 0.3}; enzyme {"max_extra": 4, "max_states": 6, "p_deadend": 0.3, "p_rev": 0.55, "p_second": 0.7}; foraging {"max_gut": 4, "max_handling": 4, "p_alt": 0.3, "p_cm": 0.5, "p_escape": 0.3, "p_gut": 0.45, "p_interf": 0.5, "p_obs": 0.4, "p_predator": 0.4, "p_ratio": 0.4, "p_type3": 0.35}; temperature {"enzyme": {"p_rev": 0.55}, "max_extra": 3, "max_states": 5, "p_eyring": 0.45, "p_inact": 0.5, "p_saturating": 0.4}
* `probs`: n = 20000 per class in 10 shards, seeds 3000..3009; compartment {"p_edge": 0.5, "p_elim": 0.3, "p_infusion": 0.5, "p_transit": 0.4}; enzyme {"p_deadend": 0.4, "p_rev": 0.7, "p_second": 0.4}; foraging {"p_alt": 0.4, "p_cm": 0.6, "p_escape": 0.4, "p_gut": 0.5, "p_interf": 0.6, "p_predator": 0.5, "p_type3": 0.5}; temperature {"p_eyring": 0.6, "p_inact": 0.6, "p_saturating": 0.3}
* `small`: n = 20000 per class in 10 shards, seeds 2000..2009; compartment {"max_comp": 3}; enzyme {"max_extra": 2, "max_states": 4, "p_deadend": 0.1, "p_second": 0.4}; foraging {"max_gut": 2, "max_handling": 2, "p_gut": 0.2}; temperature {"max_extra": 1, "max_states": 3, "p_inact": 0.3}

### Foraging forms, setting `base`

| form | mechanisms | share | constants | seen | nodes |
|---|---|---|---|---|---|
| `c0*x1/(c1 + x1)` | 6590 | 36.1% | 2 | yes | 7 |
| `c0/(c1 + x1)` | 4068 | 22.3% | 2 | yes | 5 |
| `c0*x1**2/(c1 + x1**2)` | 2018 | 11.1% | 2 | yes | 11 |
| `c0*x1/(c1 + x1**2)` | 870 | 4.8% | 2 | yes | 9 |
| `c0*x1` | 769 | 4.2% | 1 | yes | 3 |
| `x1*(c0*x1 + c1)/(c2*x1 + c3 + x1**2)` | 750 | 4.1% | 4 | yes | 18 |
| `x1*(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + x1**3)` | 740 | 4.1% | 6 | no | 30 |
| `(c0*x1 + c1)/(c2*x1 + c3 + x1**2)` | 389 | 2.1% | 4 | yes | 16 |
| `(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + x1**3)` | 376 | 2.1% | 6 | no | 28 |
| `c0/(c1*x1 + c2 + x1**2)` | 308 | 1.7% | 3 | yes | 11 |
| `x1**2*(c0 + c1*x1**2 + c2*x1**4)/(c3 + c4*x1**2 + c5*x1**4 + x1**6)` | 269 | 1.5% | 6 | no | 36 |
| `x1**2*(c0*x1**2 + c1)/(c2*x1**2 + c3 + x1**4)` | 235 | 1.3% | 4 | no | 24 |
| `c0/(c1 + x1**2)` | 161 | 0.9% | 2 | yes | 7 |
| `c0*x1/(c1*x1 + c2 + x1**2)` | 131 | 0.7% | 3 | yes | 13 |
| `x1*(c0*x1**2 + c1)/(c2*x1**2 + c3 + x1**4)` | 121 | 0.7% | 4 | no | 22 |
| `x1*(c0 + c1*x1**2 + c2*x1**4)/(c3 + c4*x1**2 + c5*x1**4 + x1**6)` | 116 | 0.6% | 6 | no | 34 |
| `c0/(c1*x1**2 + c2 + x1**3)` | 65 | 0.4% | 3 | no | 13 |
| `(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + c6*x1**3 + x1**4)` | 40 | 0.2% | 7 | no | 34 |
| `(c0*x1 + c1)/(c2*x1**2 + c3*x1 + c4 + x1**3)` | 39 | 0.2% | 5 | no | 22 |
| `c0/(c1*x1**2 + c2*x1 + c3 + x1**3)` | 36 | 0.2% | 4 | no | 17 |
| `c0*x1/(c1*x1**2 + c2 + x1**3)` | 29 | 0.2% | 3 | no | 15 |
| `(c0*x1**2 + c1)/(c2*x1**2 + c3 + x1**4)` | 25 | 0.1% | 4 | no | 20 |
| `(c0 + c1*x1**2 + c2*x1**4)/(c3 + c4*x1**2 + c5*x1**4 + x1**6)` | 22 | 0.1% | 6 | no | 32 |
| `x1*(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + c6*x1**3 + x1**4)` | 18 | 0.1% | 7 | no | 36 |
| `c0*x1/(c1*x1**2 + c2*x1 + c3 + x1**3)` | 17 | 0.1% | 4 | no | 19 |
| `x1*(c0*x1 + c1)/(c2*x1**2 + c3*x1 + c4 + x1**3)` | 15 | 0.1% | 5 | no | 24 |
| `(c0 + c1*x1**2)/(c2 + c3*x1**2 + c4*x1**3 + c5*x1**4 + x1**5)` | 11 | 0.1% | 6 | no | 32 |
| `x1*(c0 + c1*x1**2)/(c2 + c3*x1**2 + c4*x1**3 + c5*x1**4 + x1**5)` | 3 | 0.0% | 6 | no | 34 |

### Foraging forms, setting `heldout`

| form | mechanisms | share | constants | seen | nodes |
|---|---|---|---|---|---|
| `c0*x1/(c1 + x1)` | 860 | 23.4% | 2 | yes | 7 |
| `c0/(c1 + x1)` | 785 | 21.4% | 2 | yes | 5 |
| `c0*x1**2/(c1 + x1**2)` | 339 | 9.2% | 2 | yes | 11 |
| `c0*x1/(c1 + x1**2)` | 251 | 6.8% | 2 | yes | 9 |
| `c0*x1` | 187 | 5.1% | 1 | yes | 3 |
| `x1*(c0 + c1*x1 + c2*x1**2 + c3*x1**3)/(c4 + c5*x1 + c6*x1**2 + c7*x1**3 + x1**4)` | 133 | 3.6% | 8 | no | 42 |
| `x1*(c0*x1 + c1)/(c2*x1 + c3 + x1**2)` | 120 | 3.3% | 4 | yes | 18 |
| `x1*(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + x1**3)` | 112 | 3.0% | 6 | no | 30 |
| `c0/(c1*x1 + c2 + x1**2)` | 95 | 2.6% | 3 | yes | 11 |
| `(c0 + c1*x1 + c2*x1**2 + c3*x1**3)/(c4 + c5*x1 + c6*x1**2 + c7*x1**3 + x1**4)` | 92 | 2.5% | 8 | no | 40 |
| `(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + x1**3)` | 77 | 2.1% | 6 | no | 28 |
| `(c0*x1 + c1)/(c2*x1 + c3 + x1**2)` | 77 | 2.1% | 4 | yes | 16 |
| `c0*x1/(c1*x1 + c2 + x1**2)` | 66 | 1.8% | 3 | yes | 13 |
| `x1*(c0*x1**2 + c1)/(c2*x1**2 + c3 + x1**4)` | 56 | 1.5% | 4 | no | 22 |
| `x1**2*(c0*x1**2 + c1)/(c2*x1**2 + c3 + x1**4)` | 54 | 1.5% | 4 | no | 24 |
| `x1**2*(c0 + c1*x1**2 + c2*x1**4)/(c3 + c4*x1**2 + c5*x1**4 + x1**6)` | 54 | 1.5% | 6 | no | 36 |
| `x1*(c0 + c1*x1**2 + c2*x1**4 + c3*x1**6)/(c4 + c5*x1**2 + c6*x1**4 + c7*x1**6 + x1**8)` | 46 | 1.3% | 8 | no | 46 |
| `x1**2*(c0 + c1*x1**2 + c2*x1**4 + c3*x1**6)/(c4 + c5*x1**2 + c6*x1**4 + c7*x1**6 + x1**8)` | 44 | 1.2% | 8 | no | 48 |
| `x1*(c0 + c1*x1**2 + c2*x1**4)/(c3 + c4*x1**2 + c5*x1**4 + x1**6)` | 43 | 1.2% | 6 | no | 34 |
| `c0/(c1 + x1**2)` | 39 | 1.1% | 2 | yes | 7 |
| `c0/(c1*x1**2 + c2 + x1**3)` | 24 | 0.7% | 3 | no | 13 |
| `c0/(c1*x1**2 + c2*x1 + c3 + x1**3)` | 24 | 0.7% | 4 | no | 17 |
| `(c0*x1 + c1)/(c2*x1**2 + c3*x1 + c4 + x1**3)` | 21 | 0.6% | 5 | no | 22 |
| `(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + c6*x1**3 + x1**4)` | 14 | 0.4% | 7 | no | 34 |
| `c0*x1/(c1*x1**2 + c2 + x1**3)` | 12 | 0.3% | 3 | no | 15 |
| `x1*(c0*x1 + c1)/(c2*x1**2 + c3*x1 + c4 + x1**3)` | 10 | 0.3% | 5 | no | 24 |
| `x1*(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + c6*x1**3 + x1**4)` | 10 | 0.3% | 7 | no | 36 |
| `c0*x1/(c1*x1**2 + c2*x1 + c3 + x1**3)` | 9 | 0.2% | 4 | no | 19 |
| `(c0 + c1*x1**2 + c2*x1**4 + c3*x1**6)/(c4 + c5*x1**2 + c6*x1**4 + c7*x1**6 + x1**8)` | 5 | 0.1% | 8 | no | 44 |
| `(c0 + c1*x1**2)/(c2 + c3*x1**2 + c4*x1**3 + c5*x1**4 + x1**5)` | 4 | 0.1% | 6 | no | 32 |
| (3 further forms) | 10 | | | 0 seen | |

### Foraging forms, setting `base0`

| form | mechanisms | share | constants | seen | nodes |
|---|---|---|---|---|---|
| `c0*x1/(c1 + x1)` | 322 | 35.5% | 2 | yes | 7 |
| `c0/(c1 + x1)` | 203 | 22.4% | 2 | yes | 5 |
| `c0*x1**2/(c1 + x1**2)` | 100 | 11.0% | 2 | yes | 11 |
| `c0*x1/(c1 + x1**2)` | 47 | 5.2% | 2 | yes | 9 |
| `x1*(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + x1**3)` | 43 | 4.7% | 6 | no | 30 |
| `x1*(c0*x1 + c1)/(c2*x1 + c3 + x1**2)` | 35 | 3.9% | 4 | yes | 18 |
| `c0*x1` | 35 | 3.9% | 1 | yes | 3 |
| `(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + x1**3)` | 27 | 3.0% | 6 | no | 28 |
| `(c0*x1 + c1)/(c2*x1 + c3 + x1**2)` | 17 | 1.9% | 4 | yes | 16 |
| `c0/(c1*x1 + c2 + x1**2)` | 17 | 1.9% | 3 | yes | 11 |
| `x1**2*(c0 + c1*x1**2 + c2*x1**4)/(c3 + c4*x1**2 + c5*x1**4 + x1**6)` | 10 | 1.1% | 6 | no | 36 |
| `x1**2*(c0*x1**2 + c1)/(c2*x1**2 + c3 + x1**4)` | 9 | 1.0% | 4 | no | 24 |
| `c0/(c1 + x1**2)` | 8 | 0.9% | 2 | yes | 7 |
| `c0*x1/(c1*x1 + c2 + x1**2)` | 7 | 0.8% | 3 | yes | 13 |
| `x1*(c0 + c1*x1**2 + c2*x1**4)/(c3 + c4*x1**2 + c5*x1**4 + x1**6)` | 6 | 0.7% | 6 | no | 34 |
| `x1*(c0*x1**2 + c1)/(c2*x1**2 + c3 + x1**4)` | 6 | 0.7% | 4 | no | 22 |
| `(c0*x1 + c1)/(c2*x1**2 + c3*x1 + c4 + x1**3)` | 5 | 0.6% | 5 | no | 22 |
| `c0/(c1*x1**2 + c2 + x1**3)` | 4 | 0.4% | 3 | no | 13 |
| `c0*x1/(c1*x1**2 + c2 + x1**3)` | 2 | 0.2% | 3 | no | 15 |
| `x1*(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + c6*x1**3 + x1**4)` | 1 | 0.1% | 7 | no | 36 |
| `c0*x1/(c1*x1**2 + c2*x1 + c3 + x1**3)` | 1 | 0.1% | 4 | no | 19 |
| `(c0 + c1*x1 + c2*x1**2)/(c3 + c4*x1 + c5*x1**2 + c6*x1**3 + x1**4)` | 1 | 0.1% | 7 | no | 34 |
| `c0/(c1*x1**2 + c2*x1 + c3 + x1**3)` | 1 | 0.1% | 4 | no | 17 |
| `(c0 + c1*x1**2)/(c2 + c3*x1**2 + c4*x1**3 + c5*x1**4 + x1**5)` | 1 | 0.1% | 6 | no | 32 |

### Coverage of the ecocat2 hold-out's novel forms

32 distinct novel ecocat2 forms (absent from the 12 training sources); 0 of them occur among the forms of any mechanism class and setting.

## Sensitivity of P_mech to the generator settings

Variant A trained on each setting (`base` is the main one); P_lit = each literature prior, equal weighting. LOSO lambda, and the change from P_lit alone at lambda = 0.1 on the hold-outs (novel pairs), the temporal splits (novel pairs) and the held-out mechanism setting (all pairs; circular).

| P_lit | P_mech | distinct training forms | LOSO lambda | LOSO change | hold-out novel | temporal 2010 / 2015 / 2020 novel | mechanisms heldout |
|---|---|---|---|---|---|---|---|
| hpy3_depth | A:hpy2@base | 80 | 0.0431 | +0.09 | -0.08 | -0.04 / +0.01 / +0.30 | +0.76 |
| hpy3_depth | A:hpy3_depth@base | 80 | 0.0400 | +0.01 | -0.08 | -0.09 / -0.09 / -0.10 | +1.81 |
| hpy3_depth | A:hpy2@small | 50 | 0.0474 | +0.10 | -0.07 | -0.04 / +0.02 / +0.32 | +0.57 |
| hpy3_depth | A:hpy3_depth@small | 50 | 0.0573 | +0.02 | -0.10 | -0.09 / -0.09 / -0.10 | +1.40 |
| hpy3_depth | A:hpy2@probs | 81 | 0.0431 | +0.09 | -0.09 | -0.04 / +0.01 / +0.28 | +0.84 |
| hpy3_depth | A:hpy3_depth@probs | 81 | 0.0339 | +0.00 | -0.08 | -0.09 / -0.08 / -0.09 | +1.89 |
| fnprior_kn | A:hpy2@base | 80 | 0.0350 | +0.02 | +0.02 | -0.08 / -0.07 / +0.01 | +1.07 |
| fnprior_kn | A:hpy3_depth@base | 80 | 0.1550 | +0.16 | -0.11 | -0.08 / -0.06 / -0.06 | +2.71 |
| fnprior_kn | A:hpy2@small | 50 | 0.0600 | +0.04 | +0.05 | -0.08 / -0.06 / +0.03 | +0.94 |
| fnprior_kn | A:hpy3_depth@small | 50 | 0.1680 | +0.17 | -0.11 | -0.09 / -0.08 / -0.07 | +2.34 |
| fnprior_kn | A:hpy2@probs | 81 | 0.0323 | +0.02 | +0.01 | -0.07 / -0.07 / -0.01 | +1.17 |
| fnprior_kn | A:hpy3_depth@probs | 81 | 0.1611 | +0.16 | -0.10 | -0.07 / -0.06 / -0.05 | +2.81 |
| tree_ad3 | A:hpy2@base | 80 | 0.0522 | +0.11 | +0.11 | +0.01 / +0.02 / +0.20 | +1.37 |
| tree_ad3 | A:hpy3_depth@base | 80 | 0.0171 | -0.00 | -0.10 | -0.07 / -0.06 / -0.10 | +2.52 |
| tree_ad3 | A:hpy2@small | 50 | 0.0431 | +0.09 | +0.09 | +0.00 / +0.02 / +0.22 | +1.08 |
| tree_ad3 | A:hpy3_depth@small | 50 | 0.0189 | -0.00 | -0.09 | -0.08 / -0.08 / -0.10 | +1.96 |
| tree_ad3 | A:hpy2@probs | 81 | 0.0573 | +0.12 | +0.13 | +0.02 / +0.03 / +0.17 | +1.50 |
| tree_ad3 | A:hpy3_depth@probs | 81 | 0.0141 | -0.01 | -0.09 | -0.06 / -0.06 / -0.10 | +2.59 |

## Properness

P(finite tree) of the predictive of every P_mech and refit (hsr.treecheck.termination, first and last retained sample): minimum 1.000000 over 78 fits.

## Notes

* **Canonicaliser fix (branch `canon`, not merged).** Every key here, literature and mechanism, is canonicalised by the
  canonicaliser on `themes`. The fix on `canon` removes redundant constants in rank-deficient forms, re-canonicalises
  keys to a fixed point and replaces the wall-clock limit by a CPU-time limit. Where it would change these results:
  (i) literature keys with redundant constants would merge with their identifiable family, so some mechanism forms
  now counted novel could become seen, and the seen / novel split of every test set shifts; (ii) the mechanism forms
  themselves are free-coefficient families with no redundant constants by construction (one coefficient fixed in
  each denominator). A one-off check outside the workflow (the `canon` canonicaliser at 0370eaf applied to the keys)
  changed none of the mechanism forms of the `base` setting and 13 of the 32 novel ecocat2 forms. Two of those
  matter here: `c0*(c1 - exp(c2*x1))*exp(c3*x1)` becomes the biexponential `c0*exp(c1*x1) + c2*exp(c3*x1)`, which
  is both a literature (seen) form and a compartment-class form; `c0*(c1 + c2*x1)*(c3 + x1)/(c4 + x1)` becomes
  `(c0 + c1*x1)*(c2 + x1)/(c3 + x1)`, still factored, so it would still not match the expanded rational families
  that the enzyme and foraging classes produce. P_lit and P_mech would both need refitting after a corpus rebuild.
* **Circularity.** The mechanism-class tests score P_mech on forms of the same generator family it was trained on.
  The `heldout` setting changes sizes and probabilities, but every form is still a free-coefficient family of the same
  kind (rationals, exponential sums, ratios of exp(c/x1) sums). Gains there show that P_mech transfers within its own
  families, not that it helps on literature forms; the literature tests (LOSO, hold-out sources, temporal) are the
  ones that matter for paper 1.
* **What lambda trades.** P_lambda gives up log(1 - lambda) on forms P_mech scores far below P_lit (most literature
  forms) and gains up to log(lambda P_mech / P_lit) on forms P_mech scores far above it (mechanism-like novel forms).
  At lambda = 0.1 the most a seen literature form can lose is log(0.9) = 0.105 nats.
* **Foraging class.** Feeding rates from a forager's time budget (Holling II and III, Beddington-DeAngelis,
  Crowley-Martin, ratio dependence, Erlang handling, prey escape, an alternative prey, satiation with a finite gut),
  with x1 the prey density or the predator density, observed as the per-capita intake, the per-capita prey mortality
  or the total intake. The closed forms are checked exactly in tests/test_foraging.py. Like the enzyme class, every
  form is a rational function of x1, so it cannot produce the transcendental novel forms of ecocat2 (tanh, sin,
  mortality laws, log-normal humps).
* **The tree-prior samplers depend on the order of the training list.** The Gibbs samplers (hsr.pyp, hsr.adaptor)
  seat customers in data order before their 20 sweeps. A first run (46201140861) refit hpy2_src on lists grouped by
  key and scored 0.5-2 nats per test pair below the original fits on the same data; this run permutes every training
  list with a fixed seed, and the refits Bref now score about 0.4-1.1 nats per pair *above* the original fits, whose
  lists are in corpus order (column "original fit" of the variant-B tables). The sampler is not mixed at 20 sweeps,
  so absolute scores of the HPY variants carry an order effect of the order of 1 nat. This is why Bref, not the
  original fit, is the control for variant B, and why the variant-B mixtures gain so much: most of that gain is a
  second, better-mixed literature prior, not the mechanisms. The literature priors of the mechanism-class tests
  (lit_mechtest) are shuffled refits too. Worth a separate check (more sweeps, several chains) before paper 1 relies
  on small differences between HPY variants.

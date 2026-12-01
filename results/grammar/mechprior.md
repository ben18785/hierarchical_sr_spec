# Mechanism-derived prior component

P_lambda(f) = (1 - lambda) P_lit(f) + lambda P_mech(f) (hsr.mechprior, hsr.blend). P_lit and P_mech are proper distributions over the one space of coded trees, so every P_lambda is proper (P(finite tree) of every P_mech fit below). Scores are raw log P per model-form pair (nats), as in holdout.md, temporal.md and blend.md; seen / novel: the form occurs / does not occur in the training data of the literature run.

* **P_lit**: hpy3_depth, fnprior_kn, tree_ad3, the fits of the existing runs (LOSO, hold-out, temporal; read from results/mechprior/lit.json.gz) and, for the mechanism-class tests, refits on every training source (fits lit_mechtest_<weighting>).
* **P_mech, variant A** (`A:<variant>@<setting>`): hpy2 and hpy3_depth (config hpyv) trained on the mechanism forms alone, every class with equal weight (each class's mechanisms replicated to the size of the largest class). Main setting `base`; `A:hpy3_depth@base` is the default in the tables below.
* **P_mech, variant B** (`B`): hpy2_src trained jointly on the run's literature sources and one more source, the class-pooled mechanism forms of setting `base` scaled to the size of the run's largest training source (after weighting). Refit for every run, with a reference refit `Bref` (hpy2_src without the mechanism source, the same training list). `Bref` is also mixed with P_lit as a control: a mixture of two literature priors gains on novel forms by itself (blend.md), so the effect of the mechanism source is B against Bref.
* **Mechanism classes**: enzyme (King-Altman), compartment (linear compartments), temperature (Arrhenius/Eyring) and foraging (functional responses from a forager's time budget; new here). See hsr/mechanisms.py for the generators and config mechprior.settings for every setting.
* **lambda by LOSO**: maximises the mean over the 12 left-out sources of the mean log P_lambda per pair (hsr.blend.w_grid; jackknife over sources in brackets). Every other number is at a fixed lambda of the grid or at the LOSO lambda, never tuned on the test set.
* **Mechanism-class tests are circular**: P_mech is trained on mechanisms. `heldout` uses generator settings that no training setting uses (larger mechanisms, other probabilities); `base0` is the training generator itself (setting `base` with other seeds; the committed corpora hsr/data/corpus_mech_<class>.json for the three old classes) and is fully circular. Neither is evidence of generalisation to the literature.
* GitHub Actions run 46513913375 (.github/workflows/mechprior.yml). Built by `snakemake --cores 1 mechprior` (rules in workflow/rules/mechprior.smk).

## Lambda chosen by LOSO

LOSO objective at lambda = 0 (P_lit alone) and at the chosen lambda; the gain is what the selection objective itself gains.

| weighting | P_lit | P_mech | LOSO lambda (jackknife) | LOSO at 0 | LOSO at lambda | gain | best on grid |
|---|---|---|---|---|---|---|---|
| equal | hpy3_depth | A:hpy2@base | 0.0452 (0.0339 - 0.0474) | -8.34 | -8.25 | +0.095 | 0.03 |
| equal | hpy3_depth | A:hpy3_depth@base | 0.0373 (0.0198 - 0.0474) | -8.34 | -8.32 | +0.019 | 0.03 |
| equal | hpy3_depth | B | 0.2100 (0.1900 - 0.2350) | -8.34 | -7.94 | +0.398 | 0.3 |
| equal | hpy3_depth | Bref | 0.2000 (0.1750 - 0.2227) | -8.34 | -7.96 | +0.378 | 0.3 |
| equal | fnprior_kn | A:hpy2@base | 0.0308 (0.0171 - 0.0373) | -8.88 | -8.84 | +0.033 | 0.03 |
| equal | fnprior_kn | A:hpy3_depth@base | 0.1480 (0.0953 - 0.1680) | -8.88 | -8.73 | +0.145 | 0.1 |
| equal | fnprior_kn | B | 0.3600 (0.2592 - 0.4450) | -8.88 | -8.79 | +0.089 | 0.3 |
| equal | fnprior_kn | Bref | 0.3208 (0.2789 - 0.3600) | -8.88 | -8.80 | +0.077 | 0.3 |
| equal | tree_ad3 | A:hpy2@base | 0.0522 (0.0450 - 0.0573) | -7.69 | -7.59 | +0.105 | 0.03 |
| equal | tree_ad3 | A:hpy3_depth@base | 0.0189 (0.0105 - 0.0230) | -7.69 | -7.67 | +0.024 | 0.01 |
| equal | tree_ad3 | B | 0.2350 (0.1900 - 0.2592) | -7.69 | -7.33 | +0.367 | 0.3 |
| equal | tree_ad3 | Bref | 0.2350 (0.1900 - 0.2592) | -7.69 | -7.34 | +0.349 | 0.3 |
| pooled | hpy3_depth | A:hpy2@base | 0.0601 (0.0550 - 0.0650) | -8.44 | -8.34 | +0.104 | 0.1 |
| pooled | hpy3_depth | A:hpy3_depth@base | 0.0630 (0.0339 - 0.0759) | -8.44 | -8.40 | +0.046 | 0.1 |
| pooled | hpy3_depth | B | 0.2350 (0.1900 - 0.2592) | -8.44 | -8.14 | +0.299 | 0.3 |
| pooled | hpy3_depth | Bref | 0.1800 (0.1450 - 0.2000) | -8.44 | -8.18 | +0.258 | 0.1 |
| pooled | fnprior_kn | A:hpy2@base | 0.1043 (0.0452 - 0.1246) | -9.37 | -9.28 | +0.091 | 0.1 |
| pooled | fnprior_kn | A:hpy3_depth@base | 0.1750 (0.1100 - 0.1900) | -9.37 | -9.13 | +0.242 | 0.1 |
| pooled | fnprior_kn | B | 0.7006 (0.6650 - 0.7850) | -9.37 | -8.96 | +0.406 | 0.5 |
| pooled | fnprior_kn | Bref | 0.5600 (0.5250 - 0.6106) | -9.37 | -9.06 | +0.308 | 0.5 |
| pooled | tree_ad3 | A:hpy2@base | 0.0522 (0.0474 - 0.0573) | -7.61 | -7.53 | +0.085 | 0.03 |
| pooled | tree_ad3 | A:hpy3_depth@base | 0.0300 (0.0189 - 0.0373) | -7.61 | -7.58 | +0.030 | 0.03 |
| pooled | tree_ad3 | B | 0.1850 (0.1480 - 0.2059) | -7.61 | -7.40 | +0.215 | 0.1 |
| pooled | tree_ad3 | Bref | 0.1650 (0.1400 - 0.1800) | -7.61 | -7.44 | +0.169 | 0.1 |

## Lambda curves, equal weighting, P_mech = A:hpy3_depth@base

Mean log P_lambda per pair: the lambda = 0 column is P_lit alone; the others are differences from it (positive: the mechanism component helps). Mechanism-class rows are circular (see above).

### P_lit = hpy3_depth (LOSO lambda 0.0373)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -8.34 | +0.01 | +0.02 | +0.01 | -0.10 | -0.30 | +0.02 |
| LOSO seen pairs | -5.44 | +0.01 | +0.01 | +0.00 | -0.09 | -0.27 |  |
| LOSO novel pairs | -22.23 | +0.05 | +0.08 | +0.08 | -0.08 | -0.35 |  |
| hold-out all all | -6.01 | +0.01 | +0.02 | +0.02 | -0.01 | -0.13 | +0.02 |
| hold-out all seen | -4.75 | +0.01 | +0.02 | +0.04 | +0.01 | -0.08 | +0.02 |
| hold-out all novel | -20.79 | -0.01 | -0.03 | -0.10 | -0.33 | -0.66 | -0.03 |
| hold-out rnls all | -6.82 | +0.03 | +0.05 | +0.04 | -0.08 | -0.28 | +0.05 |
| hold-out rnls seen | -5.64 | +0.04 | +0.05 | +0.05 | -0.05 | -0.25 | +0.06 |
| hold-out rnls novel | -16.44 | -0.01 | -0.02 | -0.08 | -0.28 | -0.56 | -0.03 |
| hold-out ratelaws all | -4.30 | +0.00 | +0.01 | +0.04 | +0.05 | +0.00 | +0.02 |
| hold-out ratelaws seen | -4.30 | +0.00 | +0.01 | +0.04 | +0.05 | +0.00 | +0.02 |
| hold-out ratelaws novel |  |  |  |  |  |  |  |
| hold-out ecocat2 all | -11.47 | -0.00 | -0.01 | -0.04 | -0.20 | -0.44 | -0.01 |
| hold-out ecocat2 seen | -5.84 | +0.00 | +0.00 | -0.01 | -0.11 | -0.30 | +0.00 |
| hold-out ecocat2 novel | -22.53 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.04 |
| temporal 2010 all | -10.72 | -0.00 | -0.01 | -0.05 | -0.22 | -0.47 | -0.02 |
| temporal 2010 seen | -8.50 | -0.00 | -0.01 | -0.05 | -0.21 | -0.45 | -0.01 |
| temporal 2010 novel | -31.17 | -0.00 | -0.02 | -0.09 | -0.33 | -0.66 | -0.02 |
| temporal 2015 all | -11.24 | -0.00 | -0.01 | -0.06 | -0.24 | -0.50 | -0.02 |
| temporal 2015 seen | -9.50 | -0.00 | -0.01 | -0.06 | -0.23 | -0.49 | -0.02 |
| temporal 2015 novel | -34.78 | +0.00 | -0.01 | -0.08 | -0.32 | -0.65 | -0.02 |
| temporal 2020 all | -11.45 | -0.00 | -0.02 | -0.07 | -0.26 | -0.54 | -0.02 |
| temporal 2020 seen | -10.40 | -0.01 | -0.02 | -0.07 | -0.26 | -0.53 | -0.02 |
| temporal 2020 novel | -35.63 | -0.00 | -0.02 | -0.08 | -0.33 | -0.65 | -0.02 |
| mechanisms heldout:enzyme all (circular) | -7.67 | +0.45 | +0.82 | +1.38 | +2.03 | +2.38 | +0.91 |
| mechanisms heldout:enzyme novel (circular) | -15.33 | +0.34 | +0.76 | +1.50 | +2.39 | +2.84 | +0.87 |
| mechanisms heldout:compartment all (circular) | -5.85 | +0.22 | +0.37 | +0.66 | +1.10 | +1.36 | +0.41 |
| mechanisms heldout:compartment novel (circular) | -12.92 | +1.20 | +1.72 | +2.46 | +3.26 | +3.64 | +1.84 |
| mechanisms heldout:temperature all (circular) | -20.72 | +12.36 | +13.29 | +14.39 | +15.43 | +15.93 | +13.49 |
| mechanisms heldout:temperature novel (circular) | -23.90 | +15.15 | +16.18 | +17.34 | +18.42 | +18.93 | +16.39 |
| mechanisms heldout:foraging all (circular) | -9.03 | +0.27 | +0.46 | +0.76 | +1.14 | +1.36 | +0.51 |
| mechanisms heldout:foraging novel (circular) | -24.42 | +0.83 | +1.35 | +2.12 | +2.98 | +3.43 | +1.47 |
| mechanisms base0:enzyme all (circular) | -6.28 | +0.41 | +0.74 | +1.22 | +1.79 | +2.11 | +0.82 |
| mechanisms base0:enzyme novel (circular) | -14.79 | +0.37 | +0.82 | +1.60 | +2.52 | +2.98 | +0.94 |
| mechanisms base0:compartment all (circular) | -5.46 | +0.14 | +0.29 | +0.59 | +1.05 | +1.33 | +0.33 |
| mechanisms base0:compartment novel (circular) | -11.00 | +0.69 | +1.09 | +1.73 | +2.46 | +2.82 | +1.19 |
| mechanisms base0:temperature all (circular) | -18.59 | +10.42 | +11.36 | +12.44 | +13.49 | +13.98 | +11.55 |
| mechanisms base0:temperature novel (circular) | -22.62 | +14.03 | +15.06 | +16.22 | +17.30 | +17.80 | +15.27 |
| mechanisms base0:foraging all (circular) | -6.34 | +0.24 | +0.39 | +0.63 | +0.95 | +1.15 | +0.43 |
| mechanisms base0:foraging novel (circular) | -21.12 | +1.35 | +2.11 | +3.10 | +4.09 | +4.58 | +2.28 |

### P_lit = fnprior_kn (LOSO lambda 0.1480)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -8.88 | +0.06 | +0.09 | +0.14 | +0.10 | -0.06 | +0.15 |
| LOSO seen pairs | -6.44 | +0.05 | +0.09 | +0.15 | +0.14 | -0.00 |  |
| LOSO novel pairs | -21.95 | +0.24 | +0.28 | +0.29 | +0.14 | -0.14 |  |
| hold-out all all | -6.97 | +0.05 | +0.10 | +0.20 | +0.28 | +0.22 | +0.23 |
| hold-out all seen | -5.90 | +0.06 | +0.11 | +0.22 | +0.33 | +0.30 | +0.27 |
| hold-out all novel | -19.55 | -0.01 | -0.03 | -0.10 | -0.35 | -0.69 | -0.16 |
| hold-out rnls all | -8.23 | +0.14 | +0.19 | +0.25 | +0.22 | +0.06 | +0.26 |
| hold-out rnls seen | -7.21 | +0.16 | +0.22 | +0.30 | +0.29 | +0.15 | +0.32 |
| hold-out rnls novel | -16.50 | -0.01 | -0.03 | -0.10 | -0.35 | -0.68 | -0.16 |
| hold-out ratelaws all | -5.27 | +0.03 | +0.08 | +0.21 | +0.38 | +0.39 | +0.27 |
| hold-out ratelaws seen | -5.27 | +0.03 | +0.08 | +0.21 | +0.38 | +0.39 | +0.27 |
| hold-out ratelaws novel |  |  |  |  |  |  |  |
| hold-out ecocat2 all | -11.86 | +0.03 | +0.05 | +0.07 | -0.02 | -0.22 | +0.06 |
| hold-out ecocat2 seen | -7.33 | +0.04 | +0.09 | +0.16 | +0.16 | +0.02 | +0.18 |
| hold-out ecocat2 novel | -20.77 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.16 |
| temporal 2010 all | -13.03 | +0.01 | +0.02 | +0.01 | -0.12 | -0.35 | -0.01 |
| temporal 2010 seen | -10.75 | +0.01 | +0.02 | +0.01 | -0.10 | -0.31 | -0.00 |
| temporal 2010 novel | -34.06 | +0.01 | -0.01 | -0.08 | -0.32 | -0.64 | -0.13 |
| temporal 2015 all | -14.04 | +0.01 | +0.02 | -0.00 | -0.14 | -0.39 | -0.03 |
| temporal 2015 seen | -12.20 | +0.01 | +0.02 | +0.00 | -0.13 | -0.37 | -0.02 |
| temporal 2015 novel | -38.90 | +0.02 | +0.01 | -0.06 | -0.30 | -0.63 | -0.11 |
| temporal 2020 all | -14.48 | +0.01 | +0.01 | -0.02 | -0.19 | -0.45 | -0.06 |
| temporal 2020 seen | -13.43 | +0.01 | +0.01 | -0.02 | -0.18 | -0.44 | -0.05 |
| temporal 2020 novel | -38.75 | +0.02 | +0.00 | -0.06 | -0.30 | -0.62 | -0.11 |
| mechanisms heldout:enzyme all (circular) | -8.48 | +0.75 | +1.22 | +1.90 | +2.69 | +3.11 | +2.16 |
| mechanisms heldout:enzyme novel (circular) | -15.65 | +0.44 | +0.92 | +1.73 | +2.66 | +3.14 | +2.05 |
| mechanisms heldout:compartment all (circular) | -7.38 | +0.71 | +1.08 | +1.65 | +2.35 | +2.72 | +1.88 |
| mechanisms heldout:compartment novel (circular) | -15.46 | +2.80 | +3.66 | +4.67 | +5.59 | +6.01 | +5.00 |
| mechanisms heldout:temperature all (circular) | -25.19 | +16.61 | +17.64 | +18.80 | +19.89 | +20.39 | +19.19 |
| mechanisms heldout:temperature novel (circular) | -28.57 | +19.69 | +20.78 | +21.98 | +23.08 | +23.59 | +22.37 |
| mechanisms heldout:foraging all (circular) | -10.10 | +0.52 | +0.83 | +1.32 | +1.95 | +2.29 | +1.53 |
| mechanisms heldout:foraging novel (circular) | -25.68 | +1.51 | +2.24 | +3.20 | +4.18 | +4.66 | +3.54 |
| mechanisms base0:enzyme all (circular) | -7.20 | +0.70 | +1.13 | +1.76 | +2.52 | +2.93 | +2.01 |
| mechanisms base0:enzyme novel (circular) | -15.08 | +0.49 | +0.99 | +1.83 | +2.78 | +3.25 | +2.15 |
| mechanisms base0:compartment all (circular) | -7.10 | +0.77 | +1.17 | +1.75 | +2.45 | +2.83 | +1.98 |
| mechanisms base0:compartment novel (circular) | -14.85 | +3.17 | +4.09 | +5.12 | +6.05 | +6.46 | +5.46 |
| mechanisms base0:temperature all (circular) | -23.99 | +15.60 | +16.63 | +17.79 | +18.87 | +19.38 | +18.17 |
| mechanisms base0:temperature novel (circular) | -28.43 | +19.71 | +20.80 | +22.00 | +23.10 | +23.61 | +22.39 |
| mechanisms base0:foraging all (circular) | -7.46 | +0.44 | +0.71 | +1.15 | +1.76 | +2.10 | +1.34 |
| mechanisms base0:foraging novel (circular) | -22.47 | +2.25 | +3.19 | +4.33 | +5.40 | +5.91 | +4.71 |

### P_lit = tree_ad3 (LOSO lambda 0.0189)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -7.69 | +0.02 | +0.02 | +0.00 | -0.13 | -0.34 | +0.02 |
| LOSO seen pairs | -4.60 | +0.00 | -0.00 | -0.02 | -0.14 | -0.34 |  |
| LOSO novel pairs | -22.28 | +0.12 | +0.15 | +0.16 | +0.02 | -0.24 |  |
| hold-out all all | -5.58 | -0.00 | -0.01 | -0.03 | -0.13 | -0.30 | -0.00 |
| hold-out all seen | -4.06 | -0.00 | -0.00 | -0.02 | -0.12 | -0.27 | -0.00 |
| hold-out all novel | -23.46 | -0.01 | -0.03 | -0.10 | -0.33 | -0.65 | -0.02 |
| hold-out rnls all | -6.37 | +0.00 | -0.00 | -0.02 | -0.15 | -0.36 | -0.00 |
| hold-out rnls seen | -4.86 | +0.00 | +0.00 | -0.02 | -0.14 | -0.34 | +0.00 |
| hold-out rnls novel | -18.66 | -0.01 | -0.02 | -0.08 | -0.27 | -0.54 | -0.01 |
| hold-out ratelaws all | -3.61 | -0.00 | -0.01 | -0.03 | -0.11 | -0.24 | -0.00 |
| hold-out ratelaws seen | -3.61 | -0.00 | -0.01 | -0.03 | -0.11 | -0.24 | -0.00 |
| hold-out ratelaws novel |  |  |  |  |  |  |  |
| hold-out ecocat2 all | -12.09 | -0.00 | -0.01 | -0.05 | -0.20 | -0.44 | -0.01 |
| hold-out ecocat2 seen | -5.33 | +0.00 | -0.00 | -0.02 | -0.12 | -0.32 | +0.00 |
| hold-out ecocat2 novel | -25.38 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.02 |
| temporal 2010 all | -7.28 | -0.00 | -0.01 | -0.06 | -0.24 | -0.50 | -0.01 |
| temporal 2010 seen | -5.25 | -0.00 | -0.01 | -0.06 | -0.23 | -0.48 | -0.01 |
| temporal 2010 novel | -26.07 | +0.00 | -0.01 | -0.07 | -0.31 | -0.63 | -0.00 |
| temporal 2015 all | -7.18 | -0.00 | -0.02 | -0.07 | -0.25 | -0.52 | -0.01 |
| temporal 2015 seen | -5.56 | -0.00 | -0.02 | -0.07 | -0.25 | -0.51 | -0.01 |
| temporal 2015 novel | -29.15 | +0.01 | -0.01 | -0.07 | -0.31 | -0.64 | +0.00 |
| temporal 2020 all | -6.99 | -0.01 | -0.02 | -0.07 | -0.27 | -0.55 | -0.01 |
| temporal 2020 seen | -6.00 | -0.01 | -0.02 | -0.07 | -0.27 | -0.55 | -0.01 |
| temporal 2020 novel | -30.03 | +0.01 | -0.01 | -0.08 | -0.32 | -0.65 | -0.00 |
| mechanisms heldout:enzyme all (circular) | -7.41 | +0.58 | +0.92 | +1.41 | +1.96 | +2.25 | +0.76 |
| mechanisms heldout:enzyme novel (circular) | -17.12 | +1.64 | +2.46 | +3.43 | +4.36 | +4.79 | +2.10 |
| mechanisms heldout:compartment all (circular) | -5.93 | +0.35 | +0.50 | +0.78 | +1.20 | +1.46 | +0.43 |
| mechanisms heldout:compartment novel (circular) | -12.97 | +1.92 | +2.39 | +2.98 | +3.58 | +3.86 | +2.19 |
| mechanisms heldout:temperature all (circular) | -29.82 | +21.48 | +22.41 | +23.50 | +24.54 | +25.04 | +22.01 |
| mechanisms heldout:temperature novel (circular) | -35.74 | +26.85 | +27.95 | +29.15 | +30.25 | +30.76 | +27.49 |
| mechanisms heldout:foraging all (circular) | -9.19 | +0.78 | +0.99 | +1.28 | +1.60 | +1.75 | +0.90 |
| mechanisms heldout:foraging novel (circular) | -26.24 | +3.01 | +3.67 | +4.43 | +5.15 | +5.49 | +3.39 |
| mechanisms base0:enzyme all (circular) | -5.86 | +0.42 | +0.69 | +1.09 | +1.56 | +1.82 | +0.56 |
| mechanisms base0:enzyme novel (circular) | -17.24 | +2.00 | +2.94 | +4.05 | +5.07 | +5.55 | +2.54 |
| mechanisms base0:compartment all (circular) | -5.30 | +0.18 | +0.29 | +0.52 | +0.93 | +1.19 | +0.23 |
| mechanisms base0:compartment novel (circular) | -10.23 | +0.95 | +1.23 | +1.63 | +2.09 | +2.30 | +1.10 |
| mechanisms base0:temperature all (circular) | -27.08 | +19.06 | +19.93 | +20.97 | +21.99 | +22.49 | +19.56 |
| mechanisms base0:temperature novel (circular) | -35.49 | +26.76 | +27.86 | +29.06 | +30.16 | +30.67 | +27.39 |
| mechanisms base0:foraging all (circular) | -6.53 | +0.73 | +0.91 | +1.16 | +1.43 | +1.57 | +0.83 |
| mechanisms base0:foraging novel (circular) | -25.55 | +5.14 | +6.21 | +7.40 | +8.48 | +8.99 | +5.76 |

## Lambda curves, pooled weighting, P_mech = A:hpy3_depth@base

Mean log P_lambda per pair: the lambda = 0 column is P_lit alone; the others are differences from it (positive: the mechanism component helps). Mechanism-class rows are circular (see above).

### P_lit = hpy3_depth (LOSO lambda 0.0630)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -8.44 | +0.03 | +0.04 | +0.04 | -0.05 | -0.24 | +0.05 |
| LOSO seen pairs | -5.85 | +0.02 | +0.04 | +0.05 | -0.02 | -0.19 |  |
| LOSO novel pairs | -21.88 | +0.08 | +0.12 | +0.12 | -0.04 | -0.30 |  |
| hold-out all all | -6.43 | +0.03 | +0.04 | +0.06 | +0.02 | -0.10 | +0.05 |
| hold-out all seen | -5.20 | +0.03 | +0.05 | +0.07 | +0.05 | -0.05 | +0.06 |
| hold-out all novel | -20.92 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.07 |
| hold-out rnls all | -7.89 | +0.09 | +0.11 | +0.12 | +0.02 | -0.17 | +0.12 |
| hold-out rnls seen | -6.68 | +0.11 | +0.13 | +0.15 | +0.07 | -0.11 | +0.15 |
| hold-out rnls novel | -17.80 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.06 |
| hold-out ratelaws all | -4.52 | +0.01 | +0.02 | +0.04 | +0.05 | -0.01 | +0.03 |
| hold-out ratelaws seen | -4.52 | +0.01 | +0.02 | +0.04 | +0.05 | -0.01 | +0.03 |
| hold-out ratelaws novel |  |  |  |  |  |  |  |
| hold-out ecocat2 all | -11.86 | +0.04 | +0.05 | +0.04 | -0.10 | -0.33 | +0.05 |
| hold-out ecocat2 seen | -6.62 | +0.07 | +0.10 | +0.11 | +0.03 | -0.15 | +0.11 |
| hold-out ecocat2 novel | -22.17 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.07 |
| temporal 2010 all | -9.45 | -0.00 | -0.01 | -0.06 | -0.23 | -0.50 | -0.03 |
| temporal 2010 seen | -7.48 | -0.00 | -0.01 | -0.05 | -0.22 | -0.48 | -0.03 |
| temporal 2010 novel | -27.62 | -0.00 | -0.02 | -0.09 | -0.33 | -0.66 | -0.05 |
| temporal 2015 all | -10.01 | -0.00 | -0.01 | -0.06 | -0.25 | -0.51 | -0.03 |
| temporal 2015 seen | -8.43 | -0.00 | -0.01 | -0.06 | -0.24 | -0.50 | -0.03 |
| temporal 2015 novel | -31.40 | +0.00 | -0.01 | -0.07 | -0.31 | -0.64 | -0.04 |
| temporal 2020 all | -10.11 | -0.00 | -0.01 | -0.06 | -0.26 | -0.53 | -0.04 |
| temporal 2020 seen | -9.16 | -0.00 | -0.01 | -0.06 | -0.25 | -0.53 | -0.04 |
| temporal 2020 novel | -32.29 | -0.00 | -0.02 | -0.09 | -0.33 | -0.65 | -0.05 |
| mechanisms heldout:enzyme all (circular) | -7.81 | +0.56 | +0.98 | +1.57 | +2.22 | +2.56 | +1.32 |
| mechanisms heldout:enzyme novel (circular) | -16.34 | +0.76 | +1.39 | +2.33 | +3.33 | +3.82 | +1.94 |
| mechanisms heldout:compartment all (circular) | -6.27 | +0.27 | +0.47 | +0.82 | +1.34 | +1.66 | +0.66 |
| mechanisms heldout:compartment novel (circular) | -13.27 | +1.30 | +1.91 | +2.70 | +3.51 | +3.89 | +2.39 |
| mechanisms heldout:temperature all (circular) | -30.34 | +21.65 | +22.74 | +23.94 | +25.04 | +25.55 | +23.48 |
| mechanisms heldout:temperature novel (circular) | -34.71 | +25.83 | +26.93 | +28.13 | +29.23 | +29.74 | +27.67 |
| mechanisms heldout:foraging all (circular) | -9.75 | +0.82 | +1.10 | +1.48 | +1.89 | +2.10 | +1.32 |
| mechanisms heldout:foraging novel (circular) | -27.84 | +3.16 | +4.11 | +5.23 | +6.30 | +6.80 | +4.79 |
| mechanisms base0:enzyme all (circular) | -6.22 | +0.46 | +0.80 | +1.29 | +1.83 | +2.12 | +1.09 |
| mechanisms base0:enzyme novel (circular) | -15.55 | +0.70 | +1.31 | +2.23 | +3.23 | +3.72 | +1.85 |
| mechanisms base0:compartment all (circular) | -5.87 | +0.22 | +0.41 | +0.78 | +1.32 | +1.65 | +0.62 |
| mechanisms base0:compartment novel (circular) | -11.35 | +0.82 | +1.31 | +1.98 | +2.71 | +3.06 | +1.71 |
| mechanisms base0:temperature all (circular) | -28.29 | +19.78 | +20.86 | +22.06 | +23.16 | +23.67 | +21.60 |
| mechanisms base0:temperature novel (circular) | -34.17 | +25.43 | +26.53 | +27.74 | +28.83 | +29.35 | +27.27 |
| mechanisms base0:foraging all (circular) | -6.55 | +0.53 | +0.71 | +0.95 | +1.24 | +1.41 | +0.85 |
| mechanisms base0:foraging novel (circular) | -23.86 | +3.63 | +4.59 | +5.72 | +6.80 | +7.30 | +5.28 |

### P_lit = fnprior_kn (LOSO lambda 0.1750)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -9.37 | +0.10 | +0.15 | +0.23 | +0.21 | +0.06 | +0.24 |
| LOSO seen pairs | -6.85 | +0.08 | +0.15 | +0.24 | +0.25 | +0.12 |  |
| LOSO novel pairs | -22.67 | +0.28 | +0.33 | +0.34 | +0.19 | -0.07 |  |
| hold-out all all | -7.39 | +0.07 | +0.11 | +0.20 | +0.27 | +0.20 | +0.25 |
| hold-out all seen | -6.26 | +0.07 | +0.13 | +0.23 | +0.32 | +0.28 | +0.28 |
| hold-out all novel | -20.68 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.19 |
| hold-out rnls all | -8.92 | +0.20 | +0.26 | +0.34 | +0.32 | +0.16 | +0.35 |
| hold-out rnls seen | -7.85 | +0.22 | +0.30 | +0.39 | +0.40 | +0.26 | +0.42 |
| hold-out rnls novel | -17.68 | -0.01 | -0.03 | -0.10 | -0.35 | -0.69 | -0.19 |
| hold-out ratelaws all | -5.49 | +0.02 | +0.06 | +0.17 | +0.30 | +0.31 | +0.24 |
| hold-out ratelaws seen | -5.49 | +0.02 | +0.06 | +0.17 | +0.30 | +0.31 | +0.24 |
| hold-out ratelaws novel |  |  |  |  |  |  |  |
| hold-out ecocat2 all | -12.71 | +0.08 | +0.12 | +0.15 | +0.08 | -0.13 | +0.14 |
| hold-out ecocat2 seen | -8.05 | +0.12 | +0.19 | +0.29 | +0.29 | +0.16 | +0.31 |
| hold-out ecocat2 novel | -21.88 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.19 |
| temporal 2010 all | -12.35 | +0.02 | +0.02 | -0.01 | -0.15 | -0.39 | -0.05 |
| temporal 2010 seen | -10.19 | +0.02 | +0.02 | +0.00 | -0.13 | -0.36 | -0.04 |
| temporal 2010 novel | -32.24 | +0.01 | -0.00 | -0.07 | -0.31 | -0.63 | -0.15 |
| temporal 2015 all | -13.23 | +0.02 | +0.02 | -0.01 | -0.16 | -0.40 | -0.05 |
| temporal 2015 seen | -11.52 | +0.02 | +0.02 | -0.00 | -0.15 | -0.39 | -0.04 |
| temporal 2015 novel | -36.49 | +0.03 | +0.02 | -0.05 | -0.29 | -0.61 | -0.13 |
| temporal 2020 all | -13.34 | +0.01 | +0.01 | -0.02 | -0.18 | -0.44 | -0.07 |
| temporal 2020 seen | -12.37 | +0.01 | +0.01 | -0.02 | -0.18 | -0.43 | -0.07 |
| temporal 2020 novel | -35.84 | +0.02 | +0.00 | -0.06 | -0.30 | -0.63 | -0.15 |
| mechanisms heldout:enzyme all (circular) | -8.59 | +0.79 | +1.29 | +2.00 | +2.80 | +3.22 | +2.39 |
| mechanisms heldout:enzyme novel (circular) | -16.77 | +0.93 | +1.67 | +2.70 | +3.75 | +4.24 | +3.23 |
| mechanisms heldout:compartment all (circular) | -7.53 | +0.81 | +1.20 | +1.80 | +2.50 | +2.87 | +2.14 |
| mechanisms heldout:compartment novel (circular) | -15.74 | +2.97 | +3.82 | +4.81 | +5.74 | +6.17 | +5.28 |
| mechanisms heldout:temperature all (circular) | -32.06 | +23.36 | +24.45 | +25.65 | +26.75 | +27.26 | +26.21 |
| mechanisms heldout:temperature novel (circular) | -36.29 | +27.41 | +28.50 | +29.71 | +30.81 | +31.32 | +30.27 |
| mechanisms heldout:foraging all (circular) | -10.77 | +0.92 | +1.31 | +1.90 | +2.59 | +2.96 | +2.23 |
| mechanisms heldout:foraging novel (circular) | -28.07 | +3.25 | +4.26 | +5.43 | +6.52 | +7.02 | +5.98 |
| mechanisms base0:enzyme all (circular) | -7.20 | +0.69 | +1.13 | +1.77 | +2.53 | +2.94 | +2.13 |
| mechanisms base0:enzyme novel (circular) | -15.96 | +0.84 | +1.56 | +2.58 | +3.62 | +4.12 | +3.10 |
| mechanisms base0:compartment all (circular) | -7.30 | +0.91 | +1.33 | +1.94 | +2.64 | +3.02 | +2.28 |
| mechanisms base0:compartment novel (circular) | -15.27 | +3.43 | +4.35 | +5.38 | +6.31 | +6.73 | +5.86 |
| mechanisms base0:temperature all (circular) | -30.56 | +22.04 | +23.13 | +24.34 | +25.43 | +25.94 | +24.89 |
| mechanisms base0:temperature novel (circular) | -36.21 | +27.48 | +28.58 | +29.78 | +30.88 | +31.39 | +30.34 |
| mechanisms base0:foraging all (circular) | -7.80 | +0.61 | +0.91 | +1.41 | +2.06 | +2.42 | +1.72 |
| mechanisms base0:foraging novel (circular) | -23.92 | +3.57 | +4.59 | +5.76 | +6.85 | +7.36 | +6.31 |

### P_lit = tree_ad3 (LOSO lambda 0.0300)

| set | lambda 0 | lambda 0.01 | lambda 0.03 | lambda 0.1 | lambda 0.3 | lambda 0.5 | at LOSO lambda |
|---|---|---|---|---|---|---|---|
| LOSO objective (all pairs) | -7.61 | +0.03 | +0.03 | +0.01 | -0.11 | -0.32 | +0.03 |
| LOSO seen pairs | -4.90 | +0.02 | +0.02 | +0.01 | -0.10 | -0.29 |  |
| LOSO novel pairs | -20.55 | +0.07 | +0.08 | +0.06 | -0.10 | -0.38 |  |
| hold-out all all | -5.71 | +0.01 | +0.01 | -0.00 | -0.10 | -0.27 | +0.01 |
| hold-out all seen | -4.37 | +0.01 | +0.02 | +0.01 | -0.08 | -0.24 | +0.02 |
| hold-out all novel | -21.58 | -0.01 | -0.03 | -0.10 | -0.35 | -0.68 | -0.03 |
| hold-out rnls all | -6.96 | +0.03 | +0.04 | +0.04 | -0.06 | -0.26 | +0.04 |
| hold-out rnls seen | -5.68 | +0.04 | +0.05 | +0.06 | -0.03 | -0.21 | +0.05 |
| hold-out rnls novel | -17.39 | -0.01 | -0.03 | -0.10 | -0.34 | -0.66 | -0.03 |
| hold-out ratelaws all | -3.69 | -0.00 | -0.01 | -0.03 | -0.12 | -0.26 | -0.01 |
| hold-out ratelaws seen | -3.69 | -0.00 | -0.01 | -0.03 | -0.12 | -0.26 | -0.01 |
| hold-out ratelaws novel |  |  |  |  |  |  |  |
| hold-out ecocat2 all | -11.87 | +0.05 | +0.06 | +0.05 | -0.09 | -0.32 | +0.06 |
| hold-out ecocat2 seen | -6.08 | +0.07 | +0.11 | +0.13 | +0.05 | -0.13 | +0.11 |
| hold-out ecocat2 novel | -23.25 | -0.01 | -0.03 | -0.11 | -0.36 | -0.69 | -0.03 |
| temporal 2010 all | -6.70 | -0.00 | -0.01 | -0.06 | -0.25 | -0.52 | -0.01 |
| temporal 2010 seen | -4.78 | -0.00 | -0.01 | -0.06 | -0.24 | -0.51 | -0.01 |
| temporal 2010 novel | -24.34 | -0.00 | -0.02 | -0.09 | -0.32 | -0.65 | -0.02 |
| temporal 2015 all | -6.58 | -0.00 | -0.01 | -0.06 | -0.25 | -0.53 | -0.01 |
| temporal 2015 seen | -5.03 | -0.00 | -0.01 | -0.06 | -0.25 | -0.52 | -0.01 |
| temporal 2015 novel | -27.64 | +0.00 | -0.01 | -0.08 | -0.32 | -0.65 | -0.01 |
| temporal 2020 all | -6.30 | -0.01 | -0.02 | -0.07 | -0.27 | -0.55 | -0.02 |
| temporal 2020 seen | -5.35 | -0.01 | -0.02 | -0.07 | -0.27 | -0.55 | -0.02 |
| temporal 2020 novel | -28.24 | -0.00 | -0.02 | -0.09 | -0.33 | -0.66 | -0.02 |
| mechanisms heldout:enzyme all (circular) | -7.00 | +0.34 | +0.63 | +1.08 | +1.60 | +1.87 | +0.63 |
| mechanisms heldout:enzyme novel (circular) | -15.90 | +0.75 | +1.37 | +2.24 | +3.14 | +3.57 | +1.37 |
| mechanisms heldout:compartment all (circular) | -6.34 | +0.24 | +0.42 | +0.79 | +1.35 | +1.70 | +0.42 |
| mechanisms heldout:compartment novel (circular) | -12.50 | +1.17 | +1.59 | +2.16 | +2.80 | +3.13 | +1.59 |
| mechanisms heldout:temperature all (circular) | -28.65 | +19.96 | +21.05 | +22.25 | +23.35 | +23.86 | +21.05 |
| mechanisms heldout:temperature novel (circular) | -33.21 | +24.32 | +25.42 | +26.62 | +27.72 | +28.23 | +25.42 |
| mechanisms heldout:foraging all (circular) | -8.71 | +0.54 | +0.76 | +1.05 | +1.35 | +1.46 | +0.76 |
| mechanisms heldout:foraging novel (circular) | -24.35 | +1.96 | +2.55 | +3.23 | +3.83 | +4.06 | +2.55 |
| mechanisms base0:enzyme all (circular) | -5.48 | +0.26 | +0.48 | +0.84 | +1.27 | +1.49 | +0.48 |
| mechanisms base0:enzyme novel (circular) | -15.82 | +0.94 | +1.67 | +2.66 | +3.65 | +4.12 | +1.67 |
| mechanisms base0:compartment all (circular) | -5.75 | +0.14 | +0.28 | +0.61 | +1.16 | +1.50 | +0.28 |
| mechanisms base0:compartment novel (circular) | -10.32 | +0.61 | +0.84 | +1.23 | +1.74 | +2.03 | +0.84 |
| mechanisms base0:temperature all (circular) | -26.52 | +18.01 | +19.10 | +20.30 | +21.40 | +21.91 | +19.10 |
| mechanisms base0:temperature novel (circular) | -32.96 | +24.22 | +25.32 | +26.53 | +27.63 | +28.14 | +25.32 |
| mechanisms base0:foraging all (circular) | -6.17 | +0.51 | +0.70 | +0.95 | +1.21 | +1.32 | +0.70 |
| mechanisms base0:foraging novel (circular) | -23.68 | +3.40 | +4.40 | +5.55 | +6.63 | +7.13 | +4.40 |

## P_mech variants at lambda = 0.1 (equal weighting)

Change in mean log P per pair from P_lit alone. LOSO: the objective; hold-out: all hold-outs pooled; temporal: 2015; mechanisms: the held-out generator setting, all classes pooled over pairs (circular).

| P_lit | P_mech | LOSO | LOSO novel | hold-out seen | hold-out novel | ecocat2 novel | temporal 2015 seen | temporal 2015 novel | mechanisms heldout |
|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | A:hpy2@base | +0.09 | +0.27 | -0.04 | -0.07 | -0.11 | -0.06 | +0.03 | +0.56 |
| hpy3_depth | A:hpy3_depth@base | +0.01 | +0.08 | +0.04 | -0.10 | -0.11 | -0.06 | -0.08 | +1.61 |
| hpy3_depth | B | +0.38 | +1.62 | -0.04 | +1.48 | +1.46 | -0.03 | +0.96 | -0.00 |
| hpy3_depth | Bref | +0.36 | +1.62 | -0.03 | +1.45 | +1.36 | -0.03 | +1.10 | -0.03 |
| hpy3_depth | A:hpy2@small | +0.09 | +0.28 | -0.03 | -0.07 | -0.11 | -0.06 | +0.03 | +0.50 |
| hpy3_depth | A:hpy3_depth@small | +0.02 | +0.02 | +0.08 | -0.10 | -0.11 | -0.05 | -0.09 | +1.36 |
| hpy3_depth | A:hpy2@probs | +0.08 | +0.27 | -0.04 | -0.08 | -0.11 | -0.06 | +0.02 | +0.62 |
| hpy3_depth | A:hpy3_depth@probs | +0.00 | +0.06 | +0.08 | -0.09 | -0.11 | -0.06 | -0.08 | +1.68 |
| fnprior_kn | A:hpy2@base | +0.02 | +0.05 | -0.01 | +0.02 | -0.11 | -0.05 | -0.06 | +0.91 |
| fnprior_kn | A:hpy3_depth@base | +0.14 | +0.29 | +0.22 | -0.10 | -0.11 | +0.00 | -0.06 | +2.48 |
| fnprior_kn | B | +0.06 | +0.30 | -0.00 | +0.04 | -0.00 | -0.01 | +0.56 | +0.06 |
| fnprior_kn | Bref | +0.06 | +0.34 | +0.00 | +0.06 | +0.01 | -0.02 | +0.69 | +0.01 |
| fnprior_kn | A:hpy2@small | +0.04 | +0.05 | +0.01 | +0.05 | -0.11 | -0.04 | -0.06 | +0.83 |
| fnprior_kn | A:hpy3_depth@small | +0.16 | +0.21 | +0.30 | -0.11 | -0.11 | +0.02 | -0.08 | +2.20 |
| fnprior_kn | A:hpy2@probs | +0.01 | +0.07 | -0.01 | +0.00 | -0.11 | -0.05 | -0.07 | +0.99 |
| fnprior_kn | A:hpy3_depth@probs | +0.14 | +0.30 | +0.29 | -0.10 | -0.11 | +0.00 | -0.05 | +2.58 |
| tree_ad3 | A:hpy2@base | +0.10 | +0.62 | -0.05 | +0.06 | -0.10 | -0.06 | +0.03 | +1.19 |
| tree_ad3 | A:hpy3_depth@base | +0.00 | +0.16 | -0.02 | -0.10 | -0.11 | -0.07 | -0.07 | +2.27 |
| tree_ad3 | B | +0.33 | +1.99 | -0.05 | +2.70 | +3.01 | -0.05 | +0.68 | +0.38 |
| tree_ad3 | Bref | +0.32 | +1.95 | -0.05 | +2.47 | +2.66 | -0.05 | +0.75 | +0.19 |
| tree_ad3 | A:hpy2@small | +0.09 | +0.53 | -0.05 | +0.03 | -0.11 | -0.06 | +0.03 | +0.96 |
| tree_ad3 | A:hpy3_depth@small | +0.00 | +0.06 | -0.00 | -0.09 | -0.11 | -0.06 | -0.10 | +1.83 |
| tree_ad3 | A:hpy2@probs | +0.11 | +0.73 | -0.06 | +0.06 | -0.10 | -0.06 | +0.03 | +1.30 |
| tree_ad3 | A:hpy3_depth@probs | -0.00 | +0.18 | -0.01 | -0.09 | -0.11 | -0.07 | -0.07 | +2.34 |

## Variant B alone: hpy2_src with and without the mechanism source

Mean log P per pair, all / seen / novel. Bref is the reference refit on the same literature training list (the difference B - Bref is the effect of the mechanism source); the original hpy2_src fit of each run is shown for the Monte Carlo spread between refits.

### equal weighting

| set | B | Bref | B - Bref (all / seen / novel) | original fit |
|---|---|---|---|---|
| LOSO objective | -8.96 | -8.98 | +0.02 | |
| holdout:all | -7.18 / -6.07 / -20.24 | -7.15 / -6.04 / -20.26 | -0.03 / -0.03 / +0.02 | -7.71 |
| holdout:rnls | -8.49 / -7.48 / -16.74 | -8.62 / -7.65 / -16.59 | +0.13 / +0.17 / -0.14 | -9.67 |
| holdout:ratelaws | -5.39 / -5.39 /  | -5.31 / -5.31 /  | -0.08 / -0.08 /  | -5.51 |
| holdout:ecocat2 | -12.36 / -7.64 / -21.64 | -12.33 / -7.55 / -21.72 | -0.03 / -0.09 / +0.09 | -13.69 |
| temporal:2010 | -14.13 / -11.86 / -35.14 | -13.60 / -11.39 / -34.00 | -0.53 / -0.46 / -1.14 | -14.34 |
| temporal:2015 | -14.79 / -13.00 / -39.06 | -15.06 / -13.28 / -39.25 | +0.28 / +0.28 / +0.18 | -15.77 |
| temporal:2020 | -15.28 / -14.15 / -41.29 | -15.35 / -14.23 / -41.03 | +0.07 / +0.08 / -0.26 | -16.91 |
| mechtest:heldout:enzyme | -8.14 / -6.79 / -15.09 | -8.19 / -6.76 / -15.52 | +0.05 / -0.02 / +0.43 |  |
| mechtest:heldout:compartment | -7.80 / -6.40 / -16.07 | -8.02 / -6.48 / -17.02 | +0.21 / +0.09 / +0.95 |  |
| mechtest:heldout:temperature | -24.33 / -11.56 / -27.54 | -27.61 / -13.17 / -31.25 | +3.28 / +1.61 / +3.70 |  |
| mechtest:heldout:foraging | -9.42 / -5.02 / -23.91 | -9.91 / -5.17 / -25.55 | +0.49 / +0.15 / +1.64 |  |
| mechtest:base0:enzyme | -6.87 / -6.31 / -14.56 | -6.94 / -6.36 / -14.84 | +0.07 / +0.06 / +0.29 |  |
| mechtest:base0:compartment | -7.44 / -6.34 / -15.20 | -7.69 / -6.48 / -16.23 | +0.25 / +0.14 / +1.03 |  |
| mechtest:base0:temperature | -23.30 / -12.85 / -27.56 | -26.45 / -14.77 / -31.21 | +3.15 / +1.92 / +3.65 |  |
| mechtest:base0:foraging | -6.97 / -4.89 / -21.06 | -7.24 / -5.09 / -21.78 | +0.27 / +0.20 / +0.72 |  |

### pooled weighting

| set | B | Bref | B - Bref (all / seen / novel) | original fit |
|---|---|---|---|---|
| LOSO objective | -9.06 | -9.23 | +0.17 | |
| holdout:all | -7.15 / -6.11 / -19.40 | -7.51 / -6.42 / -20.24 | +0.35 / +0.31 / +0.84 | -7.64 |
| holdout:rnls | -8.50 / -7.59 / -15.97 | -8.99 / -8.03 / -16.81 | +0.49 / +0.44 / +0.84 | -9.13 |
| holdout:ratelaws | -5.38 / -5.38 /  | -5.63 / -5.63 /  | +0.25 / +0.25 /  | -5.78 |
| holdout:ecocat2 | -12.22 / -7.87 / -20.77 | -12.81 / -8.33 / -21.61 | +0.59 / +0.46 / +0.84 | -12.86 |
| temporal:2010 | -13.10 / -11.04 / -32.03 | -13.46 / -11.40 / -32.46 | +0.36 / +0.36 / +0.43 | -13.55 |
| temporal:2015 | -14.45 / -12.81 / -36.65 | -14.16 / -12.56 / -35.79 | -0.29 / -0.25 / -0.86 | -15.09 |
| temporal:2020 | -15.53 / -14.50 / -39.32 | -15.12 / -14.12 / -38.20 | -0.41 / -0.38 / -1.12 | -15.51 |
| mechtest:heldout:enzyme | -8.16 / -6.88 / -14.72 | -8.44 / -6.98 / -15.92 | +0.28 / +0.10 / +1.20 |  |
| mechtest:heldout:compartment | -8.03 / -6.65 / -16.19 | -9.62 / -8.05 / -18.80 | +1.58 / +1.41 / +2.61 |  |
| mechtest:heldout:temperature | -25.44 / -12.48 / -28.70 | -29.72 / -14.43 / -33.57 | +4.28 / +1.95 / +4.87 |  |
| mechtest:heldout:foraging | -9.63 / -5.51 / -23.23 | -10.01 / -5.22 / -25.83 | +0.38 / -0.29 / +2.59 |  |
| mechtest:base0:enzyme | -7.05 / -6.54 / -14.13 | -7.19 / -6.60 / -15.23 | +0.14 / +0.07 / +1.10 |  |
| mechtest:base0:compartment | -7.82 / -6.67 / -15.96 | -9.42 / -8.10 / -18.77 | +1.60 / +1.43 / +2.81 |  |
| mechtest:base0:temperature | -24.36 / -13.73 / -28.70 | -28.39 / -15.79 / -33.54 | +4.03 / +2.05 / +4.84 |  |
| mechtest:base0:foraging | -7.30 / -5.42 / -19.96 | -7.31 / -5.16 / -21.90 | +0.02 / -0.26 / +1.94 |  |

## Mechanism corpora

Per generator setting and class: mechanisms generated, kept (dropped by reason), distinct forms, forms seen in the literature training data (all 12 sources), and forms in the P_mech training corpora (setting `base`).

| setting | class | x1 | mechanisms | kept | dropped | distinct forms | seen distinct | mechanisms with a seen form | distinct in `base` | mechanisms with a form in `base` |
|---|---|---|---|---|---|---|---|---|---|---|
| base | enzyme | ligand concentration | 20000 | 19999 | no_x 1 | 22 | 9 | 18514 (93%) | 22 | 19999 (100%) |
| base | compartment | time | 20000 | 19012 | oscillatory 846, too_many_consts 142 | 30 | 7 | 16580 (87%) | 30 | 19012 (100%) |
| base | temperature | absolute temperature | 20000 | 5464 | too_many_terms 7808, zero_at_saturation 5078, too_many_consts 1650 | 8 | 2 | 1536 (28%) | 8 | 5464 (100%) |
| base | foraging | prey or predator density | 20000 | 18231 | no_x 1758, too_many_consts 11 | 28 | 10 | 16054 (88%) | 28 | 18231 (100%) |
| small | enzyme | ligand concentration | 20000 | 20000 | none | 15 | 8 | 19588 (98%) | 15 | 20000 (100%) |
| small | compartment | time | 20000 | 19713 | oscillatory 287 | 14 | 7 | 18507 (94%) | 14 | 19713 (100%) |
| small | temperature | absolute temperature | 20000 | 8008 | too_many_terms 5625, zero_at_saturation 4543, too_many_consts 1824 | 8 | 2 | 2310 (29%) | 8 | 8008 (100%) |
| small | foraging | prey or predator density | 20000 | 18182 | no_x 1818 | 21 | 10 | 17598 (97%) | 21 | 18182 (100%) |
| probs | enzyme | ligand concentration | 20000 | 20000 | none | 22 | 9 | 19267 (96%) | 21 | 19996 (100%) |
| probs | compartment | time | 20000 | 18216 | oscillatory 1404, too_many_consts 380 | 31 | 7 | 14367 (79%) | 30 | 18214 (100%) |
| probs | temperature | absolute temperature | 20000 | 3803 | too_many_terms 11250, zero_at_saturation 3135, too_many_consts 1812 | 8 | 2 | 455 (12%) | 8 | 3803 (100%) |
| probs | foraging | prey or predator density | 20000 | 17813 | no_x 2022, too_many_consts 165 | 28 | 10 | 13937 (78%) | 28 | 17813 (100%) |
| heldout | enzyme | ligand concentration | 4000 | 4000 | none | 26 | 9 | 3348 (84%) | 22 | 3990 (100%) |
| heldout | compartment | time | 4000 | 3672 | oscillatory 250, too_many_consts 78 | 38 | 7 | 3138 (85%) | 28 | 3643 (99%) |
| heldout | temperature | absolute temperature | 4000 | 591 | too_many_terms 2385, zero_at_saturation 806, too_many_consts 218 | 8 | 2 | 119 (20%) | 8 | 591 (100%) |
| heldout | foraging | prey or predator density | 4000 | 3673 | no_x 284, too_many_consts 43 | 33 | 10 | 2819 (77%) | 28 | 3353 (91%) |
| base0 | enzyme | ligand concentration | 1000 | 1000 | none | 17 | 8 | 932 (93%) | 17 | 1000 (100%) |
| base0 | compartment | time | 1000 | 947 | oscillatory 45, too_many_consts 8 | 22 | 7 | 830 (88%) | 22 | 947 (100%) |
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

27 distinct novel ecocat2 forms (absent from the 12 training sources); 0 of them occur among the forms of any mechanism class and setting.

## Sensitivity of P_mech to the generator settings

Variant A trained on each setting (`base` is the main one); P_lit = each literature prior, equal weighting. LOSO lambda, and the change from P_lit alone at lambda = 0.1 on the hold-outs (novel pairs), the temporal splits (novel pairs) and the held-out mechanism setting (all pairs; circular).

| P_lit | P_mech | distinct training forms | LOSO lambda | LOSO change | hold-out novel | temporal 2010 / 2015 / 2020 novel | mechanisms heldout |
|---|---|---|---|---|---|---|---|
| hpy3_depth | A:hpy2@base | 80 | 0.0452 | +0.09 | -0.07 | -0.03 / +0.03 / +0.34 | +0.56 |
| hpy3_depth | A:hpy3_depth@base | 80 | 0.0373 | +0.01 | -0.10 | -0.09 / -0.08 / -0.08 | +1.61 |
| hpy3_depth | A:hpy2@small | 50 | 0.0497 | +0.09 | -0.07 | -0.03 / +0.03 / +0.35 | +0.50 |
| hpy3_depth | A:hpy3_depth@small | 50 | 0.0550 | +0.02 | -0.10 | -0.09 / -0.09 / -0.09 | +1.36 |
| hpy3_depth | A:hpy2@probs | 81 | 0.0450 | +0.08 | -0.08 | -0.03 / +0.02 / +0.31 | +0.62 |
| hpy3_depth | A:hpy3_depth@probs | 81 | 0.0308 | +0.00 | -0.09 | -0.08 / -0.08 / -0.08 | +1.68 |
| fnprior_kn | A:hpy2@base | 80 | 0.0308 | +0.02 | +0.02 | -0.08 / -0.06 / +0.02 | +0.91 |
| fnprior_kn | A:hpy3_depth@base | 80 | 0.1480 | +0.14 | -0.10 | -0.08 / -0.06 / -0.06 | +2.48 |
| fnprior_kn | A:hpy2@small | 50 | 0.0474 | +0.04 | +0.05 | -0.07 / -0.06 / +0.05 | +0.83 |
| fnprior_kn | A:hpy3_depth@small | 50 | 0.1611 | +0.16 | -0.11 | -0.09 / -0.08 / -0.07 | +2.20 |
| fnprior_kn | A:hpy2@probs | 81 | 0.0300 | +0.01 | +0.00 | -0.07 / -0.07 / -0.00 | +0.99 |
| fnprior_kn | A:hpy3_depth@probs | 81 | 0.1550 | +0.14 | -0.10 | -0.07 / -0.05 / -0.05 | +2.58 |
| tree_ad3 | A:hpy2@base | 80 | 0.0522 | +0.10 | +0.06 | +0.01 / +0.03 / +0.26 | +1.19 |
| tree_ad3 | A:hpy3_depth@base | 80 | 0.0189 | +0.00 | -0.10 | -0.07 / -0.07 / -0.08 | +2.27 |
| tree_ad3 | A:hpy2@small | 50 | 0.0450 | +0.09 | +0.03 | +0.01 / +0.03 / +0.29 | +0.96 |
| tree_ad3 | A:hpy3_depth@small | 50 | 0.0208 | +0.00 | -0.09 | -0.08 / -0.10 / -0.08 | +1.83 |
| tree_ad3 | A:hpy2@probs | 81 | 0.0600 | +0.11 | +0.06 | +0.02 / +0.03 / +0.24 | +1.30 |
| tree_ad3 | A:hpy3_depth@probs | 81 | 0.0155 | -0.00 | -0.09 | -0.06 / -0.07 / -0.07 | +2.34 |

## Properness

P(finite tree) of the predictive of every P_mech and refit (hsr.treecheck.termination, first and last retained sample): minimum 1.000000 over 78 fits.

## Notes

* **Canonicaliser fix (branch `canon`, merged into `themes` on 2026-12-01; this report uses the canon-mapped corpora).**
  Every key here, literature and mechanism, is canonicalised by the canonicaliser on `themes`. The fix on `canon` removes redundant constants in rank-deficient forms, re-canonicalises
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

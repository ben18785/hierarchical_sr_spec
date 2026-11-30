# Temporal hold-out: do the priors anticipate forms not yet used?

Each prior is trained only on the models published before a cutoff year Y and scored on the model-form pairs of the models published from Y on (raw log P of the form under the prior, mean per pair; no renormalisation). Test pairs are split into forms already used by some model before Y ("seen": the generalised key is in the training set) and forms first used at or after Y ("novel"). Years: the publication year of the paper describing the model where the source records it, otherwise the first submission (hsr/data/model_dates.json; hsr.model_dates). Sources without per-model dates (curvelib, nlmixr2lib) are always in the training set; undated models of dated sources are dropped. Tree priors (fnprior, hpy, hpyv variants) share one space, so their raw scores are comparable; the PCFG grammars generate a different space. Source-aware variants score test forms as a new, unseen source. Per-run tables, including the scores renormalised over the common support: results/grammar/temporal_<Y>_<weighting>/table_v.md.

## Date coverage

| source | dated models | undated models | year from |
|---|---|---|---|
| allodb | 53 | 1 |  |
| biocat | 54 | 0 |  |
| biomodels | 1075 | 0 | publication 1075 |
| biomodels_nc | 531 | 0 | publication 495, first submission 36 |
| cellml | 328 | 19 |  |
| ecocurves | 83 | 0 |  |
| jws | 522 | 151 | undated 121, manuscript 522 |
| modeldb | 778 | 0 | paper 743, name 26, created 9 |
| sabiork | 5057 | 0 |  |
| thermal | 61 | 1 |  |
| curvelib | - | all (always training) | |
| nlmixr2lib | - | all (always training) | |

Coverage counts every model of the corpus file; the year distribution below counts models with at least one form.

## Year distribution (models with forms)

| source | <1990 | 1990-1999 | 2000-2004 | 2005-2009 | 2010-2014 | 2015-2019 | >=2020 | undated |
|---|---|---|---|---|---|---|---|---|
| biomodels | 10 | 57 | 130 | 179 | 286 | 215 | 70 | 0 |
| sabiork | 1040 | 1046 | 1171 | 996 | 358 | 368 | 78 | 0 |
| cellml | 22 | 69 | 93 | 111 | 24 | 6 | 3 | 19 |
| biocat | 47 | 1 | 0 | 0 | 4 | 2 | 0 | 0 |
| biomodels_nc | 5 | 20 | 33 | 73 | 143 | 150 | 107 | 0 |
| thermal | 25 | 8 | 4 | 7 | 6 | 9 | 2 | 1 |
| ecocurves | 24 | 7 | 12 | 15 | 3 | 1 | 21 | 0 |
| modeldb | 12 | 64 | 65 | 119 | 151 | 211 | 156 | 0 |
| allodb | 19 | 12 | 2 | 4 | 6 | 10 | 0 | 1 |
| jws | 10 | 45 | 97 | 117 | 217 | 30 | 6 | 151 |
| all | 1214 | 1329 | 1607 | 1621 | 1198 | 1002 | 443 | 172 |

## Test sets

| cutoff Y | training pairs (pooled) | test models | test pairs | novel pairs | fraction novel | distinct novel forms | test pairs by source |
|---|---|---|---|---|---|---|---|
| 2010 | 17768 | 2643 | 22914 | 2241 | 0.098 | 817 | biomodels 2240, sabiork 1330, cellml 891, biocat 6, biomodels_nc 1928, thermal 24, ecocurves 25, modeldb 15036, allodb 25, jws 1409 |
| 2015 | 25861 | 1445 | 14821 | 1017 | 0.069 | 472 | biomodels 978, sabiork 733, cellml 294, biocat 2, biomodels_nc 1325, thermal 17, ecocurves 22, modeldb 11280, allodb 17, jws 153 |
| 2020 | 34313 | 443 | 6369 | 264 | 0.041 | 215 | biomodels 171, sabiork 119, cellml 115, biomodels_nc 750, thermal 3, ecocurves 21, modeldb 5163, jws 27 |

## Raw log P per test pair (equal source weighting)

all / seen / novel test pairs; rows ordered by the mean over cutoffs of the novel-form score (tree priors first). Zero-probability pairs are left out of the means (counted in the last column).

| prior | family | 2010 all | 2010 seen | 2010 novel | 2015 all | 2015 seen | 2015 novel | 2020 all | 2020 seen | 2020 novel | zero-probability pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tree_ad3 | tree | -7.28 | -5.25 | -26.07 | -7.18 | -5.56 | -29.15 | -6.99 | -6.00 | -30.03 | 0/0/0 |
| form_ad3_depth | tree | -7.43 | -5.24 | -27.61 | -7.30 | -5.56 | -30.95 | -7.09 | -5.99 | -32.39 | 0/0/0 |
| hpy3_depth | tree | -10.72 | -8.50 | -31.17 | -11.24 | -9.50 | -34.78 | -11.45 | -10.40 | -35.63 | 0/0/0 |
| form_ad | tree | -7.75 | -5.24 | -30.87 | -7.61 | -5.56 | -35.40 | -7.25 | -5.99 | -36.39 | 0/0/0 |
| hpy | tree | -13.02 | -10.75 | -34.00 | -14.03 | -12.21 | -38.80 | -14.48 | -13.43 | -38.82 | 0/0/0 |
| hpy2 | tree | -13.02 | -10.75 | -34.00 | -14.03 | -12.20 | -38.81 | -14.48 | -13.43 | -38.81 | 0/0/0 |
| fnprior_kn | tree | -13.03 | -10.75 | -34.06 | -14.04 | -12.20 | -38.90 | -14.48 | -13.43 | -38.75 | 0/0/0 |
| fnprior_kn_tuned | tree | -13.03 | -10.75 | -34.10 | -14.04 | -12.20 | -38.99 | -14.48 | -13.43 | -38.86 | 0/0/0 |
| hpy2_src | tree | -14.34 | -12.07 | -35.28 | -15.77 | -13.93 | -40.68 | -16.91 | -15.62 | -46.74 | 0/0/0 |
| sym0 | tree | -22.23 | -19.28 | -49.46 | -23.74 | -21.45 | -54.89 | -24.71 | -23.27 | -58.07 | 0/0/0 |
| term_root_backoff20 | pcfg | -22.08 | -18.62 | -54.01 | -23.67 | -20.96 | -60.34 | -24.73 | -23.23 | -59.40 | 0/0/0 |
| term_root | pcfg | -22.09 | -18.62 | -54.04 | -23.67 | -20.96 | -60.38 | -24.73 | -23.23 | -59.45 | 0/0/0 |
| term_backoff20 | pcfg | -22.77 | -19.31 | -54.72 | -24.41 | -21.72 | -60.92 | -25.47 | -23.96 | -60.36 | 0/0/0 |
| term | pcfg | -22.77 | -19.31 | -54.74 | -24.41 | -21.72 | -60.95 | -25.47 | -23.96 | -60.42 | 0/0/0 |
| position_backoff20 | pcfg | -23.05 | -19.60 | -54.95 | -24.72 | -22.06 | -60.90 | -25.79 | -24.28 | -60.87 | 0/0/0 |
| position | pcfg | -23.05 | -19.60 | -54.97 | -24.72 | -22.06 | -60.91 | -25.79 | -24.27 | -60.87 | 0/0/0 |
| parent_backoff20 | pcfg | -24.42 | -20.91 | -56.77 | -26.11 | -23.39 | -63.09 | -27.30 | -25.76 | -62.93 | 0/0/0 |
| parent | pcfg | -24.42 | -20.91 | -56.78 | -26.11 | -23.39 | -63.10 | -27.30 | -25.76 | -62.95 | 0/0/0 |
| cf | pcfg | -25.14 | -21.60 | -57.75 | -26.98 | -24.25 | -63.94 | -28.25 | -26.62 | -65.95 | 0/0/0 |
| default_prior | pcfg | -29.21 | -25.21 | -66.11 | -31.46 | -28.44 | -72.40 | -32.94 | -31.02 | -77.25 | 0/0/0 |

Rank of each tree prior on novel forms (equal; 1 = highest log P):

| prior | 2010 seen | 2010 novel | 2015 seen | 2015 novel | 2020 seen | 2020 novel |
|---|---|---|---|---|---|---|
| tree_ad3 | 3 | 1 | 3 | 1 | 3 | 1 |
| form_ad3_depth | 1 | 2 | 1 | 2 | 1 | 2 |
| hpy3_depth | 4 | 4 | 4 | 3 | 4 | 3 |
| form_ad | 2 | 3 | 2 | 4 | 2 | 4 |
| hpy | 8 | 5 | 8 | 5 | 8 | 7 |
| hpy2 | 6 | 6 | 6 | 6 | 7 | 6 |
| fnprior_kn | 7 | 7 | 7 | 7 | 6 | 5 |
| fnprior_kn_tuned | 5 | 8 | 5 | 8 | 5 | 8 |
| hpy2_src | 9 | 9 | 9 | 9 | 9 | 9 |
| sym0 | 10 | 10 | 10 | 10 | 10 | 10 |

## Raw log P per test pair (pooled source weighting)

all / seen / novel test pairs; rows ordered by the mean over cutoffs of the novel-form score (tree priors first). Zero-probability pairs are left out of the means (counted in the last column).

| prior | family | 2010 all | 2010 seen | 2010 novel | 2015 all | 2015 seen | 2015 novel | 2020 all | 2020 seen | 2020 novel | zero-probability pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tree_ad3 | tree | -6.70 | -4.78 | -24.34 | -6.58 | -5.03 | -27.64 | -6.30 | -5.35 | -28.24 | 0/0/0 |
| form_ad3_depth | tree | -6.84 | -4.78 | -25.88 | -6.70 | -5.03 | -29.39 | -6.41 | -5.35 | -30.80 | 0/0/0 |
| hpy3_depth | tree | -9.45 | -7.48 | -27.62 | -10.01 | -8.43 | -31.40 | -10.11 | -9.16 | -32.29 | 0/0/0 |
| form_ad | tree | -7.17 | -4.78 | -29.21 | -7.01 | -5.03 | -33.87 | -6.57 | -5.35 | -34.68 | 0/0/0 |
| hpy2 | tree | -12.35 | -10.19 | -32.19 | -13.23 | -11.52 | -36.39 | -13.34 | -12.36 | -35.87 | 0/0/0 |
| hpy | tree | -12.35 | -10.20 | -32.21 | -13.23 | -11.52 | -36.44 | -13.34 | -12.37 | -35.88 | 0/0/0 |
| fnprior_kn | tree | -12.35 | -10.19 | -32.24 | -13.23 | -11.52 | -36.49 | -13.34 | -12.37 | -35.84 | 0/0/0 |
| fnprior_kn_tuned | tree | -12.35 | -10.19 | -32.23 | -13.23 | -11.52 | -36.50 | -13.34 | -12.36 | -35.88 | 0/0/0 |
| hpy2_src | tree | -13.55 | -11.48 | -32.62 | -15.09 | -13.42 | -37.68 | -15.51 | -14.46 | -39.85 | 0/0/0 |
| sym0 | tree | -22.09 | -19.08 | -49.87 | -23.44 | -21.14 | -54.70 | -24.15 | -22.73 | -56.90 | 0/0/0 |
| term_root | pcfg | -21.53 | -18.12 | -53.02 | -23.02 | -20.40 | -58.57 | -23.76 | -22.27 | -58.18 | 0/0/0 |
| term_root_backoff20 | pcfg | -21.54 | -18.12 | -53.04 | -23.03 | -20.41 | -58.62 | -23.76 | -22.28 | -58.17 | 0/0/0 |
| term | pcfg | -22.42 | -18.97 | -54.25 | -23.94 | -21.31 | -59.74 | -24.71 | -23.25 | -58.58 | 0/0/0 |
| term_backoff20 | pcfg | -22.42 | -18.97 | -54.27 | -23.95 | -21.31 | -59.78 | -24.72 | -23.26 | -58.57 | 0/0/0 |
| position | pcfg | -22.86 | -19.38 | -54.90 | -24.44 | -21.79 | -60.45 | -25.24 | -23.77 | -59.38 | 0/0/0 |
| position_backoff20 | pcfg | -22.86 | -19.39 | -54.93 | -24.45 | -21.79 | -60.50 | -25.25 | -23.77 | -59.40 | 0/0/0 |
| parent_backoff20 | pcfg | -24.20 | -20.68 | -56.64 | -25.83 | -23.11 | -62.72 | -26.75 | -25.25 | -61.60 | 0/0/0 |
| parent | pcfg | -24.20 | -20.68 | -56.66 | -25.83 | -23.11 | -62.74 | -26.75 | -25.25 | -61.60 | 0/0/0 |
| cf | pcfg | -25.02 | -21.45 | -57.90 | -26.81 | -24.06 | -64.17 | -27.92 | -26.31 | -65.07 | 0/0/0 |
| default_prior | pcfg | -29.21 | -25.21 | -66.11 | -31.46 | -28.44 | -72.40 | -32.94 | -31.02 | -77.25 | 0/0/0 |

Rank of each tree prior on novel forms (pooled; 1 = highest log P):

| prior | 2010 seen | 2010 novel | 2015 seen | 2015 novel | 2020 seen | 2020 novel |
|---|---|---|---|---|---|---|
| tree_ad3 | 2 | 1 | 1 | 1 | 2 | 1 |
| form_ad3_depth | 1 | 2 | 2 | 2 | 1 | 2 |
| hpy3_depth | 4 | 3 | 4 | 3 | 4 | 3 |
| form_ad | 3 | 4 | 3 | 4 | 3 | 4 |
| hpy2 | 7 | 5 | 7 | 5 | 6 | 6 |
| hpy | 8 | 6 | 8 | 6 | 7 | 8 |
| fnprior_kn | 6 | 8 | 6 | 7 | 8 | 5 |
| fnprior_kn_tuned | 5 | 7 | 5 | 8 | 5 | 7 |
| hpy2_src | 9 | 9 | 9 | 9 | 9 | 9 |
| sym0 | 10 | 10 | 10 | 10 | 10 | 10 |

## Excluding modeldb from the test set

modeldb supplies most test pairs and most novel pairs (many of them large, multi-gate channel kinetics), so the summary is repeated with every modeldb test pair dropped. The priors are the same (trained before Y, modeldb included in training); only the test set changes.

| cutoff Y | test pairs | without modeldb | novel pairs | novel without modeldb |
|---|---|---|---|---|
| 2010 | 22914 | 7878 | 2241 | 862 |
| 2015 | 14821 | 3541 | 1017 | 349 |
| 2020 | 6369 | 1206 | 264 | 32 |

### Raw log P per test pair without modeldb (equal source weighting)

| prior | family | 2010 all | 2010 seen | 2010 novel | 2015 all | 2015 seen | 2015 novel | 2020 all | 2020 seen | 2020 novel | zero-probability pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tree_ad3 | tree | -5.74 | -3.62 | -23.06 | -5.79 | -3.68 | -25.06 | -5.35 | -5.01 | -17.87 | 0/0/0 |
| hpy2_src | tree | -7.03 | -5.16 | -22.29 | -7.28 | -5.23 | -26.00 | -9.54 | -9.30 | -18.55 | 0/0/0 |
| form_ad3_depth | tree | -5.79 | -3.62 | -23.53 | -5.86 | -3.68 | -25.81 | -5.37 | -5.01 | -18.35 | 0/0/0 |
| hpy3_depth | tree | -6.44 | -4.36 | -23.32 | -6.71 | -4.43 | -27.51 | -8.16 | -7.90 | -17.76 | 0/0/0 |
| hpy | tree | -7.20 | -5.17 | -23.77 | -7.38 | -5.14 | -27.82 | -9.60 | -9.38 | -17.63 | 0/0/0 |
| hpy2 | tree | -7.21 | -5.17 | -23.83 | -7.39 | -5.14 | -27.95 | -9.59 | -9.38 | -17.55 | 0/0/0 |
| fnprior_kn | tree | -7.22 | -5.17 | -23.91 | -7.41 | -5.14 | -28.17 | -9.60 | -9.38 | -17.64 | 0/0/0 |
| fnprior_kn_tuned | tree | -7.22 | -5.17 | -23.94 | -7.42 | -5.14 | -28.27 | -9.60 | -9.37 | -17.77 | 0/0/0 |
| form_ad | tree | -5.94 | -3.62 | -24.82 | -5.98 | -3.68 | -26.99 | -5.38 | -5.01 | -18.99 | 0/0/0 |
| sym0 | tree | -14.66 | -11.75 | -38.37 | -14.42 | -11.55 | -40.64 | -18.04 | -17.72 | -29.64 | 0/0/0 |
| position_backoff20 | pcfg | -14.86 | -11.23 | -44.45 | -14.91 | -10.97 | -51.04 | -19.83 | -19.48 | -32.51 | 0/0/0 |
| position | pcfg | -14.87 | -11.23 | -44.47 | -14.92 | -10.96 | -51.07 | -19.83 | -19.48 | -32.58 | 0/0/0 |
| term_backoff20 | pcfg | -14.88 | -11.15 | -45.26 | -15.11 | -10.94 | -53.17 | -20.15 | -19.81 | -32.82 | 0/0/0 |
| term | pcfg | -14.88 | -11.15 | -45.31 | -15.11 | -10.94 | -53.24 | -20.16 | -19.81 | -32.93 | 0/0/0 |
| term_root_backoff20 | pcfg | -14.26 | -10.49 | -44.97 | -14.60 | -10.33 | -53.62 | -19.82 | -19.46 | -33.04 | 0/0/0 |
| term_root | pcfg | -14.26 | -10.49 | -45.02 | -14.60 | -10.33 | -53.70 | -19.82 | -19.46 | -33.14 | 0/0/0 |
| cf | pcfg | -16.18 | -12.55 | -45.75 | -16.20 | -12.29 | -51.97 | -21.34 | -20.98 | -34.63 | 0/0/0 |
| parent_backoff20 | pcfg | -16.20 | -12.45 | -46.78 | -16.34 | -12.22 | -54.02 | -21.63 | -21.29 | -34.12 | 0/0/0 |
| parent | pcfg | -16.20 | -12.45 | -46.79 | -16.34 | -12.22 | -54.03 | -21.63 | -21.29 | -34.15 | 0/0/0 |
| default_prior | pcfg | -18.00 | -13.99 | -50.66 | -17.79 | -13.69 | -55.37 | -23.07 | -22.65 | -38.31 | 0/0/0 |

### Raw log P per test pair without modeldb (pooled source weighting)

| prior | family | 2010 all | 2010 seen | 2010 novel | 2015 all | 2015 seen | 2015 novel | 2020 all | 2020 seen | 2020 novel | zero-probability pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tree_ad3 | tree | -5.48 | -3.52 | -21.38 | -5.52 | -3.54 | -23.68 | -5.53 | -5.23 | -16.56 | 0/0/0 |
| hpy2_src | tree | -7.14 | -5.37 | -21.48 | -7.22 | -5.37 | -24.09 | -9.35 | -9.14 | -16.89 | 0/0/0 |
| form_ad3_depth | tree | -5.52 | -3.52 | -21.77 | -5.59 | -3.54 | -24.36 | -5.55 | -5.23 | -17.07 | 0/0/0 |
| hpy3_depth | tree | -6.29 | -4.30 | -22.47 | -6.42 | -4.29 | -25.94 | -8.42 | -8.18 | -17.36 | 0/0/0 |
| form_ad | tree | -5.67 | -3.52 | -23.12 | -5.71 | -3.54 | -25.50 | -5.57 | -5.24 | -17.56 | 0/0/0 |
| hpy2 | tree | -7.08 | -5.13 | -22.98 | -7.19 | -5.15 | -25.92 | -9.66 | -9.44 | -17.71 | 0/0/0 |
| hpy | tree | -7.08 | -5.13 | -23.00 | -7.20 | -5.15 | -26.00 | -9.67 | -9.45 | -17.70 | 0/0/0 |
| fnprior_kn | tree | -7.09 | -5.13 | -23.10 | -7.22 | -5.15 | -26.22 | -9.68 | -9.46 | -17.72 | 0/0/0 |
| fnprior_kn_tuned | tree | -7.09 | -5.13 | -23.08 | -7.22 | -5.14 | -26.19 | -9.67 | -9.44 | -17.77 | 0/0/0 |
| sym0 | tree | -14.73 | -11.72 | -39.28 | -14.42 | -11.54 | -40.84 | -18.45 | -18.12 | -30.69 | 0/0/0 |
| term_root | pcfg | -13.95 | -10.32 | -43.51 | -14.09 | -10.18 | -49.90 | -19.14 | -18.74 | -33.83 | 0/0/0 |
| term_root_backoff20 | pcfg | -13.96 | -10.32 | -43.56 | -14.10 | -10.18 | -49.99 | -19.17 | -18.77 | -33.77 | 0/0/0 |
| position | pcfg | -14.71 | -11.07 | -44.31 | -14.78 | -10.88 | -50.38 | -19.87 | -19.49 | -33.50 | 0/0/0 |
| position_backoff20 | pcfg | -14.72 | -11.07 | -44.38 | -14.79 | -10.89 | -50.51 | -19.89 | -19.53 | -33.43 | 0/0/0 |
| term | pcfg | -14.65 | -10.99 | -44.46 | -14.74 | -10.81 | -50.65 | -19.89 | -19.51 | -33.70 | 0/0/0 |
| term_backoff20 | pcfg | -14.66 | -11.00 | -44.50 | -14.75 | -10.81 | -50.74 | -19.91 | -19.54 | -33.64 | 0/0/0 |
| cf | pcfg | -16.12 | -12.45 | -45.93 | -16.24 | -12.25 | -52.78 | -21.76 | -21.39 | -35.36 | 0/0/0 |
| parent_backoff20 | pcfg | -16.06 | -12.30 | -46.66 | -16.23 | -12.15 | -53.58 | -21.63 | -21.27 | -35.01 | 0/0/0 |
| parent | pcfg | -16.06 | -12.29 | -46.70 | -16.23 | -12.14 | -53.60 | -21.63 | -21.27 | -35.05 | 0/0/0 |
| default_prior | pcfg | -18.00 | -13.99 | -50.66 | -17.79 | -13.69 | -55.37 | -23.07 | -22.65 | -38.31 | 0/0/0 |

## Why novel forms score low

As in holdout.md (hsr.gap_diagnostics): novel forms are larger than seen ones and every prior pays per node; sym0 (symbol frequencies only) measures what size and symbol use alone cost. per node: OLS slope of log P on node count; novel penalty: OLS coefficient of the novel indicator at fixed node count (log P = a + b nodes + g novel, over model-form pairs); vs sym0: log P minus sym0's log P, seen / novel; novel (non-redundant): mean log P of novel pairs whose constants are identifiable.

### Size against genuine novelty

Per cutoff: seen-minus-novel gap in mean log P per pair, and the OLS novelty penalty at fixed node count (gap / penalty; the penalty is the OLS coefficient, negative when novel forms score lower than seen forms of the same size; roughly, gap + penalty is the part of the gap due to size), on all test pairs and without modeldb.

| prior | weighting | 2010 gap / penalty | 2010 no modeldb | 2015 gap / penalty | 2015 no modeldb | 2020 gap / penalty | 2020 no modeldb |
|---|---|---|---|---|---|---|---|
| tree_ad3 | equal | 20.83 / -15.09 | 19.44 / -11.69 | 23.59 / -17.96 | 21.38 / -14.33 | 24.03 / -16.75 | 12.85 / -10.82 |
| tree_ad3 | pooled | 19.56 / -14.27 | 17.86 / -9.97 | 22.61 / -17.41 | 20.14 / -13.07 | 22.89 / -16.22 | 11.33 / -9.02 |
| form_ad3_depth | equal | 22.37 / -15.70 | 19.91 / -12.19 | 25.40 / -18.88 | 22.13 / -13.81 | 26.40 / -18.15 | 13.34 / -11.29 |
| form_ad3_depth | pooled | 21.10 / -14.93 | 18.25 / -10.36 | 24.36 / -18.29 | 20.82 / -12.46 | 25.45 / -17.63 | 11.84 / -9.52 |
| hpy3_depth | equal | 22.67 / -5.97 | 18.95 / -6.93 | 25.28 / -8.04 | 23.08 / -9.74 | 25.23 / -6.92 | 9.86 / -3.58 |
| hpy3_depth | pooled | 20.14 / -6.81 | 18.16 / -5.97 | 22.97 / -8.31 | 21.65 / -8.29 | 23.13 / -7.50 | 9.18 / -2.57 |
| hpy2 | equal | 23.25 / -2.41 | 18.66 / -4.42 | 26.61 / -4.03 | 22.81 / -7.54 | 25.38 / -1.64 | 8.17 / -0.67 |
| hpy2 | pooled | 22.00 / -2.78 | 17.85 / -3.68 | 24.86 / -4.11 | 20.77 / -5.84 | 23.50 / -2.94 | 8.27 / -0.93 |
| fnprior_kn | equal | 23.31 / -2.47 | 18.74 / -4.49 | 26.69 / -4.11 | 23.02 / -7.77 | 25.32 / -1.59 | 8.26 / -0.76 |
| fnprior_kn | pooled | 22.05 / -2.83 | 17.97 / -3.78 | 24.97 / -4.22 | 21.08 / -6.17 | 23.47 / -2.91 | 8.26 / -0.90 |
| sym0 | equal | 30.18 / -2.46 | 26.62 / -1.92 | 33.44 / -3.21 | 29.09 / -3.66 | 34.80 / -1.71 | 11.92 / -0.23 |
| sym0 | pooled | 30.79 / -3.11 | 27.56 / -1.96 | 33.56 / -3.61 | 29.30 / -3.38 | 34.16 / -2.20 | 12.57 / -0.58 |

Mean node count, seen / novel pairs: 2010: 11.9 / 29.0 (without modeldb 7.2 / 21.2); 2015: 13.3 / 32.1 (without modeldb 7.0 / 21.8); 2020: 14.3 / 34.7 (without modeldb 10.2 / 16.5).

### Y = 2010

Log P by node count (seen / novel; pooled weighting):

| prior | 1-5 nodes | 6-9 nodes | 10-14 nodes | 15-20 nodes | 21-10000 nodes |
|---|---|---|---|---|---|
| pairs (seen / novel) | 6661 / 33 | 5284 / 102 | 3478 / 274 | 1847 / 546 | 3403 / 1286 |
| tree_ad3 | -3.12 / -7.98 | -3.97 / -11.32 | -5.49 / -13.27 | -7.14 / -16.49 | -7.30 / -31.49 |
| form_ad3_depth | -3.12 / -8.11 | -3.97 / -11.47 | -5.49 / -13.20 | -7.14 / -16.96 | -7.28 / -33.97 |
| hpy3_depth | -3.18 / -8.04 | -4.17 / -10.59 | -7.06 / -13.01 | -10.58 / -17.92 | -19.79 / -36.70 |
| form_ad | -3.12 / -8.01 | -3.97 / -11.34 | -5.50 / -14.04 | -7.15 / -18.38 | -7.28 / -39.00 |
| hpy2 | -3.13 / -7.68 | -5.68 / -10.52 | -8.97 / -13.37 | -15.62 / -19.01 | -29.32 / -44.15 |
| hpy | -3.13 / -7.65 | -5.68 / -10.49 | -8.97 / -13.36 | -15.63 / -19.06 | -29.33 / -44.15 |
| fnprior_kn_tuned | -3.13 / -7.76 | -5.68 / -10.48 | -8.97 / -13.35 | -15.62 / -19.15 | -29.31 / -44.17 |
| fnprior_kn | -3.13 / -7.73 | -5.68 / -10.46 | -8.97 / -13.34 | -15.62 / -19.17 | -29.32 / -44.17 |
| hpy2_src | -3.11 / -6.45 | -6.61 / -9.62 | -10.08 / -12.49 | -17.69 / -18.96 | -33.48 / -45.20 |
| sym0 | -6.28 / -10.63 | -12.26 / -15.90 | -19.60 / -22.79 | -27.18 / -32.47 | -49.81 / -66.73 |

Novelty at fixed size, relative to sym0, and without redundant forms:

| prior | weighting | seen | novel | gap | per node | novel penalty | vs sym0 seen / novel | novel (non-redundant) |
|---|---|---|---|---|---|---|---|---|
| tree_ad3 | equal | -5.25 | -26.07 | 20.83 | -0.34 | -15.09 | 14.03 / 23.39 | -24.13 |
| tree_ad3 | pooled | -4.78 | -24.34 | 19.56 | -0.31 | -14.27 | 14.30 / 25.53 | -22.37 |
| form_ad3_depth | equal | -5.24 | -27.61 | 22.37 | -0.39 | -15.70 | 14.04 / 21.85 | -25.35 |
| form_ad3_depth | pooled | -4.78 | -25.88 | 21.10 | -0.36 | -14.93 | 14.30 / 23.99 | -23.64 |
| hpy3_depth | equal | -8.50 | -31.17 | 22.67 | -0.98 | -5.97 | 10.78 / 18.29 | -27.35 |
| hpy3_depth | pooled | -7.48 | -27.62 | 20.14 | -0.78 | -6.81 | 11.61 / 22.25 | -24.53 |
| form_ad | equal | -5.24 | -30.87 | 25.63 | -0.44 | -18.13 | 14.03 / 18.59 | -28.38 |
| form_ad | pooled | -4.78 | -29.21 | 24.42 | -0.41 | -17.35 | 14.30 / 20.67 | -26.72 |
| hpy2 | equal | -10.75 | -34.00 | 23.25 | -1.22 | -2.41 | 8.53 / 15.46 | -29.60 |
| hpy2 | pooled | -10.19 | -32.19 | 22.00 | -1.13 | -2.78 | 8.89 / 17.68 | -28.27 |
| hpy | equal | -10.75 | -34.00 | 23.25 | -1.22 | -2.40 | 8.53 / 15.46 | -29.57 |
| hpy | pooled | -10.20 | -32.21 | 22.01 | -1.13 | -2.78 | 8.89 / 17.67 | -28.28 |
| fnprior_kn_tuned | equal | -10.75 | -34.10 | 23.36 | -1.22 | -2.51 | 8.53 / 15.36 | -29.68 |
| fnprior_kn_tuned | pooled | -10.19 | -32.23 | 22.04 | -1.13 | -2.83 | 8.89 / 17.64 | -28.30 |
| fnprior_kn | equal | -10.75 | -34.06 | 23.31 | -1.22 | -2.47 | 8.53 / 15.40 | -29.64 |
| fnprior_kn | pooled | -10.19 | -32.24 | 22.05 | -1.13 | -2.83 | 8.89 / 17.63 | -28.31 |
| hpy2_src | equal | -12.07 | -35.28 | 23.21 | -1.34 | -0.32 | 7.21 / 14.18 | -30.36 |
| hpy2_src | pooled | -11.48 | -32.62 | 21.14 | -1.19 | -0.77 | 7.60 / 17.25 | -28.35 |
| sym0 | equal | -19.28 | -49.46 | 30.18 | -1.62 | -2.46 | 0.00 / 0.00 | -43.99 |
| sym0 | pooled | -19.08 | -49.87 | 30.79 | -1.62 | -3.11 | 0.00 / 0.00 | -44.43 |

Redundant novel forms (constants not identifiable; Jacobian rank test): 118 of 817 distinct (302 of 2241 pairs). Examples (all in temporal.json): `(c0 + 1/(c5 + c6*exp(c7*x1)))/(c1 + exp(c2*c3*x1 + c2*c4*x1**2 + c3 + c4*x1))`; `(c0 + c1*exp(c3*x1))*(c4 + exp(c5*x1))/((c10 + c11*x1)*(c8*exp(c9*x1) + 1)*exp(c12*x1) + (c2 + x1)*(c6 + exp(c7*x1)))`; `(c0 + c1*exp(c8*x1) + c14*exp(c7*x1) + c2*exp(c13*x1) + c4*exp(c3*x1) + c6*exp(c5*x1))/(c11*c9 + c11*exp(c10*x1) + c9*exp(c12*x1) + exp(c10*x1 + c12*x1))`; `(c0 + c7*x1)*(c5 - exp(c6*x1))/((c0 + x1)*(c1 - exp(c2*x1)) + (c4*x1 + c8)*(c9*exp(c3*x1) + 1))`; `(c0 + exp(c8*x1))*(c10*x1 + c9)/((c3 + c4*x1)*(c6*exp(c2*x1) + 1) + (c5 + exp(c7*x1))*(c1*x1 + 1))`; `(c0 - exp(c1*x1))*(c6 + c7*exp(c8*x1))/((c10 + x1)*(c4 - exp(c5*x1)) + (c11 - exp(c2*x1))*(c3*x1 + c9))`; `(c0*(c15 + c2*exp(c4*x1)) + c14)*(c3*exp(c7*x1) + c5*exp(c6*x1))/((c1 + c16*exp(c9*x1))*(c10 + c12*exp(c13*x1) + c8*exp(c11*x1)))`; `(c0*exp(c10*x1) + c5*exp(c1*x1) + c6 + c7*exp(c4*x1) + c9*exp(c8*x1))/(c2 + exp(c3*x1))`; `(c0*exp(c5*x1) + c2*exp(c1*x1) + c4*exp(c3*x1))/(c8 + c9*exp(c7*x1) + exp(c6*x1))`; `(c1 + c10*exp(c8*x1) + c2*exp(c5*x1) + c3*exp(c4*x1))/(c6 + c7*exp(c0*x1) + exp(c9*x1))`.

### Y = 2015

Log P by node count (seen / novel; pooled weighting):

| prior | 1-5 nodes | 6-9 nodes | 10-14 nodes | 15-20 nodes | 21-10000 nodes |
|---|---|---|---|---|---|
| pairs (seen / novel) | 4000 / 5 | 3355 / 43 | 2194 / 132 | 1431 / 209 | 2824 / 628 |
| tree_ad3 | -3.18 / -9.09 | -4.14 / -11.79 | -5.56 / -13.99 | -7.11 / -19.41 | -7.23 / -34.47 |
| form_ad3_depth | -3.18 / -9.00 | -4.15 / -11.75 | -5.57 / -13.95 | -7.12 / -19.35 | -7.23 / -37.36 |
| hpy3_depth | -3.24 / -8.43 | -4.35 / -10.94 | -7.10 / -13.62 | -10.80 / -19.83 | -20.46 / -40.57 |
| form_ad | -3.18 / -9.23 | -4.15 / -11.73 | -5.57 / -15.09 | -7.12 / -20.94 | -7.23 / -43.83 |
| hpy2 | -3.19 / -8.18 | -5.90 / -10.79 | -9.22 / -13.94 | -15.47 / -21.32 | -29.79 / -48.10 |
| hpy | -3.19 / -8.29 | -5.90 / -10.73 | -9.22 / -13.95 | -15.47 / -21.45 | -29.80 / -48.13 |
| fnprior_kn_tuned | -3.19 / -8.41 | -5.90 / -10.70 | -9.22 / -13.94 | -15.47 / -21.66 | -29.78 / -48.17 |
| fnprior_kn | -3.19 / -8.51 | -5.90 / -10.61 | -9.22 / -13.94 | -15.47 / -21.67 | -29.79 / -48.16 |
| hpy2_src | -3.35 / -7.43 | -6.87 / -9.37 | -10.62 / -12.76 | -17.95 / -21.26 | -35.35 / -50.56 |
| sym0 | -6.45 / -11.81 | -12.50 / -16.25 | -19.56 / -23.15 | -26.85 / -34.98 | -50.54 / -70.87 |

Novelty at fixed size, relative to sym0, and without redundant forms:

| prior | weighting | seen | novel | gap | per node | novel penalty | vs sym0 seen / novel | novel (non-redundant) |
|---|---|---|---|---|---|---|---|---|
| tree_ad3 | equal | -5.56 | -29.15 | 23.59 | -0.30 | -17.96 | 15.89 / 25.74 | -26.46 |
| tree_ad3 | pooled | -5.03 | -27.64 | 22.61 | -0.28 | -17.41 | 16.11 / 27.06 | -24.97 |
| form_ad3_depth | equal | -5.56 | -30.95 | 25.40 | -0.35 | -18.88 | 15.89 / 23.94 | -27.72 |
| form_ad3_depth | pooled | -5.03 | -29.39 | 24.36 | -0.32 | -18.29 | 16.11 / 25.31 | -26.21 |
| hpy3_depth | equal | -9.50 | -34.78 | 25.28 | -0.92 | -8.04 | 11.95 / 20.11 | -30.44 |
| hpy3_depth | pooled | -8.43 | -31.40 | 22.97 | -0.78 | -8.31 | 12.71 / 23.30 | -27.50 |
| form_ad | equal | -5.56 | -35.40 | 29.84 | -0.40 | -22.40 | 15.89 / 19.50 | -32.02 |
| form_ad | pooled | -5.03 | -33.87 | 28.84 | -0.37 | -21.82 | 16.11 / 20.83 | -30.52 |
| hpy2 | equal | -12.20 | -38.81 | 26.61 | -1.20 | -4.03 | 9.24 / 16.08 | -34.52 |
| hpy2 | pooled | -11.52 | -36.39 | 24.86 | -1.11 | -4.11 | 9.62 / 18.31 | -32.50 |
| hpy | equal | -12.21 | -38.80 | 26.60 | -1.20 | -4.01 | 9.24 / 16.09 | -34.46 |
| hpy | pooled | -11.52 | -36.44 | 24.91 | -1.11 | -4.14 | 9.61 / 18.26 | -32.53 |
| fnprior_kn_tuned | equal | -12.20 | -38.99 | 26.79 | -1.20 | -4.22 | 9.25 / 15.90 | -34.66 |
| fnprior_kn_tuned | pooled | -11.52 | -36.50 | 24.98 | -1.11 | -4.23 | 9.62 / 18.20 | -32.59 |
| fnprior_kn | equal | -12.20 | -38.90 | 26.69 | -1.20 | -4.11 | 9.24 / 16.00 | -34.57 |
| fnprior_kn | pooled | -11.52 | -36.49 | 24.97 | -1.11 | -4.22 | 9.62 / 18.21 | -32.58 |
| hpy2_src | equal | -13.93 | -40.68 | 26.75 | -1.35 | -1.44 | 7.52 / 14.21 | -35.59 |
| hpy2_src | pooled | -13.42 | -37.68 | 24.26 | -1.23 | -1.13 | 7.72 / 17.02 | -33.30 |
| sym0 | equal | -21.45 | -54.89 | 33.44 | -1.61 | -3.21 | 0.00 / 0.00 | -49.52 |
| sym0 | pooled | -21.14 | -54.70 | 33.56 | -1.60 | -3.61 | 0.00 / 0.00 | -49.42 |

Redundant novel forms (constants not identifiable; Jacobian rank test): 76 of 472 distinct (155 of 1017 pairs). Examples (all in temporal.json): `(c0 + 1/(c5 + c6*exp(c7*x1)))/(c1 + exp(c2*c3*x1 + c2*c4*x1**2 + c3 + c4*x1))`; `(c0 + c7*x1)*(c5 - exp(c6*x1))/((c0 + x1)*(c1 - exp(c2*x1)) + (c4*x1 + c8)*(c9*exp(c3*x1) + 1))`; `(c0 + exp(c8*x1))*(c10*x1 + c9)/((c3 + c4*x1)*(c6*exp(c2*x1) + 1) + (c5 + exp(c7*x1))*(c1*x1 + 1))`; `(c0 - exp(c1*x1))*(c6 + c7*exp(c8*x1))/((c10 + x1)*(c4 - exp(c5*x1)) + (c11 - exp(c2*x1))*(c3*x1 + c9))`; `(c0*exp(c5*x1) + c2*exp(c1*x1) + c4*exp(c3*x1))/(c8 + c9*exp(c7*x1) + exp(c6*x1))`; `(c1 + c10*exp(c8*x1) + c2*exp(c5*x1) + c3*exp(c4*x1))/(c6 + c7*exp(c0*x1) + exp(c9*x1))`; `(c1 + c10*x1*exp(c0*x1) + c6*exp(c2*x1) + c7*exp(c3*x1) + c8*x1 + c9*x1*exp(c5*x1))/(c4 + exp(c11*x1))`; `(c1 + c11*exp(c0*x1) + c12*x1 + (c2 + c3*exp(c4*x1))*exp(c5*x1))/(c6*x1 + (c7 + c8*exp(c9*x1))*exp(c10*x1) + 1)`; `(c1 + c12*exp(c2*x1))*(c3 + exp(c4*x1))/((c5 - exp(c6*x1))*(c0*x1 + 1) + (c10*x1 + c9)*(c7*exp(c8*x1) + 1)*exp(c11*x1))`; `(c1 + c3*exp(c4*x1))*(c5 + exp(c6*x1))/((c11 + c12*x1)*(c9 + exp(c10*x1))*exp(c2*x1) + (c7 - exp(c8*x1))*(c0*x1 + 1))`.

### Y = 2020

Log P by node count (seen / novel; pooled weighting):

| prior | 1-5 nodes | 6-9 nodes | 10-14 nodes | 15-20 nodes | 21-10000 nodes |
|---|---|---|---|---|---|
| pairs (seen / novel) | 1574 / 2 | 1310 / 13 | 1037 / 36 | 749 / 50 | 1435 / 163 |
| tree_ad3 | -3.34 / -7.99 | -4.30 / -11.72 | -5.74 / -12.66 | -7.24 / -14.34 | -7.25 / -37.51 |
| form_ad3_depth | -3.34 / -8.28 | -4.30 / -11.79 | -5.75 / -12.39 | -7.24 / -14.54 | -7.24 / -41.65 |
| hpy3_depth | -3.39 / -7.59 | -4.52 / -11.01 | -7.33 / -12.88 | -11.92 / -15.33 | -19.59 / -43.77 |
| form_ad | -3.34 / -7.81 | -4.30 / -11.63 | -5.75 / -12.96 | -7.25 / -15.84 | -7.25 / -47.43 |
| hpy2 | -3.42 / -6.97 | -6.12 / -10.53 | -9.45 / -12.51 | -16.67 / -17.75 | -27.73 / -48.95 |
| hpy | -3.42 / -6.95 | -6.12 / -10.53 | -9.45 / -12.54 | -16.68 / -17.77 | -27.73 / -48.97 |
| fnprior_kn_tuned | -3.42 / -6.95 | -6.12 / -10.57 | -9.45 / -12.58 | -16.66 / -17.80 | -27.73 / -48.94 |
| fnprior_kn | -3.42 / -6.96 | -6.12 / -10.49 | -9.45 / -12.59 | -16.67 / -17.75 | -27.74 / -48.89 |
| hpy2_src | -3.38 / -6.20 | -7.03 / -8.86 | -10.89 / -12.67 | -18.93 / -18.56 | -33.65 / -55.27 |
| sym0 | -6.71 / -11.49 | -12.77 / -14.52 | -19.58 / -21.04 | -29.00 / -30.22 | -48.40 / -76.93 |

Novelty at fixed size, relative to sym0, and without redundant forms:

| prior | weighting | seen | novel | gap | per node | novel penalty | vs sym0 seen / novel | novel (non-redundant) |
|---|---|---|---|---|---|---|---|---|
| tree_ad3 | equal | -6.00 | -30.03 | 24.03 | -0.36 | -16.75 | 17.27 / 28.04 | -20.75 |
| tree_ad3 | pooled | -5.35 | -28.24 | 22.89 | -0.33 | -16.22 | 17.38 / 28.66 | -19.11 |
| form_ad3_depth | equal | -5.99 | -32.39 | 26.40 | -0.40 | -18.15 | 17.27 / 25.67 | -21.69 |
| form_ad3_depth | pooled | -5.35 | -30.80 | 25.45 | -0.38 | -17.63 | 17.38 / 26.09 | -20.10 |
| hpy3_depth | equal | -10.40 | -35.63 | 25.23 | -0.90 | -6.92 | 12.86 / 22.44 | -22.88 |
| hpy3_depth | pooled | -9.16 | -32.29 | 23.13 | -0.77 | -7.50 | 13.58 / 24.61 | -21.14 |
| form_ad | equal | -5.99 | -36.39 | 30.39 | -0.44 | -21.52 | 17.27 / 21.68 | -24.08 |
| form_ad | pooled | -5.35 | -34.68 | 29.33 | -0.41 | -20.96 | 17.38 / 22.21 | -22.48 |
| hpy2 | equal | -13.43 | -38.81 | 25.38 | -1.16 | -1.64 | 9.84 / 19.26 | -24.42 |
| hpy2 | pooled | -12.36 | -35.87 | 23.50 | -1.01 | -2.94 | 10.37 / 21.03 | -23.75 |
| hpy | equal | -13.43 | -38.82 | 25.39 | -1.16 | -1.65 | 9.84 / 19.25 | -24.43 |
| hpy | pooled | -12.37 | -35.88 | 23.52 | -1.01 | -2.95 | 10.37 / 21.01 | -23.76 |
| fnprior_kn_tuned | equal | -13.43 | -38.86 | 25.43 | -1.16 | -1.70 | 9.84 / 19.21 | -24.50 |
| fnprior_kn_tuned | pooled | -12.36 | -35.88 | 23.51 | -1.01 | -2.96 | 10.37 / 21.02 | -23.78 |
| fnprior_kn | equal | -13.43 | -38.75 | 25.32 | -1.16 | -1.59 | 9.84 / 19.32 | -24.36 |
| fnprior_kn | pooled | -12.37 | -35.84 | 23.47 | -1.01 | -2.91 | 10.37 / 21.06 | -23.72 |
| hpy2_src | equal | -15.62 | -46.74 | 31.12 | -1.44 | -1.77 | 7.65 / 11.32 | -27.54 |
| hpy2_src | pooled | -14.46 | -39.85 | 25.39 | -1.19 | -1.09 | 8.27 / 17.04 | -25.52 |
| sym0 | equal | -23.27 | -58.07 | 34.80 | -1.62 | -1.71 | 0.00 / 0.00 | -39.84 |
| sym0 | pooled | -22.73 | -56.90 | 34.16 | -1.57 | -2.20 | 0.00 / 0.00 | -39.20 |

Redundant novel forms (constants not identifiable; Jacobian rank test): 44 of 215 distinct (58 of 264 pairs). Examples (all in temporal.json): `(c0 + c7*x1)*(c5 - exp(c6*x1))/((c0 + x1)*(c1 - exp(c2*x1)) + (c4*x1 + c8)*(c9*exp(c3*x1) + 1))`; `(c0 - exp(c1*x1))*(c6 + c7*exp(c8*x1))/((c10 + x1)*(c4 - exp(c5*x1)) + (c11 - exp(c2*x1))*(c3*x1 + c9))`; `(c1 + c10*x1*exp(c0*x1) + c6*exp(c2*x1) + c7*exp(c3*x1) + c8*x1 + c9*x1*exp(c5*x1))/(c4 + exp(c11*x1))`; `(c1 + c11*exp(c0*x1) + c12*x1 + (c2 + c3*exp(c4*x1))*exp(c5*x1))/(c6*x1 + (c7 + c8*exp(c9*x1))*exp(c10*x1) + 1)`; `(c1 + c12*exp(c2*x1))*(c3 + exp(c4*x1))/((c5 - exp(c6*x1))*(c0*x1 + 1) + (c10*x1 + c9)*(c7*exp(c8*x1) + 1)*exp(c11*x1))`; `(c1*exp(c5*x1) + c3*exp(c10*x1) + c4*(c11 + exp(c2*x1))**3 + c8*x1*(c11 + exp(c2*x1))**3 + x1*(c6 + exp(c7*x1))**3)/(c0 + exp(c9*x1))**3`; `(c10 + exp(c2*x1))*(c4*exp(c6*x1) + c5)/(c8*exp(c7*x1) + (c0 + c3*exp(c1*x1))*(c9 + x1) + 1)`; `(c10*exp(c2*x1) + c9)*exp(c3*x1)/((c0 + x1)*(c4 + exp(c5*x1)) + (c6 + c7*exp(c1*x1))*exp(c8*x1))`; `(c12 + c13*exp(c1 + c14*x1))*(c15 + c16*exp(c0 + c17*x1))/((c2 + c7*x1)*(c4 + c5*exp(c0 + c6*x1)) + (c8 + c9*exp(c1 + c10*x1))*(c11*x1 + c3))`; `(c12 + c13*exp(c1 + c14*x1))*(c15 + c16*exp(c0 + c17*x1))/((c3 + c7*x1)*(c4 + c5*exp(c1 + c6*x1)) + (c8 + c9*exp(c0 + c10*x1))*(c11*x1 + c2))`.

## Novel pairs by test source

Mean raw log P of each source's novel test pairs (pooled weighting; the other weighting is in temporal.json), with the mean node count of the source's seen and novel pairs.

### Y = 2010

| source | test pairs | novel pairs | distinct novel | nodes seen / novel | tree_ad3 | form_ad3_depth | hpy3_depth | hpy2 | fnprior_kn | sym0 | term_root |
|---|---|---|---|---|---|---|---|---|---|---|---|
| allodb | 25 | 1 | 1 | 7.6 / 17.0 | -37.33 | -38.37 | -44.59 | -49.03 | -49.34 | -45.26 | -51.06 |
| biomodels | 2240 | 202 | 121 | 6.6 / 20.5 | -19.43 | -19.65 | -19.37 | -20.13 | -20.14 | -37.78 | -40.11 |
| biomodels_nc | 1928 | 338 | 90 | 7.1 / 20.9 | -23.18 | -23.16 | -24.65 | -24.56 | -24.87 | -40.04 | -47.92 |
| cellml | 891 | 109 | 51 | 8.5 / 19.5 | -16.70 | -18.00 | -19.07 | -21.25 | -21.20 | -35.26 | -37.29 |
| ecocurves | 25 | 6 | 6 | 8.2 / 11.2 | -14.41 | -14.65 | -15.09 | -11.47 | -11.48 | -18.43 | -22.41 |
| jws | 1409 | 175 | 51 | 8.5 / 24.5 | -23.40 | -24.26 | -24.46 | -24.97 | -24.99 | -43.92 | -45.77 |
| modeldb | 15036 | 1379 | 551 | 14.3 / 33.8 | -26.20 | -28.45 | -30.84 | -37.95 | -37.95 | -56.49 | -58.96 |
| sabiork | 1330 | 15 | 15 | 6.0 / 19.0 | -17.72 | -17.38 | -16.76 | -17.81 | -17.83 | -33.59 | -28.13 |
| thermal | 24 | 16 | 16 | 12.5 / 16.9 | -22.86 | -23.16 | -23.56 | -23.03 | -22.83 | -31.57 | -33.04 |

### Y = 2015

| source | test pairs | novel pairs | distinct novel | nodes seen / novel | tree_ad3 | form_ad3_depth | hpy3_depth | hpy2 | fnprior_kn | sym0 | term_root |
|---|---|---|---|---|---|---|---|---|---|---|---|
| biomodels | 978 | 35 | 32 | 6.3 / 25.3 | -22.07 | -24.55 | -28.32 | -27.73 | -27.70 | -46.10 | -58.19 |
| biomodels_nc | 1325 | 254 | 50 | 7.5 / 21.1 | -24.62 | -24.97 | -26.48 | -26.20 | -26.64 | -40.76 | -50.97 |
| cellml | 294 | 21 | 16 | 9.6 / 26.5 | -16.47 | -16.67 | -18.47 | -23.76 | -23.71 | -41.27 | -48.51 |
| ecocurves | 22 | 6 | 6 | 8.4 / 11.2 | -14.57 | -14.85 | -14.76 | -11.34 | -11.35 | -18.23 | -22.36 |
| jws | 153 | 15 | 5 | 8.2 / 28.6 | -26.50 | -29.15 | -29.07 | -29.33 | -29.32 | -46.57 | -47.49 |
| modeldb | 11280 | 668 | 360 | 15.2 / 37.4 | -29.70 | -32.02 | -34.25 | -41.86 | -41.85 | -61.94 | -63.10 |
| sabiork | 733 | 7 | 7 | 6.0 / 20.4 | -19.69 | -21.56 | -19.62 | -20.00 | -20.07 | -35.32 | -29.13 |
| thermal | 17 | 11 | 11 | 12.5 / 16.8 | -24.60 | -24.99 | -25.96 | -24.81 | -24.49 | -33.04 | -32.96 |

### Y = 2020

| source | test pairs | novel pairs | distinct novel | nodes seen / novel | tree_ad3 | form_ad3_depth | hpy3_depth | hpy2 | fnprior_kn | sym0 | term_root |
|---|---|---|---|---|---|---|---|---|---|---|---|
| biomodels | 171 | 1 | 1 | 5.2 / 10.0 | -16.46 | -17.39 | -18.98 | -15.68 | -15.64 | -20.57 | -18.70 |
| biomodels_nc | 750 | 15 | 14 | 11.8 / 18.1 | -16.06 | -17.32 | -17.98 | -18.93 | -19.02 | -35.72 | -37.45 |
| cellml | 115 | 8 | 8 | 11.0 / 18.8 | -17.61 | -17.15 | -17.69 | -19.62 | -19.56 | -31.63 | -38.22 |
| ecocurves | 21 | 6 | 6 | 8.7 / 11.2 | -15.17 | -15.24 | -14.56 | -11.25 | -11.25 | -18.05 | -22.33 |
| modeldb | 5163 | 232 | 184 | 15.2 / 37.2 | -29.85 | -32.70 | -34.35 | -38.37 | -38.33 | -60.51 | -61.53 |
| thermal | 3 | 2 | 2 | 13.0 / 15.0 | -20.32 | -20.25 | -18.95 | -21.33 | -21.10 | -32.17 | -31.28 |

## Novel forms

Forms first used by a model dated at or after the cutoff (generalised keys; the ten used by the most test models).

### Y = 2010: 817 novel forms in 2241 test pairs

| form | test models | sources | first year |
|---|---|---|---|
| `(c12 + c2*exp(c3*x1))*(c4 - exp(c5*x1))/((c0 - exp(c6*x1))*(c7 + x1) + (c10 + c11*x1)*(c8*exp(c9*x1) + 1)*exp(c1*x1))` | 53 | modeldb | 2012 |
| `c2*(c5 - exp(c1*(c0 + x1)))*(c6 - exp(c1*(c4 - x1)))/(-c0*exp(c1*c4 - c1*x1) + c0 - c3*c4*exp(c0*c1 + c1*x1) + c3*c4 + c3*x1*exp(c0*c1 + c1*x1) - c3*x1 - x1*exp(c1*c4 - c1*x1) + x1)` | 52 | modeldb | 2015 |
| `(c0 + x1)*(c6 + exp(c1*(c2 - x1)))/(c3*(c2 - x1)*(c5 + exp(c1*(c0 + x1))) + (c0 + x1)*(c4 + exp(c1*(c2 - x1))))` | 51 | modeldb | 2015 |
| `c0*(c1 + x1) + c2*(c1 + x1)/(c3 + exp(c4*x1))` | 36 | modeldb | 2010 |
| `(c0*x1 + c1)/(c2*c3 + c2*x1 + c3*x1 + x1**2)` | 33 | biomodels, biomodels_nc, jws | 2012 |
| `c0 + (c1*x1 + c2)*exp(-(c3*x1 + c4)**2)` | 30 | modeldb | 2011 |
| `c2*(c1 + exp(c7*x1))**2/(c3 + c4*exp(c0*x1) + c5*x1*exp(c6*x1) + x1)` | 30 | modeldb | 2011 |
| `(c5 + x1)*(1/(c0 + x1))**c1/((c2 + (1/(c0 + x1))**c1)*(c3*x1 + c4))` | 24 | biomodels, jws | 2013 |
| `c0*(c1*exp(c2*x1) + 1)/(c0 + c3*exp(c2*x1) + exp(c4*x1))` | 22 | modeldb | 2010 |
| `(c0 - x1)/(c0 + c1*(c2 - exp(c3*(c0 - x1)))*exp(c4*x1) - x1)` | 19 | modeldb | 2010 |

### Y = 2015: 472 novel forms in 1017 test pairs

| form | test models | sources | first year |
|---|---|---|---|
| `c2*(c5 - exp(c1*(c0 + x1)))*(c6 - exp(c1*(c4 - x1)))/(-c0*exp(c1*c4 - c1*x1) + c0 - c3*c4*exp(c0*c1 + c1*x1) + c3*c4 + c3*x1*exp(c0*c1 + c1*x1) - c3*x1 - x1*exp(c1*c4 - c1*x1) + x1)` | 52 | modeldb | 2015 |
| `(c0 + x1)*(c6 + exp(c1*(c2 - x1)))/(c3*(c2 - x1)*(c5 + exp(c1*(c0 + x1))) + (c0 + x1)*(c4 + exp(c1*(c2 - x1))))` | 51 | modeldb | 2015 |
| `(c0 + c1*log(c2*x1)**2)/(c3 + log(c2*x1)**2)` | 15 | biomodels_nc | 2015 |
| `(c0 + c1*log(c2/x1)**2)/(c3 + log(c2/x1)**2)` | 15 | biomodels_nc | 2015 |
| `(c0 + c1*x1)/(c2*c3*((c4 + x1)/(c3 + x1))**c5 + c2*x1*((c4 + x1)/(c3 + x1))**c5 + c3 + x1)` | 15 | biomodels_nc | 2015 |
| `(c4 + x1)/((c1 + x1)*(c0*((c2 + x1)/(c1 + x1))**c3 + c5))` | 15 | biomodels_nc | 2015 |
| `1/((c1 + ((c5*x1 + c6)/(c2 + c4*x1))**c0)*(c3 + c4*x1))` | 15 | biomodels_nc | 2015 |
| `c0*log(c2*x1)**4/(c1 + log(c2*x1)**4)` | 15 | biomodels_nc | 2015 |
| `c0*log(c2/x1)**4/(c1 + log(c2/x1)**4)` | 15 | biomodels_nc | 2015 |
| `c0*x1/((c1 + ((c2 + x1)/(c3 + x1))**c4)*(c3 + x1))` | 15 | biomodels_nc | 2015 |

### Y = 2020: 215 novel forms in 264 test pairs

| form | test models | sources | first year |
|---|---|---|---|
| `(c0 + 1/(c1 + c2*exp(c3*x1)))*(c4*exp(c5*x1) + exp(c6*x1))` | 4 | modeldb | 2021 |
| `(c0 + 1/(c2*exp(c5*x1) + c4))/(c1 + exp(c3*x1))` | 4 | modeldb | 2021 |
| `c3*(c0 + 1/(c7 + exp(c1*x1)))/(c2 + exp(c4*c5 + c4*c6*x1 + c5*x1 + c6*x1**2))` | 4 | modeldb | 2021 |
| `(c1 + c2*exp(c7*x1))/(c4 + c5*x1 + c6*exp(c0*x1) + exp(c3*x1))` | 3 | modeldb | 2020 |
| `c0*exp((c1 + c2*x1)*(c3 + x1)) + c4` | 3 | modeldb | 2021 |
| `c3*(c6 + exp(c4*x1))/(c1 + c2*x1 + (c5 + exp(c4*x1))*exp(c0*x1))` | 3 | modeldb | 2022 |
| `c0*(c2 + x1)**2/(c1 + (c2 + x1)**2) + c3` | 2 | biomodels_nc | 2021 |
| `c0*exp(c2/(c1 + x1))/(c1 + x1)**(3/2)` | 2 | modeldb | 2021 |
| `(c0 - x1)/(c1 + exp(c2*(c0 - x1)))` | 2 | modeldb | 2020 |
| `c0*x1/(c5 + exp(c1*x1)) + c2*x1/(c6 + exp(c3*x1)) + c4` | 2 | modeldb | 2020 |


# Data-adjudicated test of the learned priors

Do the priors, which learn what people publish, put their mass on the forms that real data prefer? Design and definitions: `hsr/datatest.py`; settings: `config/datatest.yaml`; built by `snakemake --use-conda --cores 1 datatest` from the artifacts of GitHub Actions run 46672586130 (fits and evidence; units filter, subfield-only fits and report: 46747185908) (`.github/workflows/datatest.yml`).

Compute: 54.6 CPU hours (PySR 1.3, canonicalising its equations 0.7, prior fits and samples 12.0, evidence 36.3 in 40 shards, prior scores 0.1, units filter 4.3 (wall time x processes)). PySR runs that failed: 0.

## Data

| family | subfield | datasets (eligible) | points | published forms | L1 leaves out | source | licence |
|---|---|---|---|---|---|---|---|
| forage | ecology | 40 (133) | 714 | 7 | biocat | FoRAGE v2021.2 (Uiterwaal et al. 2022 Ecology 103:e3706), experiments with prey replaced | CC-BY-NC-SA 4.0 |
| r_pk | pharmacology | 18 (18) | 198 | 9 | curvelib, nlmixr2lib | R datasets Indometh, Theoph (Pinheiro & Bates 2000) | R datasets package (GPL-2 | GPL-3) |
| r_growth | ecology | 19 (19) | 119 | 9 | curvelib | R datasets Orange, Loblolly (Pinheiro & Bates 2000) | R datasets package (GPL-2 | GPL-3) |
| r_co2 | ecology | 12 (12) | 84 | 9 | curvelib | R datasets CO2 (Potvin et al. 1990; Pinheiro & Bates 2000) | R datasets package (GPL-2 | GPL-3) |
| r_assay | pharmacology | 11 (11) | 176 | 10 | curvelib | R datasets DNase (Davidian & Giltinan 1995) | R datasets package (GPL-2 | GPL-3) |
| r_enzyme | biochemistry | 2 (2) | 23 | 9 | curvelib | R datasets Puromycin (Treloar 1974; Bates & Watts 1988) | R datasets package (GPL-2 | GPL-3) |
| tpc | thermal | 30 (62) | 323 | 48 | thermal | rTPC 1.1.0 (Padfield et al. 2021); chlorella_tpc from Padfield et al. 2016 Ecol Lett | GPL (>= 3) |
| drc | pharmacology | 48 (48) | 1385 | 9 | curvelib | drc 4.0-0 (Ritz et al. 2015 PLoS ONE) example datasets | GPL-2 |
| bactgrowth | biochemistry | 30 (36) | 930 | 14 | ecocurves | growthrates 0.8.5 (Petzoldt) bactgrowth | GPL (>= 2) |
| microbio | biochemistry | 11 (11) | 151 | 14 | ecocurves | nlsMicrobio 1.0-0 (Baty & Delignette-Muller) example datasets | GPL-3 |
| sar | ecology | 4 (4) | 311 | 20 | ecocurves | sars 2.1.1 (Matthews et al. 2019 Ecography) species-area datasets | GPL-3 |
| agro | ecology | 7 (7) | 256 | 17 | curvelib | nlraa 1.9.10 (Miguez) example datasets | GPL-3 |
| agro_thermal | thermal | 1 (1) | 10 | 17 | curvelib | nlraa 1.9.10 (Miguez) maizeleafext | GPL-3 |

233 datasets, 4680 points. Prior sets: `L0` leaves out nothing; `L1-biocat` leaves out biocat; `L1-curvelib` leaves out curvelib; `L1-curvelib+nlmixr2lib` leaves out curvelib, nlmixr2lib; `L1-ecocurves` leaves out ecocurves; `L1-thermal` leaves out thermal; `L2-biochemistry` leaves out curvelib, ecocurves and every biochemistry model; `L2-ecology` leaves out biocat, curvelib, ecocurves and every ecology model; `L2-pharmacology` leaves out curvelib, nlmixr2lib and every pharmacology model; `L2-thermal` leaves out curvelib, thermal and every thermal model.

Candidates: 13275 distinct forms (13874 before the limits of 6 constants and 25 nodes; dropped {'nodes': 591, 'consts': 8}); 2778524 (candidate, data version) fits. Units filter (hsr.properties.scale_invariant: a change of the units of x or y must be absorbable by the constants; the data are scaled by their own RMS, so other forms, e.g. `x1`, `sqrt(x1)`, `sin(x1)`, get an amplitude or rate for free): 5176 of 13275 forms kept (check failed or timed out: 0, left out). Adjudication sets: 258–315 forms (mean 293; 803 before the units filter).

Prior fits: 60; min P(finite tree) 1.000000; samples: L1-biocat/hpy3_depth 1287 forms; L1-biocat/sym0 842 forms; L1-biocat/tree_ad3 337 forms; L1-curvelib/hpy3_depth 1258 forms; L1-curvelib/sym0 759 forms; L1-curvelib/tree_ad3 327 forms; L1-curvelib+nlmixr2lib/hpy3_depth 1357 forms; L1-curvelib+nlmixr2lib/sym0 827 forms; L1-curvelib+nlmixr2lib/tree_ad3 340 forms; L1-ecocurves/hpy3_depth 1247 forms; L1-ecocurves/sym0 869 forms; L1-ecocurves/tree_ad3 323 forms; L1-thermal/hpy3_depth 1056 forms; L1-thermal/sym0 784 forms; L1-thermal/tree_ad3 304 forms; L2-biochemistry/sym0 819 forms; L2-ecology/sym0 800 forms; L2-pharmacology/sym0 807 forms; L2-thermal/sym0 814 forms.

## (a) L1: provenance sources left out (main result)

233 datasets. Data-preferred form K* (largest evidence): published in 12% of datasets, in the L1 training forms in 32%; its data posterior mass is 0.32 (median).

| prior | log P(K*) | rank of K* | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|---|
| flat | -5.46 ± 0.02 | 128.6 ± 5.5 | -5.46 ± 0.02 | 0.00 ± 0.00 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| pub | -6.38 ± 0.10 | 114.8 ± 5.8 | -6.42 ± 0.10 | -0.59 ± 0.11 | 13.44 ± 1.78 | 0.41 ± 0.50 | 1.45 ± 0.40 |
| sym0 | -19.22 ± 0.72 | 109.8 ± 5.3 | -18.96 ± 0.46 | -4.20 ± 0.39 | 8.70 ± 1.80 | -2.22 ± 0.60 | -0.02 ± 0.44 |
| hpy2 | -16.43 ± 0.75 | 121.3 ± 5.4 | -15.64 ± 0.51 | -2.34 ± 0.30 | 9.82 ± 1.87 | -1.31 ± 0.57 | 0.54 ± 0.43 |
| hpy3_depth | -18.57 ± 0.94 | 117.2 ± 5.3 | -17.54 ± 0.62 | -2.07 ± 0.29 | 9.86 ± 1.84 | -0.93 ± 0.57 | 0.47 ± 0.41 |
| tree_ad3 | -18.81 ± 0.83 | 116.2 ± 5.4 | -18.06 ± 0.57 | -2.04 ± 0.32 | 9.21 ± 1.93 | -1.06 ± 0.57 | 0.51 ± 0.41 |
| form_ad3_depth | -18.61 ± 0.84 | 114.8 ± 5.4 | -17.83 ± 0.57 | -2.00 ± 0.31 | 9.31 ± 1.91 | -1.02 ± 0.57 | 0.52 ± 0.41 |
| fnprior_kn | -16.25 ± 0.73 | 120.8 ± 5.4 | -15.50 ± 0.50 | -2.32 ± 0.30 | 9.84 ± 1.86 | -1.30 ± 0.57 | 0.54 ± 0.43 |

Without the units filter (all 13275 forms): K* is not scale invariant in 86% of datasets (most often `x1` (16), `sqrt(x1)` (10), `sqrt(sin(x1))` (4), `c0*x1/(c1 + x1)` (3)); log BF against flat: flat 0.00, pub -0.66, sym0 -5.20, hpy2 -4.08, hpy3_depth -3.80, tree_ad3 -3.86, form_ad3_depth -3.82, fnprior_kn -4.07.

Paired differences against sym0 (mean ± SE over datasets):

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 13.76 ± 0.72 | 4.20 ± 0.39 | 5.23 ± 0.41 | 2.77 ± 0.23 | 1.91 ± 0.21 | 0.75 |
| pub | 12.84 ± 0.67 | 3.61 ± 0.32 | 4.74 ± 0.37 | 2.63 ± 0.22 | 1.47 ± 0.19 | 0.76 |
| hpy2 | 2.79 ± 0.42 | 1.86 ± 0.19 | 1.12 ± 0.39 | 0.91 ± 0.16 | 0.56 ± 0.11 | 0.67 |
| hpy3_depth | 0.65 ± 0.52 | 2.13 ± 0.20 | 1.16 ± 0.42 | 1.29 ± 0.17 | 0.49 ± 0.13 | 0.70 |
| tree_ad3 | 0.40 ± 0.42 | 2.16 ± 0.23 | 0.51 ± 0.66 | 1.16 ± 0.20 | 0.53 ± 0.15 | 0.69 |
| form_ad3_depth | 0.61 ± 0.42 | 2.20 ± 0.22 | 0.62 ± 0.63 | 1.20 ± 0.19 | 0.54 ± 0.15 | 0.69 |
| fnprior_kn | 2.97 ± 0.41 | 1.88 ± 0.18 | 1.15 ± 0.39 | 0.93 ± 0.15 | 0.56 ± 0.11 | 0.67 |

Paired differences against pub (mean ± SE over datasets):

| prior | logp_kstar − pub | log_bf_flat − pub | heldout_cv − pub | heldout_hi − pub | heldout_lo − pub | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 0.92 ± 0.11 | 0.59 ± 0.11 | 0.49 ± 0.13 | 0.14 ± 0.06 | 0.45 ± 0.09 | 0.55 |
| sym0 | -12.84 ± 0.67 | -3.61 ± 0.32 | -4.74 ± 0.37 | -2.63 ± 0.22 | -1.47 ± 0.19 | 0.24 |
| hpy2 | -10.05 ± 0.72 | -1.75 ± 0.26 | -3.62 ± 0.52 | -1.72 ± 0.20 | -0.91 ± 0.16 | 0.36 |
| hpy3_depth | -12.19 ± 0.90 | -1.48 ± 0.24 | -3.58 ± 0.57 | -1.34 ± 0.20 | -0.98 ± 0.16 | 0.39 |
| tree_ad3 | -12.44 ± 0.79 | -1.45 ± 0.28 | -4.23 ± 0.79 | -1.47 ± 0.22 | -0.93 ± 0.18 | 0.41 |
| form_ad3_depth | -12.23 ± 0.80 | -1.41 ± 0.26 | -4.13 ± 0.76 | -1.43 ± 0.21 | -0.93 ± 0.18 | 0.41 |
| fnprior_kn | -9.87 ± 0.70 | -1.73 ± 0.25 | -3.59 ± 0.52 | -1.70 ± 0.20 | -0.90 ± 0.16 | 0.36 |

log Bayes factor against the flat prior, by family:

| family | n | flat | pub | sym0 | hpy2 | hpy3_depth | tree_ad3 | form_ad3_depth | fnprior_kn |
|---|---|---|---|---|---|---|---|---|---|
| agro | 7 | 0.00 | -0.32 | -7.05 | -2.24 | -3.50 | -3.23 | -3.23 | -2.24 |
| agro_thermal | 1 | 0.00 | -0.14 | -0.63 | -1.37 | -1.79 | -1.76 | -1.76 | -1.37 |
| bactgrowth | 30 | 0.00 | -4.18 | -13.37 | -7.90 | -7.91 | -7.70 | -7.68 | -7.90 |
| drc | 48 | 0.00 | -0.63 | -7.02 | -5.49 | -4.85 | -5.41 | -5.22 | -5.42 |
| forage | 40 | 0.00 | 0.59 | -0.41 | 0.37 | 0.65 | 0.85 | 0.85 | 0.37 |
| microbio | 11 | 0.00 | -3.11 | -5.91 | -1.33 | -1.10 | -0.62 | -0.62 | -1.33 |
| r_assay | 11 | 0.00 | 1.10 | -2.87 | 0.86 | 1.92 | 2.04 | 2.04 | 0.86 |
| r_co2 | 12 | 0.00 | 0.50 | -2.20 | -1.22 | -0.10 | -0.16 | -0.16 | -1.22 |
| r_enzyme | 2 | 0.00 | 0.84 | -4.85 | -1.40 | -0.53 | -0.44 | -0.44 | -1.40 |
| r_growth | 19 | 0.00 | 0.51 | 3.32 | 2.32 | 1.63 | 1.70 | 1.70 | 2.32 |
| r_pk | 18 | 0.00 | 0.05 | -5.10 | -2.33 | -1.28 | -1.00 | -1.00 | -2.33 |
| sar | 4 | 0.00 | 0.23 | -5.37 | -1.50 | -0.89 | -0.66 | -0.66 | -1.50 |
| tpc | 30 | 0.00 | 0.00 | 0.30 | -0.52 | -0.75 | -0.65 | -0.65 | -0.52 |
| family-balanced mean | | 0.00 | -0.35 | -3.94 | -1.67 | -1.42 | -1.31 | -1.29 | -1.67 |

log P(K*) when K* is / is not among the training forms of the set:

| prior | K* seen | K* novel |
|---|---|---|
| flat | -5.50 ± 0.03 (n=75) | -5.44 ± 0.02 (n=158) |
| pub | -5.47 ± 0.17 (n=75) | -6.81 ± 0.12 (n=158) |
| sym0 | -9.59 ± 0.65 (n=75) | -23.79 ± 0.78 (n=158) |
| hpy2 | -6.17 ± 0.39 (n=75) | -21.30 ± 0.85 (n=158) |
| hpy3_depth | -5.44 ± 0.34 (n=75) | -24.80 ± 1.07 (n=158) |
| tree_ad3 | -5.03 ± 0.32 (n=75) | -25.36 ± 0.80 (n=158) |
| form_ad3_depth | -5.03 ± 0.32 (n=75) | -25.05 ± 0.83 (n=158) |
| fnprior_kn | -6.17 ± 0.39 (n=75) | -21.03 ± 0.83 (n=158) |

### (d) circularity at L1: candidate set restricted

published forms only: 233 datasets.

| prior | log P(K*) | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|
| flat | -2.25 ± 0.04 | -2.25 ± 0.04 | 0.00 ± 0.00 | 3.67 ± 2.55 | -4.11 ± 0.77 | -3.61 ± 1.15 |
| pub | -2.32 ± 0.07 | -2.41 ± 0.06 | -0.01 ± 0.04 | 3.69 ± 2.54 | -4.10 ± 0.77 | -3.73 ± 1.15 |
| sym0 | -7.86 ± 0.39 | -8.19 ± 0.33 | -2.56 ± 0.25 | 2.71 ± 2.40 | -6.14 ± 0.83 | -4.74 ± 1.15 |
| hpy2 | -4.58 ± 0.26 | -4.87 ± 0.19 | -0.97 ± 0.13 | 3.36 ± 2.49 | -5.17 ± 0.81 | -4.55 ± 1.15 |
| hpy3_depth | -4.82 ± 0.35 | -5.08 ± 0.28 | -0.86 ± 0.15 | 3.90 ± 2.44 | -5.04 ± 0.81 | -4.16 ± 1.15 |
| tree_ad3 | -5.89 ± 0.44 | -6.09 ± 0.36 | -1.07 ± 0.21 | 4.22 ± 2.38 | -5.16 ± 0.81 | -3.83 ± 1.14 |
| form_ad3_depth | -5.47 ± 0.40 | -5.70 ± 0.32 | -0.96 ± 0.19 | 4.22 ± 2.39 | -5.11 ± 0.81 | -3.85 ± 1.14 |
| fnprior_kn | -4.56 ± 0.25 | -4.86 ± 0.19 | -0.97 ± 0.13 | 3.36 ± 2.49 | -5.17 ± 0.81 | -4.55 ± 1.15 |

Against sym0:

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 5.61 ± 0.38 | 2.56 ± 0.25 | 0.96 ± 0.50 | 2.03 ± 0.24 | 1.13 ± 0.21 | 0.64 |
| pub | 5.54 ± 0.36 | 2.55 ± 0.24 | 0.98 ± 0.47 | 2.04 ± 0.23 | 1.01 ± 0.20 | 0.66 |
| hpy2 | 3.29 ± 0.22 | 1.59 ± 0.15 | 0.64 ± 0.31 | 0.97 ± 0.15 | 0.19 ± 0.11 | 0.73 |
| hpy3_depth | 3.04 ± 0.27 | 1.70 ± 0.14 | 1.19 ± 0.28 | 1.10 ± 0.18 | 0.58 ± 0.11 | 0.75 |
| tree_ad3 | 1.97 ± 0.33 | 1.49 ± 0.14 | 1.51 ± 0.26 | 0.98 ± 0.22 | 0.92 ± 0.11 | 0.68 |
| form_ad3_depth | 2.40 ± 0.31 | 1.60 ± 0.14 | 1.51 ± 0.27 | 1.02 ± 0.21 | 0.89 ± 0.11 | 0.71 |
| fnprior_kn | 3.30 ± 0.22 | 1.59 ± 0.15 | 0.64 ± 0.31 | 0.97 ± 0.15 | 0.19 ± 0.11 | 0.73 |

published forms removed (PySR and sym0 forms): 233 datasets.

| prior | log P(K*) | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|
| flat | -5.41 ± 0.02 | -5.41 ± 0.02 | 0.00 ± 0.00 | 13.85 ± 1.81 | 0.46 ± 0.49 | 1.89 ± 0.40 |
| pub | -6.51 ± 0.10 | -6.47 ± 0.09 | -0.75 ± 0.11 | 13.34 ± 1.78 | 0.29 ± 0.49 | 1.45 ± 0.40 |
| sym0 | -19.54 ± 0.70 | -19.32 ± 0.45 | -4.54 ± 0.40 | 9.11 ± 1.78 | -2.04 ± 0.57 | -0.11 ± 0.44 |
| hpy2 | -17.09 ± 0.73 | -16.23 ± 0.50 | -2.68 ± 0.30 | 9.87 ± 1.86 | -1.44 ± 0.55 | 0.52 ± 0.43 |
| hpy3_depth | -19.68 ± 0.93 | -18.44 ± 0.60 | -2.52 ± 0.29 | 9.61 ± 1.84 | -1.23 ± 0.56 | 0.33 ± 0.42 |
| tree_ad3 | -19.89 ± 0.79 | -19.01 ± 0.54 | -2.62 ± 0.32 | 8.75 ± 1.91 | -1.46 ± 0.56 | 0.24 ± 0.43 |
| form_ad3_depth | -19.63 ± 0.80 | -18.77 ± 0.54 | -2.57 ± 0.31 | 8.87 ± 1.90 | -1.41 ± 0.56 | 0.26 ± 0.43 |
| fnprior_kn | -16.90 ± 0.72 | -16.08 ± 0.49 | -2.66 ± 0.30 | 9.89 ± 1.86 | -1.42 ± 0.55 | 0.52 ± 0.43 |

Against sym0:

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 14.13 ± 0.70 | 4.54 ± 0.40 | 4.73 ± 0.41 | 2.50 ± 0.23 | 2.00 ± 0.21 | 0.77 |
| pub | 13.04 ± 0.67 | 3.78 ± 0.33 | 4.23 ± 0.38 | 2.33 ± 0.22 | 1.56 ± 0.20 | 0.82 |
| hpy2 | 2.46 ± 0.43 | 1.86 ± 0.19 | 0.76 ± 0.39 | 0.60 ± 0.16 | 0.63 ± 0.12 | 0.69 |
| hpy3_depth | -0.14 ± 0.55 | 2.02 ± 0.20 | 0.50 ± 0.41 | 0.81 ± 0.18 | 0.44 ± 0.15 | 0.73 |
| tree_ad3 | -0.34 ± 0.43 | 1.91 ± 0.22 | -0.36 ± 0.65 | 0.59 ± 0.21 | 0.35 ± 0.16 | 0.72 |
| form_ad3_depth | -0.09 ± 0.43 | 1.96 ± 0.22 | -0.24 ± 0.62 | 0.63 ± 0.20 | 0.37 ± 0.16 | 0.72 |
| fnprior_kn | 2.64 ± 0.42 | 1.88 ± 0.19 | 0.78 ± 0.39 | 0.62 ± 0.15 | 0.63 ± 0.12 | 0.69 |

Gain over sym0 in log BF against flat, by candidate set (mean over datasets in both):

| prior | all | published only | published removed |
|---|---|---|---|
| flat | 4.20 ± 0.39 | 2.56 ± 0.25 | 4.54 ± 0.40 |
| pub | 3.61 ± 0.32 | 2.55 ± 0.24 | 3.78 ± 0.33 |
| sym0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| hpy2 | 1.86 ± 0.19 | 1.59 ± 0.15 | 1.86 ± 0.19 |
| hpy3_depth | 2.13 ± 0.20 | 1.70 ± 0.14 | 2.02 ± 0.20 |
| tree_ad3 | 2.16 ± 0.23 | 1.49 ± 0.14 | 1.91 ± 0.22 |
| form_ad3_depth | 2.20 ± 0.22 | 1.60 ± 0.14 | 1.96 ± 0.22 |
| fnprior_kn | 1.88 ± 0.18 | 1.59 ± 0.15 | 1.88 ± 0.19 |

## (b) Calibration (L1)

Every (dataset, candidate) pair of the adjudication sets, binned by the prior's renormalised mass. If the data were drawn from the prior, the mean data posterior would equal the mean prior mass in every bin.

| prior mass bin (tree_ad3) | pairs | mean prior mass | mean data posterior | P(K = K*) | data / prior |
|---|---|---|---|---|---|
| < 1e-8 | 28616 | 8.09e-10 | 3.84e-03 | 0.004 | 4751490.44 |
| 1e-8–1e-6 | 9220 | 1.01e-07 | 3.01e-03 | 0.003 | 29791.85 |
| 1e-6–1e-5 | 1139 | 3.85e-06 | 1.47e-03 | 0.002 | 383.06 |
| 1e-5–1e-4 | 3417 | 4.50e-05 | 3.14e-03 | 0.001 | 69.79 |
| 1e-4–1e-3 | 3146 | 4.61e-04 | 5.58e-03 | 0.007 | 12.11 |
| 1e-3–0.01 | 6093 | 4.32e-03 | 5.67e-03 | 0.004 | 1.31 |
| 0.01–0.1 | 4641 | 3.81e-02 | 6.59e-03 | 0.009 | 0.17 |
| > 0.1 | 227 | 1.25e-01 | 7.03e-04 | 0.000 | 0.01 |

| convention artefacts (tree_ad3): prior ≫ data | prior mass (sum over datasets) | data mass | candidate in | data-preferred in |
|---|---|---|---|---|
| `c0*x1` | 26.15 | 4.12 | 233 | 11 |
| `c0*x1**3` | 17.50 | 0.03 | 233 | 0 |
| `c0*x1**2` | 17.50 | 0.13 | 233 | 0 |
| `c0*x1 + c1` | 18.38 | 1.35 | 233 | 2 |
| `c0*x1/(c1 + x1)` | 22.22 | 9.26 | 232 | 16 |
| `c0*x1**4` | 11.16 | 0.01 | 156 | 0 |
| `c0/x1**2` | 9.68 | 0.00 | 151 | 0 |
| `c0/x1**3` | 9.54 | 0.00 | 149 | 0 |
| `c0*x1**c1` | 9.68 | 0.79 | 151 | 0 |
| `c0/(c1 + x1)` | 8.25 | 1.11 | 230 | 1 |
| `c0*x1**(3/2)` | 6.34 | 0.00 | 77 | 0 |
| `c0*x1**2 + c1` | 4.56 | 0.19 | 233 | 0 |

| neglected forms (tree_ad3): data ≫ prior | prior mass (sum over datasets) | data mass | candidate in | data-preferred in |
|---|---|---|---|---|
| `c0*exp(c2*exp(c3*x1))/(c4 + exp(c5*x1*exp(c1*x1)))` | 0.00 | 6.06 | 42 | 7 |
| `c0*(c1*x1)**(c2 - exp(c3*x1))` | 0.00 | 5.49 | 38 | 6 |
| `-c0*exp(c1*x1) + c0` | 0.63 | 4.77 | 106 | 4 |
| `c0*x1/(c1*x1**2 + c2 + x1)` | 0.67 | 4.75 | 159 | 6 |
| `exp(c0*exp(c1*x1**2 + c2*x1 + c3*x1*exp(c4*x1)))` | 0.00 | 3.56 | 82 | 9 |
| `x1**(c0 + exp(c1*(c2 + x1)))*(c3*x1 + c4)` | 0.00 | 3.08 | 38 | 3 |
| `c0/(c1*x1 + exp(c2*x1))` | 0.00 | 2.66 | 151 | 6 |
| `x1**3*(c0 + c1*x1)*(c2 + x1)` | 0.00 | 2.55 | 31 | 6 |
| `c0*exp(-exp(c1*x1))` | 1.10 | 3.63 | 159 | 4 |
| `c0/(c1 + sqrt(x1))` | 0.00 | 2.34 | 4 | 2 |
| `x1**3*(c0*x1 + c1)` | 0.00 | 2.33 | 31 | 7 |
| `c0/(c1*x1*exp(c2*x1**2) + exp(c3*exp(c4*x1 - x1**2)))` | 0.00 | 2.29 | 43 | 3 |

| prior mass bin (hpy3_depth) | pairs | mean prior mass | mean data posterior | P(K = K*) | data / prior |
|---|---|---|---|---|---|
| < 1e-8 | 22273 | 7.70e-10 | 4.39e-03 | 0.005 | 5703173.55 |
| 1e-8–1e-6 | 6987 | 2.26e-07 | 2.26e-03 | 0.002 | 9995.77 |
| 1e-6–1e-5 | 4277 | 3.91e-06 | 3.15e-03 | 0.003 | 805.77 |
| 1e-5–1e-4 | 6163 | 4.27e-05 | 3.35e-03 | 0.003 | 78.54 |
| 1e-4–1e-3 | 6270 | 4.53e-04 | 3.53e-03 | 0.003 | 7.80 |
| 1e-3–0.01 | 5746 | 3.04e-03 | 6.18e-03 | 0.005 | 2.03 |
| 0.01–0.1 | 4468 | 3.93e-02 | 5.36e-03 | 0.006 | 0.14 |
| > 0.1 | 315 | 1.16e-01 | 1.17e-02 | 0.032 | 0.10 |

| convention artefacts (hpy3_depth): prior ≫ data | prior mass (sum over datasets) | data mass | candidate in | data-preferred in |
|---|---|---|---|---|
| `c0*x1` | 27.71 | 4.12 | 233 | 11 |
| `c0*x1**3` | 17.99 | 0.03 | 233 | 0 |
| `c0*x1**2` | 17.99 | 0.13 | 233 | 0 |
| `c0*x1 + c1` | 16.05 | 1.35 | 233 | 2 |
| `c0*x1**4` | 11.42 | 0.01 | 156 | 0 |
| `c0/x1**2` | 9.79 | 0.00 | 151 | 0 |
| `c0/x1**3` | 9.64 | 0.00 | 149 | 0 |
| `c0*x1**c1` | 9.79 | 0.79 | 151 | 0 |
| `c0/(c1 + x1)` | 8.66 | 1.11 | 230 | 1 |
| `c0*x1/(c1 + x1)` | 16.41 | 9.26 | 232 | 16 |
| `c0*x1**2 + c1` | 6.90 | 0.19 | 233 | 0 |
| `c0*x1**(3/2)` | 6.57 | 0.00 | 77 | 0 |

| neglected forms (hpy3_depth): data ≫ prior | prior mass (sum over datasets) | data mass | candidate in | data-preferred in |
|---|---|---|---|---|
| `c0*exp(c2*exp(c3*x1))/(c4 + exp(c5*x1*exp(c1*x1)))` | 0.00 | 6.06 | 42 | 7 |
| `c0*(c1*x1)**(c2 - exp(c3*x1))` | 0.00 | 5.49 | 38 | 6 |
| `c0*x1/(c1*x1**2 + c2 + x1)` | 0.09 | 4.75 | 159 | 6 |
| `-c0*exp(c1*x1) + c0` | 0.79 | 4.77 | 106 | 4 |
| `exp(c0*exp(c1*x1**2 + c2*x1 + c3*x1*exp(c4*x1)))` | 0.00 | 3.56 | 82 | 9 |
| `x1**(c0 + exp(c1*(c2 + x1)))*(c3*x1 + c4)` | 0.00 | 3.08 | 38 | 3 |
| `c0*exp(-exp(c1*x1))` | 1.06 | 3.63 | 159 | 4 |
| `c0/(c1*x1 + exp(c2*x1))` | 0.10 | 2.66 | 151 | 6 |
| `x1**3*(c0 + c1*x1)*(c2 + x1)` | 0.00 | 2.55 | 31 | 6 |
| `c0/(c1 + sqrt(x1))` | 0.00 | 2.34 | 4 | 2 |
| `x1**3*(c0*x1 + c1)` | 0.00 | 2.33 | 31 | 7 |
| `c0/(c1*x1*exp(c2*x1**2) + exp(c3*exp(c4*x1 - x1**2)))` | 0.00 | 2.29 | 43 | 3 |

| prior mass bin (sym0) | pairs | mean prior mass | mean data posterior | P(K = K*) | data / prior |
|---|---|---|---|---|---|
| < 1e-8 | 28668 | 8.25e-10 | 3.58e-03 | 0.004 | 4347579.97 |
| 1e-8–1e-6 | 11758 | 2.21e-07 | 3.74e-03 | 0.003 | 16966.98 |
| 1e-6–1e-5 | 6260 | 3.57e-06 | 4.84e-03 | 0.005 | 1354.22 |
| 1e-5–1e-4 | 4428 | 3.53e-05 | 6.22e-03 | 0.005 | 175.88 |
| 1e-4–1e-3 | 2732 | 2.77e-04 | 5.98e-03 | 0.007 | 21.58 |
| 1e-3–0.01 | 1885 | 4.77e-03 | 3.08e-03 | 0.002 | 0.65 |
| 0.01–0.1 | 454 | 3.78e-02 | 3.86e-03 | 0.004 | 0.10 |
| > 0.1 | 314 | 6.56e-01 | 1.43e-02 | 0.035 | 0.02 |

| prior mass bin (pub) | pairs | mean prior mass | mean data posterior | P(K = K*) | data / prior |
|---|---|---|---|---|---|
| 1e-5–1e-4 | 6479 | 6.91e-05 | 6.29e-03 | 0.006 | 90.98 |
| 1e-4–1e-3 | 401 | 4.06e-04 | 1.69e-03 | 0.002 | 4.17 |
| 1e-3–0.01 | 47552 | 2.53e-03 | 3.52e-03 | 0.004 | 1.39 |
| 0.01–0.1 | 1782 | 1.98e-02 | 1.30e-02 | 0.014 | 0.66 |
| > 0.1 | 285 | 2.70e-01 | 2.95e-03 | 0.000 | 0.01 |

## (a) L2: the whole subfield left out

233 datasets. Data-preferred form K* (largest evidence): published in 12% of datasets, in the L2 training forms in 30%; its data posterior mass is 0.32 (median).

| prior | log P(K*) | rank of K* | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|---|
| flat | -5.46 ± 0.02 | 128.6 ± 5.5 | -5.46 ± 0.02 | 0.00 ± 0.00 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| pub | -8.76 ± 0.21 | 117.6 ± 5.9 | -8.97 ± 0.11 | -0.75 ± 0.18 | 12.12 ± 1.83 | -0.31 ± 0.55 | 1.04 ± 0.42 |
| sym0 | -19.27 ± 0.72 | 109.6 ± 5.3 | -19.00 ± 0.46 | -4.21 ± 0.39 | 8.67 ± 1.81 | -2.22 ± 0.60 | -0.02 ± 0.44 |
| hpy2 | -16.51 ± 0.77 | 121.0 ± 5.4 | -15.75 ± 0.52 | -2.30 ± 0.31 | 9.85 ± 1.87 | -1.34 ± 0.57 | 0.56 ± 0.43 |
| hpy3_depth | -18.77 ± 0.94 | 118.4 ± 5.2 | -17.92 ± 0.63 | -2.14 ± 0.30 | 9.65 ± 1.84 | -1.07 ± 0.58 | 0.37 ± 0.41 |
| tree_ad3 | -19.04 ± 0.81 | 117.4 ± 5.3 | -18.37 ± 0.56 | -2.15 ± 0.33 | 8.90 ± 1.94 | -1.23 ± 0.58 | 0.38 ± 0.42 |
| form_ad3_depth | -18.81 ± 0.82 | 116.4 ± 5.3 | -18.12 ± 0.56 | -2.10 ± 0.32 | 9.05 ± 1.92 | -1.18 ± 0.58 | 0.39 ± 0.42 |
| fnprior_kn | -16.25 ± 0.74 | 120.4 ± 5.4 | -15.55 ± 0.50 | -2.28 ± 0.30 | 9.87 ± 1.87 | -1.32 ± 0.57 | 0.56 ± 0.43 |

Paired differences against sym0 (mean ± SE over datasets):

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 13.81 ± 0.72 | 4.21 ± 0.39 | 5.26 ± 0.40 | 2.77 ± 0.23 | 1.91 ± 0.21 | 0.74 |
| pub | 10.51 ± 0.62 | 3.47 ± 0.26 | 3.46 ± 0.35 | 1.92 ± 0.18 | 1.06 ± 0.18 | 0.74 |
| hpy2 | 2.76 ± 0.43 | 1.92 ± 0.18 | 1.18 ± 0.39 | 0.89 ± 0.16 | 0.58 ± 0.11 | 0.67 |
| hpy3_depth | 0.51 ± 0.52 | 2.08 ± 0.19 | 0.99 ± 0.42 | 1.16 ± 0.18 | 0.39 ± 0.13 | 0.68 |
| tree_ad3 | 0.23 ± 0.42 | 2.06 ± 0.22 | 0.24 ± 0.67 | 1.00 ± 0.21 | 0.40 ± 0.15 | 0.69 |
| form_ad3_depth | 0.46 ± 0.42 | 2.11 ± 0.21 | 0.38 ± 0.63 | 1.04 ± 0.20 | 0.41 ± 0.15 | 0.69 |
| fnprior_kn | 3.02 ± 0.41 | 1.93 ± 0.18 | 1.21 ± 0.39 | 0.90 ± 0.16 | 0.58 ± 0.11 | 0.67 |

Paired differences against pub (mean ± SE over datasets):

| prior | logp_kstar − pub | log_bf_flat − pub | heldout_cv − pub | heldout_hi − pub | heldout_lo − pub | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 3.30 ± 0.21 | 0.75 ± 0.18 | 1.81 ± 0.20 | 0.85 ± 0.15 | 0.85 ± 0.10 | 0.55 |
| sym0 | -10.51 ± 0.62 | -3.47 ± 0.26 | -3.46 ± 0.35 | -1.92 ± 0.18 | -1.06 ± 0.18 | 0.26 |
| hpy2 | -7.75 ± 0.67 | -1.55 ± 0.18 | -2.27 ± 0.47 | -1.03 ± 0.16 | -0.48 ± 0.14 | 0.24 |
| hpy3_depth | -10.01 ± 0.84 | -1.39 ± 0.17 | -2.47 ± 0.52 | -0.76 ± 0.14 | -0.67 ± 0.14 | 0.16 |
| tree_ad3 | -10.29 ± 0.68 | -1.41 ± 0.21 | -3.22 ± 0.76 | -0.92 ± 0.17 | -0.66 ± 0.15 | 0.16 |
| form_ad3_depth | -10.05 ± 0.69 | -1.35 ± 0.19 | -3.07 ± 0.71 | -0.87 ± 0.16 | -0.65 ± 0.15 | 0.16 |
| fnprior_kn | -7.49 ± 0.64 | -1.54 ± 0.18 | -2.25 ± 0.46 | -1.02 ± 0.16 | -0.48 ± 0.14 | 0.24 |

log Bayes factor against the flat prior, by family:

| family | n | flat | pub | sym0 | hpy2 | hpy3_depth | tree_ad3 | form_ad3_depth | fnprior_kn |
|---|---|---|---|---|---|---|---|---|---|
| agro | 7 | 0.00 | -4.06 | -7.48 | -2.75 | -4.74 | -4.30 | -4.29 | -2.75 |
| agro_thermal | 1 | 0.00 | -1.33 | -0.63 | -1.41 | -1.78 | -1.74 | -1.74 | -1.41 |
| bactgrowth | 30 | 0.00 | -3.78 | -13.38 | -7.96 | -8.60 | -8.35 | -8.30 | -7.96 |
| drc | 48 | 0.00 | -2.55 | -6.98 | -5.50 | -4.70 | -5.32 | -5.10 | -5.43 |
| forage | 40 | 0.00 | 1.46 | -0.44 | 0.60 | 0.88 | 1.04 | 1.04 | 0.60 |
| microbio | 11 | 0.00 | -2.24 | -5.89 | -1.36 | -1.68 | -1.51 | -1.51 | -1.36 |
| r_assay | 11 | 0.00 | 3.04 | -2.93 | 0.84 | 1.95 | 2.08 | 2.08 | 0.84 |
| r_co2 | 12 | 0.00 | 0.17 | -2.12 | -1.16 | -0.40 | -0.51 | -0.51 | -1.16 |
| r_enzyme | 2 | 0.00 | -0.41 | -4.92 | -1.56 | -0.83 | -0.74 | -0.74 | -1.56 |
| r_growth | 19 | 0.00 | 2.50 | 3.30 | 2.65 | 2.15 | 2.15 | 2.15 | 2.65 |
| r_pk | 18 | 0.00 | -0.92 | -5.09 | -2.30 | -1.31 | -1.05 | -1.05 | -2.30 |
| sar | 4 | 0.00 | -0.65 | -5.60 | -1.40 | -0.93 | -1.11 | -1.11 | -1.40 |
| tpc | 30 | 0.00 | -0.17 | 0.30 | -0.54 | -0.82 | -0.72 | -0.71 | -0.54 |
| family-balanced mean | | 0.00 | -0.69 | -3.99 | -1.68 | -1.60 | -1.54 | -1.52 | -1.68 |

log P(K*) when K* is / is not among the training forms of the set:

| prior | K* seen | K* novel |
|---|---|---|
| flat | -5.49 ± 0.03 (n=71) | -5.45 ± 0.02 (n=162) |
| pub | -4.64 ± 0.37 (n=71) | -10.56 ± 0.01 (n=162) |
| sym0 | -9.55 ± 0.68 (n=71) | -23.53 ± 0.78 (n=162) |
| hpy2 | -6.09 ± 0.43 (n=71) | -21.08 ± 0.87 (n=162) |
| hpy3_depth | -5.34 ± 0.37 (n=71) | -24.65 ± 1.05 (n=162) |
| tree_ad3 | -5.04 ± 0.36 (n=71) | -25.18 ± 0.75 (n=162) |
| form_ad3_depth | -5.04 ± 0.36 (n=71) | -24.85 ± 0.79 (n=162) |
| fnprior_kn | -6.09 ± 0.43 (n=71) | -20.70 ± 0.83 (n=162) |

### (d) circularity at L2: candidate set restricted

published forms only: 233 datasets.

| prior | log P(K*) | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|
| flat | -2.25 ± 0.04 | -2.25 ± 0.04 | 0.00 ± 0.00 | 3.67 ± 2.55 | -4.11 ± 0.77 | -3.61 ± 1.15 |
| pub | -4.69 ± 0.21 | -4.90 ± 0.15 | -1.05 ± 0.14 | 2.90 ± 2.44 | -4.83 ± 0.79 | -4.26 ± 1.14 |
| sym0 | -7.90 ± 0.39 | -8.24 ± 0.33 | -2.57 ± 0.25 | 2.71 ± 2.40 | -6.14 ± 0.83 | -4.77 ± 1.15 |
| hpy2 | -5.29 ± 0.30 | -5.49 ± 0.22 | -1.04 ± 0.14 | 3.18 ± 2.49 | -5.30 ± 0.81 | -4.72 ± 1.15 |
| hpy3_depth | -5.88 ± 0.36 | -6.08 ± 0.28 | -1.30 ± 0.18 | 3.33 ± 2.43 | -5.29 ± 0.82 | -4.61 ± 1.15 |
| tree_ad3 | -7.02 ± 0.44 | -7.18 ± 0.36 | -1.59 ± 0.23 | 3.66 ± 2.38 | -5.46 ± 0.81 | -4.37 ± 1.14 |
| form_ad3_depth | -6.63 ± 0.41 | -6.82 ± 0.32 | -1.47 ± 0.21 | 3.68 ± 2.39 | -5.42 ± 0.81 | -4.39 ± 1.14 |
| fnprior_kn | -5.27 ± 0.29 | -5.48 ± 0.22 | -1.04 ± 0.14 | 3.18 ± 2.49 | -5.30 ± 0.81 | -4.72 ± 1.15 |

Against sym0:

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 5.65 ± 0.38 | 2.57 ± 0.25 | 0.95 ± 0.50 | 2.03 ± 0.24 | 1.15 ± 0.21 | 0.65 |
| pub | 3.22 ± 0.29 | 1.52 ± 0.17 | 0.18 ± 0.39 | 1.31 ± 0.19 | 0.50 ± 0.15 | 0.64 |
| hpy2 | 2.62 ± 0.23 | 1.53 ± 0.15 | 0.47 ± 0.30 | 0.84 ± 0.15 | 0.05 ± 0.11 | 0.71 |
| hpy3_depth | 2.03 ± 0.26 | 1.27 ± 0.14 | 0.61 ± 0.28 | 0.85 ± 0.18 | 0.16 ± 0.11 | 0.62 |
| tree_ad3 | 0.88 ± 0.31 | 0.98 ± 0.13 | 0.95 ± 0.24 | 0.69 ± 0.21 | 0.40 ± 0.11 | 0.61 |
| form_ad3_depth | 1.27 ± 0.30 | 1.09 ± 0.13 | 0.96 ± 0.25 | 0.72 ± 0.21 | 0.38 ± 0.10 | 0.64 |
| fnprior_kn | 2.63 ± 0.23 | 1.53 ± 0.15 | 0.47 ± 0.30 | 0.84 ± 0.15 | 0.05 ± 0.11 | 0.71 |

published forms removed (PySR and sym0 forms): 233 datasets.

| prior | log P(K*) | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|
| flat | -5.41 ± 0.02 | -5.41 ± 0.02 | 0.00 ± 0.00 | 13.85 ± 1.81 | 0.46 ± 0.49 | 1.89 ± 0.40 |
| pub | -9.14 ± 0.17 | -9.12 ± 0.09 | -1.26 ± 0.16 | 11.86 ± 1.83 | -0.56 ± 0.53 | 1.00 ± 0.43 |
| sym0 | -19.61 ± 0.70 | -19.38 ± 0.45 | -4.57 ± 0.40 | 9.08 ± 1.78 | -2.03 ± 0.57 | -0.13 ± 0.44 |
| hpy2 | -17.12 ± 0.75 | -16.24 ± 0.51 | -2.66 ± 0.30 | 9.92 ± 1.87 | -1.45 ± 0.55 | 0.54 ± 0.43 |
| hpy3_depth | -19.78 ± 0.92 | -18.72 ± 0.61 | -2.65 ± 0.30 | 9.38 ± 1.85 | -1.37 ± 0.56 | 0.22 ± 0.42 |
| tree_ad3 | -20.05 ± 0.77 | -19.19 ± 0.53 | -2.76 ± 0.33 | 8.45 ± 1.94 | -1.63 ± 0.57 | 0.12 ± 0.43 |
| form_ad3_depth | -19.81 ± 0.78 | -18.94 ± 0.53 | -2.70 ± 0.32 | 8.61 ± 1.92 | -1.57 ± 0.57 | 0.14 ± 0.43 |
| fnprior_kn | -16.86 ± 0.73 | -16.04 ± 0.49 | -2.65 ± 0.30 | 9.94 ± 1.87 | -1.43 ± 0.55 | 0.54 ± 0.43 |

Against sym0:

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 14.20 ± 0.70 | 4.57 ± 0.40 | 4.77 ± 0.41 | 2.49 ± 0.23 | 2.02 ± 0.21 | 0.78 |
| pub | 10.47 ± 0.64 | 3.31 ± 0.27 | 2.78 ± 0.36 | 1.47 ± 0.18 | 1.13 ± 0.18 | 0.75 |
| hpy2 | 2.49 ± 0.45 | 1.91 ± 0.19 | 0.84 ± 0.39 | 0.58 ± 0.16 | 0.66 ± 0.12 | 0.70 |
| hpy3_depth | -0.17 ± 0.54 | 1.93 ± 0.19 | 0.30 ± 0.41 | 0.66 ± 0.18 | 0.34 ± 0.14 | 0.72 |
| tree_ad3 | -0.44 ± 0.43 | 1.82 ± 0.22 | -0.63 ± 0.66 | 0.40 ± 0.22 | 0.24 ± 0.16 | 0.70 |
| form_ad3_depth | -0.20 ± 0.43 | 1.87 ± 0.21 | -0.47 ± 0.62 | 0.46 ± 0.20 | 0.27 ± 0.16 | 0.70 |
| fnprior_kn | 2.75 ± 0.43 | 1.93 ± 0.19 | 0.86 ± 0.38 | 0.60 ± 0.15 | 0.67 ± 0.12 | 0.70 |

Gain over sym0 in log BF against flat, by candidate set (mean over datasets in both):

| prior | all | published only | published removed |
|---|---|---|---|
| flat | 4.21 ± 0.39 | 2.57 ± 0.25 | 4.57 ± 0.40 |
| pub | 3.47 ± 0.26 | 1.52 ± 0.17 | 3.31 ± 0.27 |
| sym0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| hpy2 | 1.92 ± 0.18 | 1.53 ± 0.15 | 1.91 ± 0.19 |
| hpy3_depth | 2.08 ± 0.19 | 1.27 ± 0.14 | 1.93 ± 0.19 |
| tree_ad3 | 2.06 ± 0.22 | 0.98 ± 0.13 | 1.82 ± 0.22 |
| form_ad3_depth | 2.11 ± 0.21 | 1.09 ± 0.13 | 1.87 ± 0.21 |
| fnprior_kn | 1.93 ± 0.18 | 1.53 ± 0.15 | 1.93 ± 0.19 |

## (a) L0: all twelve sources (circular reference)

233 datasets. Data-preferred form K* (largest evidence): published in 12% of datasets, in the L0 training forms in 33%; its data posterior mass is 0.32 (median).

| prior | log P(K*) | rank of K* | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|---|
| flat | -5.46 ± 0.02 | 128.6 ± 5.5 | -5.46 ± 0.02 | 0.00 ± 0.00 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| pub | -6.45 ± 0.10 | 114.2 ± 5.8 | -6.48 ± 0.10 | -0.62 ± 0.11 | 13.37 ± 1.78 | 0.40 ± 0.50 | 1.40 ± 0.40 |
| sym0 | -19.13 ± 0.71 | 109.3 ± 5.3 | -18.89 ± 0.46 | -4.17 ± 0.39 | 8.73 ± 1.80 | -2.21 ± 0.60 | -0.00 ± 0.44 |
| hpy2 | -16.12 ± 0.74 | 120.3 ± 5.4 | -15.44 ± 0.51 | -2.28 ± 0.30 | 9.85 ± 1.87 | -1.28 ± 0.57 | 0.57 ± 0.43 |
| hpy3_depth | -18.15 ± 0.93 | 116.9 ± 5.3 | -17.21 ± 0.61 | -1.94 ± 0.28 | 10.02 ± 1.86 | -0.89 ± 0.56 | 0.56 ± 0.41 |
| tree_ad3 | -18.42 ± 0.82 | 115.1 ± 5.3 | -17.73 ± 0.56 | -1.86 ± 0.31 | 9.36 ± 1.93 | -1.01 ± 0.57 | 0.60 ± 0.41 |
| form_ad3_depth | -18.23 ± 0.83 | 113.6 ± 5.3 | -17.53 ± 0.56 | -1.81 ± 0.30 | 9.51 ± 1.91 | -0.96 ± 0.57 | 0.62 ± 0.41 |
| fnprior_kn | -15.97 ± 0.73 | 119.8 ± 5.3 | -15.31 ± 0.49 | -2.26 ± 0.30 | 9.87 ± 1.87 | -1.26 ± 0.57 | 0.57 ± 0.43 |

Paired differences against sym0 (mean ± SE over datasets):

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 13.67 ± 0.72 | 4.17 ± 0.39 | 5.20 ± 0.40 | 2.75 ± 0.23 | 1.90 ± 0.21 | 0.75 |
| pub | 12.68 ± 0.67 | 3.55 ± 0.32 | 4.65 ± 0.37 | 2.60 ± 0.22 | 1.41 ± 0.19 | 0.76 |
| hpy2 | 3.01 ± 0.42 | 1.89 ± 0.19 | 1.12 ± 0.40 | 0.92 ± 0.16 | 0.57 ± 0.11 | 0.67 |
| hpy3_depth | 0.98 ± 0.51 | 2.23 ± 0.20 | 1.30 ± 0.43 | 1.32 ± 0.17 | 0.56 ± 0.13 | 0.69 |
| tree_ad3 | 0.71 ± 0.42 | 2.30 ± 0.23 | 0.63 ± 0.67 | 1.20 ± 0.20 | 0.61 ± 0.16 | 0.70 |
| form_ad3_depth | 0.90 ± 0.42 | 2.36 ± 0.22 | 0.79 ± 0.61 | 1.25 ± 0.19 | 0.62 ± 0.15 | 0.70 |
| fnprior_kn | 3.16 ± 0.41 | 1.90 ± 0.18 | 1.15 ± 0.39 | 0.94 ± 0.15 | 0.57 ± 0.11 | 0.67 |

Paired differences against pub (mean ± SE over datasets):

| prior | logp_kstar − pub | log_bf_flat − pub | heldout_cv − pub | heldout_hi − pub | heldout_lo − pub | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 0.99 ± 0.12 | 0.62 ± 0.11 | 0.56 ± 0.13 | 0.15 ± 0.06 | 0.49 ± 0.09 | 0.62 |
| sym0 | -12.68 ± 0.67 | -3.55 ± 0.32 | -4.65 ± 0.37 | -2.60 ± 0.22 | -1.41 ± 0.19 | 0.24 |
| hpy2 | -9.67 ± 0.71 | -1.66 ± 0.25 | -3.53 ± 0.53 | -1.68 ± 0.20 | -0.84 ± 0.16 | 0.37 |
| hpy3_depth | -11.71 ± 0.89 | -1.32 ± 0.23 | -3.35 ± 0.57 | -1.28 ± 0.19 | -0.84 ± 0.16 | 0.42 |
| tree_ad3 | -11.97 ± 0.77 | -1.25 ± 0.27 | -4.02 ± 0.79 | -1.41 ± 0.21 | -0.80 ± 0.17 | 0.47 |
| form_ad3_depth | -11.78 ± 0.78 | -1.19 ± 0.25 | -3.86 ± 0.75 | -1.35 ± 0.21 | -0.79 ± 0.17 | 0.47 |
| fnprior_kn | -9.52 ± 0.69 | -1.65 ± 0.25 | -3.50 ± 0.52 | -1.66 ± 0.19 | -0.84 ± 0.16 | 0.37 |

log Bayes factor against the flat prior, by family:

| family | n | flat | pub | sym0 | hpy2 | hpy3_depth | tree_ad3 | form_ad3_depth | fnprior_kn |
|---|---|---|---|---|---|---|---|---|---|
| agro | 7 | 0.00 | -0.35 | -6.99 | -2.07 | -3.39 | -3.00 | -3.00 | -2.07 |
| agro_thermal | 1 | 0.00 | -0.15 | -0.63 | -1.38 | -1.82 | -1.79 | -1.79 | -1.38 |
| bactgrowth | 30 | 0.00 | -4.18 | -13.25 | -7.73 | -7.42 | -7.09 | -7.09 | -7.73 |
| drc | 48 | 0.00 | -0.63 | -6.94 | -5.44 | -4.77 | -5.19 | -4.92 | -5.36 |
| forage | 40 | 0.00 | 0.75 | -0.41 | 0.41 | 0.75 | 0.95 | 0.95 | 0.41 |
| microbio | 11 | 0.00 | -3.11 | -5.84 | -1.22 | -0.83 | -0.37 | -0.37 | -1.22 |
| r_assay | 11 | 0.00 | 1.09 | -2.94 | 0.81 | 1.90 | 2.04 | 2.04 | 0.81 |
| r_co2 | 12 | 0.00 | 0.49 | -2.19 | -1.11 | 0.07 | 0.02 | 0.02 | -1.11 |
| r_enzyme | 2 | 0.00 | 0.84 | -4.84 | -1.40 | -0.46 | -0.40 | -0.40 | -1.40 |
| r_growth | 19 | 0.00 | 0.51 | 3.32 | 2.32 | 1.59 | 1.67 | 1.67 | 2.32 |
| r_pk | 18 | 0.00 | -0.49 | -5.09 | -2.37 | -1.17 | -0.97 | -0.97 | -2.37 |
| sar | 4 | 0.00 | 0.50 | -5.41 | -1.43 | -0.70 | -0.39 | -0.39 | -1.43 |
| tpc | 30 | 0.00 | -0.13 | 0.29 | -0.47 | -0.76 | -0.62 | -0.62 | -0.47 |
| family-balanced mean | | 0.00 | -0.37 | -3.92 | -1.62 | -1.31 | -1.16 | -1.14 | -1.62 |

log P(K*) when K* is / is not among the training forms of the set:

| prior | K* seen | K* novel |
|---|---|---|
| flat | -5.50 ± 0.03 (n=76) | -5.44 ± 0.02 (n=157) |
| pub | -5.45 ± 0.17 (n=76) | -6.93 ± 0.11 (n=157) |
| sym0 | -9.74 ± 0.66 (n=76) | -23.68 ± 0.78 (n=157) |
| hpy2 | -6.20 ± 0.39 (n=76) | -20.92 ± 0.85 (n=157) |
| hpy3_depth | -5.43 ± 0.34 (n=76) | -24.31 ± 1.07 (n=157) |
| tree_ad3 | -4.99 ± 0.32 (n=76) | -24.92 ± 0.79 (n=157) |
| form_ad3_depth | -4.99 ± 0.32 (n=76) | -24.64 ± 0.82 (n=157) |
| fnprior_kn | -6.20 ± 0.39 (n=76) | -20.69 ± 0.83 (n=157) |

### (d) circularity at L0: candidate set restricted

published forms only: 233 datasets.

| prior | log P(K*) | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|
| flat | -2.25 ± 0.04 | -2.25 ± 0.04 | 0.00 ± 0.00 | 3.67 ± 2.55 | -4.11 ± 0.77 | -3.61 ± 1.15 |
| pub | -2.39 ± 0.07 | -2.43 ± 0.06 | -0.05 ± 0.03 | 3.69 ± 2.54 | -4.13 ± 0.77 | -3.74 ± 1.15 |
| sym0 | -7.79 ± 0.38 | -8.11 ± 0.33 | -2.55 ± 0.25 | 2.75 ± 2.40 | -6.12 ± 0.83 | -4.73 ± 1.15 |
| hpy2 | -4.09 ± 0.20 | -4.37 ± 0.15 | -0.87 ± 0.12 | 3.43 ± 2.49 | -5.05 ± 0.81 | -4.45 ± 1.15 |
| hpy3_depth | -3.35 ± 0.16 | -3.49 ± 0.13 | -0.61 ± 0.12 | 3.94 ± 2.46 | -4.66 ± 0.79 | -4.06 ± 1.15 |
| tree_ad3 | -2.59 ± 0.08 | -2.70 ± 0.06 | -0.18 ± 0.05 | 3.75 ± 2.53 | -4.44 ± 0.78 | -3.83 ± 1.15 |
| form_ad3_depth | -2.59 ± 0.08 | -2.70 ± 0.06 | -0.18 ± 0.05 | 3.75 ± 2.53 | -4.44 ± 0.78 | -3.83 ± 1.15 |
| fnprior_kn | -4.08 ± 0.20 | -4.37 ± 0.15 | -0.87 ± 0.12 | 3.43 ± 2.49 | -5.05 ± 0.81 | -4.45 ± 1.15 |

Against sym0:

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 5.54 ± 0.37 | 2.55 ± 0.25 | 0.92 ± 0.50 | 2.01 ± 0.23 | 1.12 ± 0.21 | 0.64 |
| pub | 5.40 ± 0.36 | 2.51 ± 0.24 | 0.94 ± 0.48 | 1.99 ± 0.23 | 0.99 ± 0.20 | 0.64 |
| hpy2 | 3.71 ± 0.23 | 1.68 ± 0.15 | 0.68 ± 0.32 | 1.07 ± 0.15 | 0.28 ± 0.11 | 0.75 |
| hpy3_depth | 4.44 ± 0.27 | 1.94 ± 0.16 | 1.19 ± 0.32 | 1.46 ± 0.17 | 0.67 ± 0.13 | 0.73 |
| tree_ad3 | 5.21 ± 0.33 | 2.37 ± 0.22 | 1.00 ± 0.44 | 1.69 ± 0.20 | 0.90 ± 0.18 | 0.70 |
| form_ad3_depth | 5.21 ± 0.33 | 2.37 ± 0.22 | 1.00 ± 0.44 | 1.69 ± 0.20 | 0.90 ± 0.18 | 0.70 |
| fnprior_kn | 3.71 ± 0.23 | 1.68 ± 0.15 | 0.68 ± 0.32 | 1.07 ± 0.15 | 0.28 ± 0.11 | 0.75 |

published forms removed (PySR and sym0 forms): 233 datasets.

| prior | log P(K*) | E_pD log P | log BF vs flat | held-out, folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|
| flat | -5.41 ± 0.02 | -5.41 ± 0.02 | 0.00 ± 0.00 | 13.85 ± 1.81 | 0.46 ± 0.49 | 1.89 ± 0.40 |
| pub | -6.57 ± 0.09 | -6.53 ± 0.09 | -0.79 ± 0.11 | 13.28 ± 1.78 | 0.27 ± 0.49 | 1.40 ± 0.40 |
| sym0 | -19.46 ± 0.70 | -19.25 ± 0.45 | -4.51 ± 0.39 | 9.14 ± 1.78 | -2.02 ± 0.57 | -0.10 ± 0.44 |
| hpy2 | -16.86 ± 0.72 | -16.06 ± 0.50 | -2.62 ± 0.30 | 9.88 ± 1.87 | -1.41 ± 0.55 | 0.54 ± 0.43 |
| hpy3_depth | -19.32 ± 0.91 | -18.16 ± 0.59 | -2.40 ± 0.28 | 9.76 ± 1.86 | -1.16 ± 0.55 | 0.42 ± 0.42 |
| tree_ad3 | -19.56 ± 0.78 | -18.75 ± 0.53 | -2.54 ± 0.32 | 8.80 ± 1.91 | -1.39 ± 0.56 | 0.26 ± 0.43 |
| form_ad3_depth | -19.36 ± 0.79 | -18.55 ± 0.53 | -2.48 ± 0.31 | 8.98 ± 1.90 | -1.33 ± 0.56 | 0.30 ± 0.43 |
| fnprior_kn | -16.70 ± 0.71 | -15.93 ± 0.48 | -2.60 ± 0.30 | 9.91 ± 1.87 | -1.39 ± 0.55 | 0.54 ± 0.43 |

Against sym0:

| prior | logp_kstar − sym0 | log_bf_flat − sym0 | heldout_cv − sym0 | heldout_hi − sym0 | heldout_lo − sym0 | win rate (log BF) |
|---|---|---|---|---|---|---|
| flat | 14.05 ± 0.70 | 4.51 ± 0.39 | 4.70 ± 0.41 | 2.48 ± 0.23 | 1.99 ± 0.21 | 0.77 |
| pub | 12.90 ± 0.66 | 3.71 ± 0.32 | 4.13 ± 0.37 | 2.29 ± 0.21 | 1.49 ± 0.19 | 0.82 |
| hpy2 | 2.61 ± 0.44 | 1.89 ± 0.19 | 0.74 ± 0.39 | 0.61 ± 0.16 | 0.64 ± 0.12 | 0.70 |
| hpy3_depth | 0.14 ± 0.54 | 2.10 ± 0.20 | 0.62 ± 0.41 | 0.86 ± 0.17 | 0.52 ± 0.14 | 0.73 |
| tree_ad3 | -0.09 ± 0.42 | 1.97 ± 0.22 | -0.35 ± 0.66 | 0.63 ± 0.21 | 0.36 ± 0.16 | 0.71 |
| form_ad3_depth | 0.10 ± 0.42 | 2.03 ± 0.21 | -0.17 ± 0.60 | 0.68 ± 0.20 | 0.40 ± 0.16 | 0.72 |
| fnprior_kn | 2.77 ± 0.43 | 1.90 ± 0.19 | 0.76 ± 0.39 | 0.63 ± 0.15 | 0.64 ± 0.12 | 0.70 |

Gain over sym0 in log BF against flat, by candidate set (mean over datasets in both):

| prior | all | published only | published removed |
|---|---|---|---|
| flat | 4.17 ± 0.39 | 2.55 ± 0.25 | 4.51 ± 0.39 |
| pub | 3.55 ± 0.32 | 2.51 ± 0.24 | 3.71 ± 0.32 |
| sym0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| hpy2 | 1.89 ± 0.19 | 1.68 ± 0.15 | 1.89 ± 0.19 |
| hpy3_depth | 2.23 ± 0.20 | 1.94 ± 0.16 | 2.10 ± 0.20 |
| tree_ad3 | 2.30 ± 0.23 | 2.37 ± 0.22 | 1.97 ± 0.22 |
| form_ad3_depth | 2.36 ± 0.22 | 2.37 ± 0.22 | 2.03 ± 0.21 |
| fnprior_kn | 1.90 ± 0.18 | 1.68 ± 0.15 | 1.90 ± 0.19 |

## (c) SR benchmark (L1 priors)

Each split's proposal pool: PySR on the training points of the split, plus forward samples of sym0, tree_ad3 and hpy3_depth (L1 sets). Each prior selects the MAP form (log prior + Laplace evidence of the training points) and averages (BMA) over the pool; held-out log predictive density per held-out point (scaled data) and RMSE. pysr_best: PySR's own choice (model_selection = best), refitted.

Split cv0:

| arm | n | MAP elpd/point | MAP − sym0 | MAP win/loss vs sym0 | BMA elpd/point | BMA − sym0 | RMSE ratio to sym0 (geo. mean) |
|---|---|---|---|---|---|---|---|
| flat | 233 | -2.33 ± 0.57 | -0.08 ± 0.56 | 112/74 | 0.55 ± 0.08 | 0.40 ± 0.04 | 0.648 |
| pub | 233 | -2.15 ± 0.51 | 0.10 ± 0.50 | 108/70 | 0.52 ± 0.08 | 0.37 ± 0.04 | 0.716 |
| sym0 | 233 | -2.26 ± 0.53 | 0.00 ± 0.00 | 0/0 | 0.15 ± 0.09 | 0.00 ± 0.00 | 1.000 |
| hpy2 | 233 | -1.95 ± 0.46 | 0.30 ± 0.40 | 58/36 | 0.35 ± 0.08 | 0.20 ± 0.03 | 0.816 |
| hpy3_depth | 233 | -1.70 ± 0.41 | 0.56 ± 0.46 | 68/38 | 0.40 ± 0.08 | 0.25 ± 0.03 | 0.809 |
| tree_ad3 | 233 | -1.66 ± 0.41 | 0.59 ± 0.45 | 71/45 | 0.38 ± 0.08 | 0.23 ± 0.03 | 0.971 |
| form_ad3_depth | 233 | -1.66 ± 0.41 | 0.59 ± 0.45 | 71/45 | 0.38 ± 0.08 | 0.23 ± 0.03 | 0.971 |
| fnprior_kn | 233 | -1.95 ± 0.46 | 0.30 ± 0.40 | 58/36 | 0.35 ± 0.08 | 0.20 ± 0.03 | 0.816 |
| pysr_best | 56 | -8.72 ± 1.99 | -5.57 ± 1.95 | 15/36 | n/a | n/a | 0.941 |

Split hi:

| arm | n | MAP elpd/point | MAP − sym0 | MAP win/loss vs sym0 | BMA elpd/point | BMA − sym0 | RMSE ratio to sym0 (geo. mean) |
|---|---|---|---|---|---|---|---|
| flat | 233 | -12.81 ± 1.18 | -3.53 ± 1.16 | 97/86 | -0.02 ± 0.08 | 0.75 ± 0.08 | 0.849 |
| pub | 233 | -11.55 ± 1.11 | -2.27 ± 0.89 | 97/71 | -0.03 ± 0.08 | 0.73 ± 0.07 | 0.799 |
| sym0 | 233 | -9.28 ± 0.95 | 0.00 ± 0.00 | 0/0 | -0.77 ± 0.13 | 0.00 ± 0.00 | 1.000 |
| hpy2 | 233 | -9.42 ± 0.97 | -0.14 ± 0.69 | 42/41 | -0.36 ± 0.12 | 0.40 ± 0.05 | 0.860 |
| hpy3_depth | 233 | -9.21 ± 0.98 | 0.08 ± 0.72 | 61/47 | -0.23 ± 0.11 | 0.53 ± 0.06 | 0.711 |
| tree_ad3 | 233 | -9.33 ± 0.98 | -0.05 ± 0.79 | 69/53 | -0.31 ± 0.11 | 0.46 ± 0.06 | 0.864 |
| form_ad3_depth | 233 | -9.32 ± 0.98 | -0.04 ± 0.79 | 69/52 | -0.31 ± 0.11 | 0.46 ± 0.06 | 0.862 |
| fnprior_kn | 233 | -9.42 ± 0.97 | -0.14 ± 0.69 | 42/41 | -0.36 ± 0.12 | 0.40 ± 0.05 | 0.860 |
| pysr_best | 56 | -13.09 ± 2.37 | -4.25 ± 2.17 | 18/24 | n/a | n/a | 0.777 |

Split lo:

| arm | n | MAP elpd/point | MAP − sym0 | MAP win/loss vs sym0 | BMA elpd/point | BMA − sym0 | RMSE ratio to sym0 (geo. mean) |
|---|---|---|---|---|---|---|---|
| flat | 233 | -9.32 ± 1.00 | -0.73 ± 0.93 | 97/94 | 0.23 ± 0.08 | 0.40 ± 0.05 | 0.956 |
| pub | 233 | -8.47 ± 0.92 | 0.13 ± 0.75 | 91/91 | 0.15 ± 0.08 | 0.31 ± 0.05 | 1.033 |
| sym0 | 233 | -8.60 ± 0.96 | 0.00 ± 0.00 | 0/0 | -0.17 ± 0.11 | 0.00 ± 0.00 | 1.000 |
| hpy2 | 233 | -7.52 ± 0.88 | 1.08 ± 0.62 | 62/43 | 0.03 ± 0.09 | 0.19 ± 0.03 | 0.992 |
| hpy3_depth | 233 | -7.85 ± 0.91 | 0.75 ± 0.62 | 73/52 | 0.04 ± 0.09 | 0.21 ± 0.04 | 0.945 |
| tree_ad3 | 233 | -7.97 ± 0.91 | 0.63 ± 0.68 | 78/59 | 0.03 ± 0.09 | 0.20 ± 0.04 | 0.978 |
| form_ad3_depth | 233 | -7.97 ± 0.91 | 0.63 ± 0.68 | 78/59 | 0.03 ± 0.09 | 0.20 ± 0.04 | 0.978 |
| fnprior_kn | 233 | -7.52 ± 0.88 | 1.08 ± 0.62 | 62/43 | 0.03 ± 0.09 | 0.19 ± 0.03 | 0.992 |
| pysr_best | 58 | -14.83 ± 2.43 | -1.09 ± 1.90 | 23/21 | n/a | n/a | 0.832 |

## Robustness variants: tempered, subfield-conditioned and flat-mixture priors

No refitting of candidates: the saved evidence and held-out densities of the run above. Each variant is renormalised over the candidate set (adjudication) or the pool (SR benchmark). Pre-specified tau (results/grammar/lookalike_tempering.md, design A, equal weighting, leave-one-truth-form-out median): sym0 0.1, hpy2 0.2, hpy3_depth 0.2, tree_ad3 0.15, form_ad3_depth 0.15, fnprior_kn 0.2. LOFO: the parameter maximising the family-balanced mean log BF against flat on the other 12 families, applied to the held-out family (tau grid [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1]; mixture weight grid [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1]). Subfield prior: w P_f + (1 - w) P_pooled as hsr.subfield.mix, P_f trained on the L1 set's models of the data's subfield (seed 0, equal weighting, as the subfield experiment's r0), shared w from results/grammar/subfield.json: hpy3_depth 0.45, fnprior_kn 0.4, tree_ad3 0.47, hpy2 0.401312339887588. Subfield of each family: config datatest.families.*.subfield; ambiguous families (left out in the sensitivity rows): bactgrowth (bacterial growth curves; biocat labels microbial growth biochemistry, but the ecocurves growth models (growthrates) are labelled ecology), drc (ecotoxicology dose-response (herbicides, metals on plants, algae, fish); labelled pharmacology as drc:: in the subfield labels, but bayesnec's ecotoxicology models are labelled ecology), microbio (predictive microbiology growth and survival curves; labelled biochemistry as biocat's microbial growth, ecocurves (nlsMicrobio) is labelled ecology), r_assay (DNase ELISA calibration: a biochemical assay fitted with a dose-response (four-parameter logistic) curve; labelled pharmacology, could be biochemistry).

### L1: adjudication

| prior | log BF vs flat | − sym0 | − pub | family-balanced | log P(K*) seen | log P(K*) novel | held-out folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|---|---|---|
| flat | 0.00 ± 0.00 | 4.20 ± 0.39 | 0.59 ± 0.11 | 0.00 | -5.50 ± 0.03 | -5.44 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| pub | -0.59 ± 0.11 | 3.61 ± 0.32 | 0.00 ± 0.00 | -0.35 | -5.47 ± 0.17 | -6.81 ± 0.12 | 13.44 ± 1.78 | 0.41 ± 0.50 | 1.45 ± 0.40 |
| sym0 | -4.20 ± 0.39 | 0.00 ± 0.00 | -3.61 ± 0.32 | -3.94 | -9.59 ± 0.65 | -23.79 ± 0.78 | 8.70 ± 1.80 | -2.22 ± 0.60 | -0.02 ± 0.44 |
| sym0^0.1 | -0.05 ± 0.05 | 4.15 ± 0.35 | 0.54 ± 0.09 | -0.07 | -4.81 ± 0.06 | -6.19 ± 0.08 | 13.68 ± 1.82 | 0.49 ± 0.50 | 1.69 ± 0.40 |
| sym0^LOFO | -0.07 ± 0.02 | 4.13 ± 0.38 | 0.52 ± 0.10 | -0.07 | -5.48 ± 0.03 | -5.57 ± 0.02 | 13.93 ± 1.81 | 0.53 ± 0.49 | 1.86 ± 0.39 |
| mix(sym0,LOFO) | 0.00 ± 0.02 | 4.20 ± 0.38 | 0.59 ± 0.11 | -0.04 | -5.43 ± 0.08 | -5.54 ± 0.02 | 13.73 ± 1.82 | 0.42 ± 0.50 | 1.89 ± 0.39 |
| hpy2 | -2.34 ± 0.30 | 1.86 ± 0.19 | -1.75 ± 0.26 | -1.67 | -6.17 ± 0.39 | -21.30 ± 0.85 | 9.82 ± 1.87 | -1.31 ± 0.57 | 0.54 ± 0.43 |
| hpy2^0.2 | -0.32 ± 0.09 | 3.88 ± 0.33 | 0.27 ± 0.10 | -0.24 | -4.64 ± 0.08 | -7.63 ± 0.17 | 13.37 ± 1.82 | 0.23 ± 0.50 | 1.58 ± 0.40 |
| hpy2^LOFO | 0.00 ± 0.00 | 4.20 ± 0.39 | 0.59 ± 0.11 | 0.00 | -5.50 ± 0.03 | -5.44 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| mix(hpy2,LOFO) | -0.02 ± 0.01 | 4.18 ± 0.38 | 0.57 ± 0.11 | -0.03 | -5.36 ± 0.06 | -5.56 ± 0.02 | 13.84 ± 1.81 | 0.47 ± 0.50 | 1.86 ± 0.39 |
| sub(hpy2) | -2.37 ± 0.31 | 1.83 ± 0.19 | -1.78 ± 0.25 | -1.62 | -6.33 ± 0.38 | -20.71 ± 0.78 | 9.56 ± 1.84 | -1.33 ± 0.57 | 0.52 ± 0.42 |
| sub(hpy2)^LOFO | 0.00 ± 0.00 | 4.20 ± 0.39 | 0.59 ± 0.11 | 0.00 | -5.50 ± 0.03 | -5.44 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| hpy3_depth | -2.07 ± 0.29 | 2.13 ± 0.20 | -1.48 ± 0.24 | -1.42 | -5.44 ± 0.34 | -24.80 ± 1.07 | 9.86 ± 1.84 | -0.93 ± 0.57 | 0.47 ± 0.41 |
| hpy3_depth^0.2 | -0.41 ± 0.10 | 3.79 ± 0.31 | 0.18 ± 0.09 | -0.31 | -4.52 ± 0.07 | -8.35 ± 0.21 | 13.27 ± 1.81 | 0.18 ± 0.51 | 1.53 ± 0.40 |
| hpy3_depth^LOFO | 0.00 ± 0.00 | 4.20 ± 0.39 | 0.59 ± 0.11 | 0.00 | -5.50 ± 0.03 | -5.44 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| mix(hpy3_depth,LOFO) | 0.01 ± 0.02 | 4.21 ± 0.38 | 0.60 ± 0.11 | -0.01 | -5.08 ± 0.07 | -5.64 ± 0.02 | 13.76 ± 1.81 | 0.48 ± 0.50 | 1.82 ± 0.40 |
| sub(hpy3_depth) | -2.18 ± 0.29 | 2.02 ± 0.20 | -1.59 ± 0.24 | -1.45 | -5.79 ± 0.33 | -22.65 ± 0.89 | 9.73 ± 1.83 | -0.98 ± 0.56 | 0.41 ± 0.41 |
| sub(hpy3_depth)^LOFO | -0.09 ± 0.02 | 4.11 ± 0.38 | 0.50 ± 0.10 | -0.05 | -5.48 ± 0.03 | -5.61 ± 0.03 | 13.95 ± 1.81 | 0.53 ± 0.49 | 1.86 ± 0.39 |
| tree_ad3 | -2.04 ± 0.32 | 2.16 ± 0.23 | -1.45 ± 0.28 | -1.31 | -5.03 ± 0.32 | -25.36 ± 0.80 | 9.21 ± 1.93 | -1.06 ± 0.57 | 0.51 ± 0.41 |
| tree_ad3^0.15 | -0.25 ± 0.08 | 3.95 ± 0.33 | 0.34 ± 0.08 | -0.18 | -4.41 ± 0.05 | -7.42 ± 0.12 | 13.51 ± 1.81 | 0.30 ± 0.51 | 1.61 ± 0.40 |
| tree_ad3^LOFO | -0.14 ± 0.02 | 4.06 ± 0.37 | 0.45 ± 0.10 | -0.14 | -5.44 ± 0.04 | -5.76 ± 0.03 | 13.90 ± 1.81 | 0.50 ± 0.50 | 1.84 ± 0.39 |
| mix(tree_ad3,LOFO) | 0.01 ± 0.02 | 4.20 ± 0.38 | 0.60 ± 0.10 | -0.01 | -4.97 ± 0.08 | -5.72 ± 0.02 | 13.77 ± 1.81 | 0.48 ± 0.50 | 1.80 ± 0.40 |
| sub(tree_ad3) | -2.14 ± 0.31 | 2.06 ± 0.22 | -1.55 ± 0.26 | -1.35 | -5.39 ± 0.32 | -23.58 ± 0.75 | 9.31 ± 1.88 | -1.01 ± 0.57 | 0.44 ± 0.42 |
| sub(tree_ad3)^LOFO | -0.13 ± 0.02 | 4.07 ± 0.37 | 0.46 ± 0.10 | -0.13 | -5.45 ± 0.04 | -5.73 ± 0.03 | 13.90 ± 1.81 | 0.51 ± 0.50 | 1.85 ± 0.39 |
| form_ad3_depth | -2.00 ± 0.31 | 2.20 ± 0.22 | -1.41 ± 0.26 | -1.29 | -5.03 ± 0.32 | -25.05 ± 0.83 | 9.31 ± 1.91 | -1.02 ± 0.57 | 0.52 ± 0.41 |
| form_ad3_depth^0.15 | -0.23 ± 0.08 | 3.97 ± 0.33 | 0.36 ± 0.08 | -0.17 | -4.42 ± 0.05 | -7.38 ± 0.12 | 13.52 ± 1.81 | 0.30 ± 0.51 | 1.60 ± 0.40 |
| form_ad3_depth^LOFO | -0.14 ± 0.02 | 4.06 ± 0.37 | 0.46 ± 0.10 | -0.13 | -5.44 ± 0.04 | -5.74 ± 0.03 | 13.89 ± 1.81 | 0.50 ± 0.50 | 1.85 ± 0.39 |
| mix(form_ad3_depth,LOFO) | 0.01 ± 0.02 | 4.20 ± 0.38 | 0.60 ± 0.10 | -0.01 | -4.97 ± 0.08 | -5.72 ± 0.02 | 13.77 ± 1.81 | 0.48 ± 0.50 | 1.80 ± 0.40 |
| fnprior_kn | -2.32 ± 0.30 | 1.88 ± 0.18 | -1.73 ± 0.25 | -1.67 | -6.17 ± 0.39 | -21.03 ± 0.83 | 9.84 ± 1.86 | -1.30 ± 0.57 | 0.54 ± 0.43 |
| fnprior_kn^0.2 | -0.31 ± 0.08 | 3.89 ± 0.33 | 0.28 ± 0.10 | -0.24 | -4.64 ± 0.08 | -7.57 ± 0.16 | 13.37 ± 1.82 | 0.24 ± 0.50 | 1.58 ± 0.40 |
| fnprior_kn^LOFO | 0.00 ± 0.00 | 4.20 ± 0.39 | 0.59 ± 0.11 | 0.00 | -5.50 ± 0.03 | -5.44 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| mix(fnprior_kn,LOFO) | -0.02 ± 0.01 | 4.18 ± 0.38 | 0.57 ± 0.11 | -0.03 | -5.36 ± 0.06 | -5.56 ± 0.02 | 13.84 ± 1.81 | 0.47 ± 0.50 | 1.86 ± 0.39 |
| sub(fnprior_kn) | -2.36 ± 0.30 | 1.84 ± 0.18 | -1.77 ± 0.25 | -1.62 | -6.35 ± 0.38 | -20.40 ± 0.75 | 9.59 ± 1.84 | -1.31 ± 0.57 | 0.52 ± 0.42 |
| sub(fnprior_kn)^LOFO | 0.00 ± 0.00 | 4.20 ± 0.39 | 0.59 ± 0.11 | 0.00 | -5.50 ± 0.03 | -5.44 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |

LOFO choices (held-out family: parameter): sym0^LOFO agro: 0, agro_thermal: 0.05, bactgrowth: 0.05, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(sym0,LOFO) agro: 0.1, agro_thermal: 0.1, bactgrowth: 0.1, drc: 0.1, forage: 0.1, microbio: 0.1, r_assay: 0.1, r_co2: 0.1, r_enzyme: 0.1, r_growth: 0, r_pk: 0.1, sar: 0.1, tpc: 0.1; hpy2^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(hpy2,LOFO) agro: 0.1, agro_thermal: 0.1, bactgrowth: 0.2, drc: 0.1, forage: 0.1, microbio: 0.1, r_assay: 0.1, r_co2: 0.1, r_enzyme: 0.1, r_growth: 0, r_pk: 0.1, sar: 0.1, tpc: 0.1; sub(hpy2)^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; hpy3_depth^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(hpy3_depth,LOFO) agro: 0.2, agro_thermal: 0.2, bactgrowth: 0.2, drc: 0.2, forage: 0.2, microbio: 0.2, r_assay: 0.05, r_co2: 0.2, r_enzyme: 0.2, r_growth: 0.1, r_pk: 0.2, sar: 0.2, tpc: 0.2; sub(hpy3_depth)^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0.05, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; tree_ad3^LOFO agro: 0.05, agro_thermal: 0.05, bactgrowth: 0.05, drc: 0.05, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0.05, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(tree_ad3,LOFO) agro: 0.3, agro_thermal: 0.3, bactgrowth: 0.3, drc: 0.3, forage: 0.2, microbio: 0.2, r_assay: 0.1, r_co2: 0.2, r_enzyme: 0.3, r_growth: 0.1, r_pk: 0.3, sar: 0.2, tpc: 0.2; sub(tree_ad3)^LOFO agro: 0.05, agro_thermal: 0.05, bactgrowth: 0.05, drc: 0.05, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0.05, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; form_ad3_depth^LOFO agro: 0.05, agro_thermal: 0.05, bactgrowth: 0.05, drc: 0.05, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0.05, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(form_ad3_depth,LOFO) agro: 0.3, agro_thermal: 0.3, bactgrowth: 0.3, drc: 0.3, forage: 0.2, microbio: 0.2, r_assay: 0.1, r_co2: 0.2, r_enzyme: 0.3, r_growth: 0.1, r_pk: 0.3, sar: 0.2, tpc: 0.2; fnprior_kn^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(fnprior_kn,LOFO) agro: 0.1, agro_thermal: 0.1, bactgrowth: 0.2, drc: 0.1, forage: 0.1, microbio: 0.1, r_assay: 0.1, r_co2: 0.1, r_enzyme: 0.1, r_growth: 0, r_pk: 0.1, sar: 0.1, tpc: 0.1; sub(fnprior_kn)^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0.

### L1: SR benchmark (held-out log density per point; pools as above)

| prior | interp.: BMA − sym0 | interp.: BMA − flat | interp.: MAP − sym0 | interp.: MAP win/loss | top: BMA − sym0 | top: BMA − flat | top: MAP − sym0 | top: MAP win/loss | bottom: BMA − sym0 | bottom: BMA − flat | bottom: MAP − sym0 | bottom: MAP win/loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.08 ± 0.56 | 112/74 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.53 ± 1.16 | 97/86 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.93 | 97/94 |
| pub | 0.37 ± 0.04 | -0.03 ± 0.02 | 0.10 ± 0.50 | 108/70 | 0.73 ± 0.07 | -0.01 ± 0.02 | -2.27 ± 0.89 | 97/71 | 0.31 ± 0.05 | -0.08 ± 0.02 | 0.13 ± 0.75 | 91/91 |
| sym0 | 0.00 ± 0.00 | -0.40 ± 0.04 | 0.00 ± 0.00 | 0/0 | 0.00 ± 0.00 | -0.75 ± 0.08 | 0.00 ± 0.00 | 0/0 | 0.00 ± 0.00 | -0.40 ± 0.05 | 0.00 ± 0.00 | 0/0 |
| sym0^0.1 | 0.38 ± 0.04 | -0.02 ± 0.01 | 0.38 ± 0.41 | 89/53 | 0.75 ± 0.07 | 0.01 ± 0.01 | -1.93 ± 0.97 | 82/67 | 0.38 ± 0.05 | -0.02 ± 0.01 | 0.08 ± 0.69 | 81/76 |
| sym0^LOFO | 0.40 ± 0.04 | -0.00 ± 0.00 | -0.05 ± 0.56 | 111/71 | 0.75 ± 0.07 | 0.00 ± 0.00 | -3.55 ± 1.16 | 95/86 | 0.39 ± 0.05 | -0.00 ± 0.00 | -0.70 ± 0.92 | 96/93 |
| mix(sym0,LOFO) | 0.37 ± 0.04 | -0.03 ± 0.01 | -0.09 ± 0.55 | 71/48 | 0.66 ± 0.06 | -0.09 ± 0.02 | -2.50 ± 1.05 | 62/53 | 0.40 ± 0.05 | 0.00 ± 0.01 | -0.82 ± 0.87 | 62/59 |
| hpy2 | 0.20 ± 0.03 | -0.19 ± 0.03 | 0.30 ± 0.40 | 58/36 | 0.40 ± 0.05 | -0.35 ± 0.05 | -0.14 ± 0.69 | 42/41 | 0.19 ± 0.03 | -0.20 ± 0.03 | 1.08 ± 0.62 | 62/43 |
| hpy2^0.2 | 0.38 ± 0.04 | -0.02 ± 0.01 | 0.74 ± 0.40 | 82/48 | 0.73 ± 0.07 | -0.02 ± 0.01 | -3.47 ± 1.04 | 68/76 | 0.37 ± 0.05 | -0.02 ± 0.01 | 0.46 ± 0.62 | 81/73 |
| hpy2^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.08 ± 0.56 | 112/74 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.53 ± 1.16 | 97/86 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.93 | 97/94 |
| mix(hpy2,LOFO) | 0.38 ± 0.04 | -0.02 ± 0.01 | -0.44 ± 0.53 | 73/49 | 0.69 ± 0.07 | -0.06 ± 0.01 | -3.71 ± 1.05 | 63/68 | 0.38 ± 0.05 | -0.02 ± 0.01 | -0.94 ± 0.89 | 72/59 |
| sub(hpy2) | 0.18 ± 0.03 | -0.22 ± 0.03 | 0.51 ± 0.36 | 62/35 | 0.39 ± 0.05 | -0.36 ± 0.05 | -1.24 ± 0.72 | 40/46 | 0.18 ± 0.03 | -0.22 ± 0.03 | 1.09 ± 0.63 | 70/38 |
| sub(hpy2)^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.08 ± 0.56 | 112/74 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.53 ± 1.16 | 97/86 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.93 | 97/94 |
| hpy3_depth | 0.25 ± 0.03 | -0.15 ± 0.03 | 0.56 ± 0.46 | 68/38 | 0.53 ± 0.06 | -0.21 ± 0.04 | 0.08 ± 0.72 | 61/47 | 0.21 ± 0.04 | -0.19 ± 0.03 | 0.75 ± 0.62 | 73/52 |
| hpy3_depth^0.2 | 0.38 ± 0.04 | -0.01 ± 0.01 | 0.78 ± 0.41 | 93/50 | 0.74 ± 0.07 | -0.01 ± 0.01 | -4.32 ± 1.10 | 69/86 | 0.38 ± 0.05 | -0.02 ± 0.01 | 0.65 ± 0.63 | 87/76 |
| hpy3_depth^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.08 ± 0.56 | 112/74 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.53 ± 1.16 | 97/86 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.93 | 97/94 |
| mix(hpy3_depth,LOFO) | 0.37 ± 0.04 | -0.03 ± 0.01 | -0.13 ± 0.48 | 81/47 | 0.71 ± 0.07 | -0.03 ± 0.02 | -1.78 ± 0.87 | 66/62 | 0.36 ± 0.05 | -0.03 ± 0.01 | 0.20 ± 0.72 | 74/56 |
| sub(hpy3_depth) | 0.24 ± 0.03 | -0.16 ± 0.03 | 0.65 ± 0.42 | 72/42 | 0.51 ± 0.06 | -0.23 ± 0.04 | 0.03 ± 0.77 | 71/46 | 0.18 ± 0.04 | -0.21 ± 0.03 | 0.44 ± 0.63 | 75/67 |
| sub(hpy3_depth)^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.05 ± 0.56 | 110/72 | 0.75 ± 0.07 | 0.00 ± 0.00 | -3.53 ± 1.16 | 95/87 | 0.40 ± 0.05 | -0.00 ± 0.00 | -0.77 ± 0.92 | 96/94 |
| tree_ad3 | 0.23 ± 0.03 | -0.17 ± 0.03 | 0.59 ± 0.45 | 71/45 | 0.46 ± 0.06 | -0.29 ± 0.05 | -0.05 ± 0.79 | 69/53 | 0.20 ± 0.04 | -0.20 ± 0.03 | 0.63 ± 0.68 | 78/59 |
| tree_ad3^0.15 | 0.38 ± 0.04 | -0.02 ± 0.01 | 0.91 ± 0.43 | 86/57 | 0.73 ± 0.07 | -0.02 ± 0.01 | -4.33 ± 1.14 | 75/80 | 0.38 ± 0.05 | -0.02 ± 0.01 | 1.02 ± 0.65 | 92/74 |
| tree_ad3^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | 0.09 ± 0.46 | 105/71 | 0.75 ± 0.07 | 0.00 ± 0.00 | -3.87 ± 1.14 | 89/87 | 0.39 ± 0.05 | -0.00 ± 0.00 | -0.91 ± 0.86 | 89/95 |
| mix(tree_ad3,LOFO) | 0.37 ± 0.04 | -0.03 ± 0.01 | -0.15 ± 0.47 | 75/50 | 0.71 ± 0.07 | -0.04 ± 0.02 | -2.36 ± 0.95 | 69/64 | 0.36 ± 0.05 | -0.03 ± 0.01 | 0.02 ± 0.72 | 76/59 |
| sub(tree_ad3) | 0.22 ± 0.03 | -0.18 ± 0.03 | 0.49 ± 0.38 | 74/47 | 0.43 ± 0.06 | -0.32 ± 0.05 | -1.31 ± 0.95 | 74/59 | 0.17 ± 0.04 | -0.22 ± 0.03 | 0.85 ± 0.67 | 81/72 |
| sub(tree_ad3)^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | 0.09 ± 0.46 | 105/69 | 0.75 ± 0.07 | 0.00 ± 0.00 | -3.88 ± 1.14 | 89/87 | 0.39 ± 0.05 | -0.00 ± 0.00 | -0.71 ± 0.83 | 90/93 |
| form_ad3_depth | 0.23 ± 0.03 | -0.17 ± 0.03 | 0.59 ± 0.45 | 71/45 | 0.46 ± 0.06 | -0.29 ± 0.05 | -0.04 ± 0.79 | 69/52 | 0.20 ± 0.04 | -0.20 ± 0.03 | 0.63 ± 0.68 | 78/59 |
| form_ad3_depth^0.15 | 0.38 ± 0.04 | -0.02 ± 0.01 | 0.91 ± 0.43 | 86/56 | 0.73 ± 0.07 | -0.02 ± 0.01 | -4.37 ± 1.14 | 74/80 | 0.38 ± 0.05 | -0.02 ± 0.01 | 0.91 ± 0.65 | 91/77 |
| form_ad3_depth^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | 0.09 ± 0.46 | 105/71 | 0.75 ± 0.07 | 0.00 ± 0.00 | -3.92 ± 1.13 | 89/88 | 0.39 ± 0.05 | -0.00 ± 0.00 | -0.91 ± 0.86 | 89/95 |
| mix(form_ad3_depth,LOFO) | 0.37 ± 0.04 | -0.03 ± 0.01 | -0.15 ± 0.47 | 75/50 | 0.71 ± 0.07 | -0.04 ± 0.02 | -2.36 ± 0.95 | 69/64 | 0.36 ± 0.05 | -0.03 ± 0.01 | 0.02 ± 0.72 | 76/59 |
| fnprior_kn | 0.20 ± 0.03 | -0.19 ± 0.03 | 0.30 ± 0.40 | 58/36 | 0.40 ± 0.05 | -0.35 ± 0.05 | -0.14 ± 0.69 | 42/41 | 0.19 ± 0.03 | -0.20 ± 0.03 | 1.08 ± 0.62 | 62/43 |
| fnprior_kn^0.2 | 0.38 ± 0.04 | -0.02 ± 0.01 | 0.74 ± 0.40 | 82/48 | 0.73 ± 0.07 | -0.02 ± 0.01 | -3.48 ± 1.03 | 67/76 | 0.37 ± 0.05 | -0.02 ± 0.01 | 0.46 ± 0.62 | 81/73 |
| fnprior_kn^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.08 ± 0.56 | 112/74 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.53 ± 1.16 | 97/86 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.93 | 97/94 |
| mix(fnprior_kn,LOFO) | 0.38 ± 0.04 | -0.02 ± 0.01 | -0.44 ± 0.53 | 73/49 | 0.69 ± 0.07 | -0.06 ± 0.01 | -3.71 ± 1.05 | 63/68 | 0.38 ± 0.05 | -0.02 ± 0.01 | -0.94 ± 0.89 | 72/59 |
| sub(fnprior_kn) | 0.18 ± 0.03 | -0.22 ± 0.03 | 0.51 ± 0.36 | 62/35 | 0.39 ± 0.05 | -0.36 ± 0.05 | -1.28 ± 0.72 | 41/47 | 0.18 ± 0.03 | -0.22 ± 0.03 | 1.09 ± 0.63 | 70/38 |
| sub(fnprior_kn)^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.08 ± 0.56 | 112/74 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.53 ± 1.16 | 97/86 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.93 | 97/94 |

### L1: tempering curve (sensitivity; mean log BF vs flat / family-balanced)

| prior | tau 0 | tau 0.1 | tau 0.2 | tau 0.3 | tau 0.5 | tau 0.75 | tau 1 |
|---|---|---|---|---|---|---|---|
| sym0 | 0.00 / 0.00 | -0.05 / -0.07 | -0.28 / -0.29 | -0.62 / -0.58 | -1.52 / -1.39 | -2.87 / -2.65 | -4.20 / -3.94 |
| hpy2 | 0.00 / 0.00 | -0.13 / -0.12 | -0.32 / -0.24 | -0.53 / -0.37 | -1.03 / -0.70 | -1.71 / -1.19 | -2.34 / -1.67 |
| hpy3_depth | 0.00 / 0.00 | -0.15 / -0.14 | -0.41 / -0.31 | -0.66 / -0.47 | -1.12 / -0.77 | -1.62 / -1.10 | -2.07 / -1.42 |
| tree_ad3 | 0.00 / 0.00 | -0.11 / -0.09 | -0.41 / -0.28 | -0.72 / -0.47 | -1.21 / -0.77 | -1.68 / -1.06 | -2.04 / -1.31 |
| form_ad3_depth | 0.00 / 0.00 | -0.10 / -0.08 | -0.38 / -0.26 | -0.69 / -0.45 | -1.17 / -0.75 | -1.63 / -1.04 | -2.00 / -1.29 |
| fnprior_kn | 0.00 / 0.00 | -0.12 / -0.11 | -0.31 / -0.24 | -0.52 / -0.36 | -1.01 / -0.70 | -1.69 / -1.18 | -2.32 / -1.67 |

### L1, unambiguous families only (agro, agro_thermal, forage, r_co2, r_enzyme, r_growth, r_pk, sar, tpc)

| prior | log BF vs flat | − sym0 | − pub | family-balanced | log P(K*) seen | log P(K*) novel | held-out folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|---|---|---|
| flat | 0.00 ± 0.00 | 1.08 ± 0.31 | -0.30 ± 0.04 | 0.00 | -5.58 ± 0.03 | -5.62 ± 0.02 | 0.51 ± 1.12 | -2.94 ± 0.48 | -0.27 ± 0.36 |
| pub | 0.30 ± 0.04 | 1.39 ± 0.30 | 0.00 ± 0.00 | 0.25 | -5.07 ± 0.12 | -6.03 ± 0.07 | 0.35 ± 1.09 | -2.92 ± 0.49 | -0.49 ± 0.36 |
| hpy2 | -0.30 ± 0.17 | 0.79 ± 0.18 | -0.60 ± 0.16 | -0.88 | -6.33 ± 0.51 | -20.79 ± 1.18 | -2.09 ± 1.09 | -4.66 ± 0.64 | -1.24 ± 0.43 |
| sub(hpy2) | -0.30 ± 0.16 | 0.79 ± 0.19 | -0.60 ± 0.15 | -0.75 | -6.38 ± 0.48 | -19.53 ± 0.97 | -2.05 ± 1.09 | -4.69 ± 0.64 | -1.10 ± 0.41 |
| sub(hpy2)^LOFO | 0.00 ± 0.00 | 1.08 ± 0.31 | -0.30 ± 0.04 | 0.00 | -5.58 ± 0.03 | -5.62 ± 0.02 | 0.51 ± 1.12 | -2.94 ± 0.48 | -0.27 ± 0.36 |
| hpy3_depth | -0.16 ± 0.14 | 0.93 ± 0.23 | -0.46 ± 0.12 | -0.73 | -5.51 ± 0.41 | -24.35 ± 1.46 | -1.44 ± 1.10 | -4.14 ± 0.64 | -1.23 ± 0.40 |
| sub(hpy3_depth) | -0.22 ± 0.12 | 0.86 ± 0.25 | -0.52 ± 0.10 | -0.65 | -5.78 ± 0.40 | -20.76 ± 1.07 | -1.29 ± 1.10 | -4.19 ± 0.64 | -1.16 ± 0.40 |
| sub(hpy3_depth)^LOFO | 0.00 ± 0.00 | 1.08 ± 0.31 | -0.30 ± 0.04 | 0.00 | -5.58 ± 0.03 | -5.62 ± 0.02 | 0.51 ± 1.12 | -2.94 ± 0.48 | -0.27 ± 0.36 |
| tree_ad3 | -0.01 ± 0.13 | 1.07 ± 0.23 | -0.31 ± 0.11 | -0.59 | -5.15 ± 0.39 | -23.52 ± 1.11 | -1.18 ± 1.09 | -4.21 ± 0.65 | -1.12 ± 0.40 |
| sub(tree_ad3) | -0.10 ± 0.12 | 0.99 ± 0.25 | -0.40 ± 0.10 | -0.55 | -5.43 ± 0.39 | -21.21 ± 0.97 | -1.06 ± 1.10 | -4.20 ± 0.63 | -1.11 ± 0.40 |
| sub(tree_ad3)^LOFO | -0.02 ± 0.01 | 1.07 ± 0.31 | -0.32 ± 0.04 | -0.09 | -5.57 ± 0.03 | -5.67 ± 0.02 | 0.51 ± 1.12 | -2.96 ± 0.49 | -0.29 ± 0.36 |
| fnprior_kn | -0.30 ± 0.17 | 0.79 ± 0.18 | -0.60 ± 0.16 | -0.88 | -6.33 ± 0.51 | -20.57 ± 1.15 | -2.09 ± 1.09 | -4.66 ± 0.64 | -1.24 ± 0.43 |
| sub(fnprior_kn) | -0.30 ± 0.16 | 0.78 ± 0.19 | -0.61 ± 0.15 | -0.76 | -6.41 ± 0.48 | -19.29 ± 0.93 | -2.06 ± 1.09 | -4.69 ± 0.64 | -1.10 ± 0.41 |
| sub(fnprior_kn)^LOFO | 0.00 ± 0.00 | 1.08 ± 0.31 | -0.30 ± 0.04 | 0.00 | -5.58 ± 0.03 | -5.62 ± 0.02 | 0.51 ± 1.12 | -2.94 ± 0.48 | -0.27 ± 0.36 |

### L2: adjudication

| prior | log BF vs flat | − sym0 | − pub | family-balanced | log P(K*) seen | log P(K*) novel | held-out folds | extrap. hi | extrap. lo |
|---|---|---|---|---|---|---|---|---|---|
| flat | 0.00 ± 0.00 | 4.21 ± 0.39 | 0.75 ± 0.18 | 0.00 | -5.49 ± 0.03 | -5.45 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| pub | -0.75 ± 0.18 | 3.47 ± 0.26 | 0.00 ± 0.00 | -0.69 | -4.64 ± 0.37 | -10.56 ± 0.01 | 12.12 ± 1.83 | -0.31 ± 0.55 | 1.04 ± 0.42 |
| sym0 | -4.21 ± 0.39 | 0.00 ± 0.00 | -3.47 ± 0.26 | -3.99 | -9.55 ± 0.68 | -23.53 ± 0.78 | 8.67 ± 1.81 | -2.22 ± 0.60 | -0.02 ± 0.44 |
| sym0^0.1 | -0.05 ± 0.05 | 4.16 ± 0.35 | 0.70 ± 0.14 | -0.08 | -4.79 ± 0.06 | -6.16 ± 0.08 | 13.68 ± 1.82 | 0.50 ± 0.50 | 1.69 ± 0.40 |
| sym0^LOFO | -0.07 ± 0.02 | 4.14 ± 0.38 | 0.68 ± 0.17 | -0.07 | -5.47 ± 0.04 | -5.57 ± 0.02 | 13.93 ± 1.81 | 0.53 ± 0.49 | 1.86 ± 0.39 |
| mix(sym0,LOFO) | 0.00 ± 0.02 | 4.22 ± 0.38 | 0.75 ± 0.17 | -0.04 | -5.41 ± 0.08 | -5.55 ± 0.02 | 13.73 ± 1.82 | 0.42 ± 0.50 | 1.89 ± 0.39 |
| hpy2 | -2.30 ± 0.31 | 1.92 ± 0.18 | -1.55 ± 0.18 | -1.68 | -6.09 ± 0.43 | -21.08 ± 0.87 | 9.85 ± 1.87 | -1.34 ± 0.57 | 0.56 ± 0.43 |
| hpy2^0.2 | -0.32 ± 0.09 | 3.90 ± 0.33 | 0.43 ± 0.12 | -0.25 | -4.61 ± 0.08 | -7.58 ± 0.17 | 13.37 ± 1.82 | 0.23 ± 0.51 | 1.58 ± 0.40 |
| hpy2^LOFO | 0.00 ± 0.00 | 4.21 ± 0.39 | 0.75 ± 0.18 | 0.00 | -5.49 ± 0.03 | -5.45 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| mix(hpy2,LOFO) | -0.04 ± 0.01 | 4.17 ± 0.38 | 0.71 ± 0.17 | -0.07 | -5.32 ± 0.07 | -5.62 ± 0.02 | 13.80 ± 1.81 | 0.45 ± 0.50 | 1.85 ± 0.40 |
| hpy3_depth | -2.14 ± 0.30 | 2.08 ± 0.19 | -1.39 ± 0.17 | -1.60 | -5.34 ± 0.37 | -24.65 ± 1.05 | 9.65 ± 1.84 | -1.07 ± 0.58 | 0.37 ± 0.41 |
| hpy3_depth^0.2 | -0.47 ± 0.10 | 3.75 ± 0.31 | 0.28 ± 0.11 | -0.39 | -4.46 ± 0.07 | -8.30 ± 0.21 | 13.24 ± 1.81 | 0.17 ± 0.51 | 1.51 ± 0.40 |
| hpy3_depth^LOFO | 0.00 ± 0.00 | 4.21 ± 0.39 | 0.75 ± 0.18 | 0.00 | -5.49 ± 0.03 | -5.45 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| mix(hpy3_depth,LOFO) | 0.04 ± 0.03 | 4.26 ± 0.37 | 0.79 ± 0.16 | 0.00 | -4.89 ± 0.10 | -5.68 ± 0.02 | 13.73 ± 1.82 | 0.48 ± 0.50 | 1.81 ± 0.39 |
| tree_ad3 | -2.15 ± 0.33 | 2.06 ± 0.22 | -1.41 ± 0.21 | -1.54 | -5.04 ± 0.36 | -25.18 ± 0.75 | 8.90 ± 1.94 | -1.23 ± 0.58 | 0.38 ± 0.42 |
| tree_ad3^0.15 | -0.31 ± 0.08 | 3.90 ± 0.33 | 0.44 ± 0.11 | -0.26 | -4.38 ± 0.05 | -7.38 ± 0.11 | 13.49 ± 1.82 | 0.30 ± 0.51 | 1.59 ± 0.40 |
| tree_ad3^LOFO | -0.08 ± 0.02 | 4.13 ± 0.38 | 0.66 ± 0.17 | -0.05 | -5.47 ± 0.04 | -5.60 ± 0.03 | 13.94 ± 1.81 | 0.54 ± 0.49 | 1.86 ± 0.39 |
| mix(tree_ad3,LOFO) | 0.03 ± 0.03 | 4.25 ± 0.37 | 0.78 ± 0.15 | -0.00 | -4.83 ± 0.10 | -5.74 ± 0.02 | 13.74 ± 1.81 | 0.48 ± 0.50 | 1.80 ± 0.40 |
| form_ad3_depth | -2.10 ± 0.32 | 2.11 ± 0.21 | -1.35 ± 0.19 | -1.52 | -5.04 ± 0.36 | -24.85 ± 0.79 | 9.05 ± 1.92 | -1.18 ± 0.58 | 0.39 ± 0.42 |
| form_ad3_depth^0.15 | -0.29 ± 0.08 | 3.93 ± 0.33 | 0.46 ± 0.12 | -0.25 | -4.39 ± 0.05 | -7.34 ± 0.12 | 13.50 ± 1.82 | 0.30 ± 0.51 | 1.58 ± 0.40 |
| form_ad3_depth^LOFO | -0.08 ± 0.02 | 4.13 ± 0.38 | 0.66 ± 0.17 | -0.05 | -5.47 ± 0.04 | -5.60 ± 0.03 | 13.94 ± 1.81 | 0.54 ± 0.49 | 1.86 ± 0.39 |
| mix(form_ad3_depth,LOFO) | 0.03 ± 0.03 | 4.25 ± 0.37 | 0.78 ± 0.15 | -0.00 | -4.83 ± 0.10 | -5.74 ± 0.02 | 13.74 ± 1.81 | 0.48 ± 0.50 | 1.80 ± 0.40 |
| fnprior_kn | -2.28 ± 0.30 | 1.93 ± 0.18 | -1.54 ± 0.18 | -1.68 | -6.09 ± 0.43 | -20.70 ± 0.83 | 9.87 ± 1.87 | -1.32 ± 0.57 | 0.56 ± 0.43 |
| fnprior_kn^0.2 | -0.30 ± 0.08 | 3.91 ± 0.33 | 0.44 ± 0.12 | -0.24 | -4.61 ± 0.08 | -7.50 ± 0.17 | 13.38 ± 1.82 | 0.24 ± 0.51 | 1.58 ± 0.40 |
| fnprior_kn^LOFO | 0.00 ± 0.00 | 4.21 ± 0.39 | 0.75 ± 0.18 | 0.00 | -5.49 ± 0.03 | -5.45 ± 0.02 | 13.93 ± 1.81 | 0.54 ± 0.49 | 1.89 ± 0.39 |
| mix(fnprior_kn,LOFO) | -0.04 ± 0.01 | 4.17 ± 0.38 | 0.71 ± 0.17 | -0.07 | -5.32 ± 0.07 | -5.62 ± 0.02 | 13.80 ± 1.81 | 0.45 ± 0.50 | 1.85 ± 0.40 |

LOFO choices (held-out family: parameter): sym0^LOFO agro: 0, agro_thermal: 0.05, bactgrowth: 0.05, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(sym0,LOFO) agro: 0.1, agro_thermal: 0.1, bactgrowth: 0.1, drc: 0.1, forage: 0.1, microbio: 0.1, r_assay: 0.1, r_co2: 0.1, r_enzyme: 0.1, r_growth: 0, r_pk: 0.1, sar: 0.1, tpc: 0.1; hpy2^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(hpy2,LOFO) agro: 0.2, agro_thermal: 0.2, bactgrowth: 0.2, drc: 0.2, forage: 0.1, microbio: 0.2, r_assay: 0.1, r_co2: 0.2, r_enzyme: 0.2, r_growth: 0, r_pk: 0.2, sar: 0.2, tpc: 0.1; hpy3_depth^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(hpy3_depth,LOFO) agro: 0.3, agro_thermal: 0.3, bactgrowth: 0.3, drc: 0.2, forage: 0.2, microbio: 0.2, r_assay: 0.1, r_co2: 0.2, r_enzyme: 0.2, r_growth: 0.1, r_pk: 0.2, sar: 0.2, tpc: 0.2; tree_ad3^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0.05, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(tree_ad3,LOFO) agro: 0.3, agro_thermal: 0.3, bactgrowth: 0.3, drc: 0.3, forage: 0.2, microbio: 0.3, r_assay: 0.1, r_co2: 0.2, r_enzyme: 0.3, r_growth: 0.1, r_pk: 0.3, sar: 0.2, tpc: 0.2; form_ad3_depth^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0.05, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(form_ad3_depth,LOFO) agro: 0.3, agro_thermal: 0.3, bactgrowth: 0.3, drc: 0.3, forage: 0.2, microbio: 0.3, r_assay: 0.1, r_co2: 0.2, r_enzyme: 0.3, r_growth: 0.1, r_pk: 0.3, sar: 0.2, tpc: 0.2; fnprior_kn^LOFO agro: 0, agro_thermal: 0, bactgrowth: 0, drc: 0, forage: 0, microbio: 0, r_assay: 0, r_co2: 0, r_enzyme: 0, r_growth: 0, r_pk: 0, sar: 0, tpc: 0; mix(fnprior_kn,LOFO) agro: 0.2, agro_thermal: 0.2, bactgrowth: 0.2, drc: 0.2, forage: 0.1, microbio: 0.2, r_assay: 0.1, r_co2: 0.2, r_enzyme: 0.2, r_growth: 0, r_pk: 0.2, sar: 0.2, tpc: 0.1.

### L2: SR benchmark (held-out log density per point; pools as above)

| prior | interp.: BMA − sym0 | interp.: BMA − flat | interp.: MAP − sym0 | interp.: MAP win/loss | top: BMA − sym0 | top: BMA − flat | top: MAP − sym0 | top: MAP win/loss | bottom: BMA − sym0 | bottom: BMA − flat | bottom: MAP − sym0 | bottom: MAP win/loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.07 ± 0.56 | 112/73 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.45 ± 1.16 | 99/84 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.92 | 95/94 |
| pub | 0.25 ± 0.03 | -0.16 ± 0.03 | 1.23 ± 0.42 | 85/28 | 0.54 ± 0.05 | -0.21 ± 0.05 | -0.38 ± 0.84 | 67/50 | 0.20 ± 0.04 | -0.19 ± 0.03 | 1.81 ± 0.72 | 88/44 |
| sym0 | 0.00 ± 0.00 | -0.40 ± 0.04 | 0.00 ± 0.00 | 0/0 | 0.00 ± 0.00 | -0.75 ± 0.08 | 0.00 ± 0.00 | 0/0 | 0.00 ± 0.00 | -0.40 ± 0.05 | 0.00 ± 0.00 | 0/0 |
| sym0^0.1 | 0.39 ± 0.04 | -0.02 ± 0.01 | 0.39 ± 0.41 | 89/53 | 0.76 ± 0.07 | 0.01 ± 0.01 | -1.88 ± 0.97 | 82/65 | 0.38 ± 0.05 | -0.02 ± 0.01 | 0.09 ± 0.68 | 81/74 |
| sym0^LOFO | 0.40 ± 0.04 | -0.00 ± 0.00 | -0.04 ± 0.56 | 111/70 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.48 ± 1.16 | 97/84 | 0.39 ± 0.05 | -0.00 ± 0.00 | -0.71 ± 0.91 | 94/92 |
| mix(sym0,LOFO) | 0.37 ± 0.04 | -0.03 ± 0.01 | -0.08 ± 0.55 | 71/47 | 0.66 ± 0.06 | -0.09 ± 0.02 | -2.43 ± 1.05 | 64/52 | 0.40 ± 0.05 | 0.00 ± 0.01 | -0.82 ± 0.86 | 60/58 |
| hpy2 | 0.21 ± 0.03 | -0.19 ± 0.03 | 0.55 ± 0.43 | 61/31 | 0.40 ± 0.05 | -0.35 ± 0.05 | 0.57 ± 0.70 | 47/36 | 0.20 ± 0.04 | -0.19 ± 0.03 | 1.20 ± 0.60 | 61/39 |
| hpy2^0.2 | 0.38 ± 0.04 | -0.02 ± 0.01 | 0.76 ± 0.40 | 82/47 | 0.74 ± 0.07 | -0.01 ± 0.01 | -2.87 ± 1.01 | 69/72 | 0.37 ± 0.05 | -0.02 ± 0.01 | 0.47 ± 0.61 | 80/71 |
| hpy2^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.07 ± 0.56 | 112/73 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.45 ± 1.16 | 99/84 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.92 | 95/94 |
| mix(hpy2,LOFO) | 0.38 ± 0.04 | -0.03 ± 0.01 | -0.22 ± 0.50 | 68/46 | 0.69 ± 0.07 | -0.06 ± 0.02 | -3.64 ± 1.05 | 62/64 | 0.37 ± 0.05 | -0.03 ± 0.01 | -0.88 ± 0.88 | 65/59 |
| hpy3_depth | 0.24 ± 0.03 | -0.17 ± 0.03 | 0.73 ± 0.44 | 68/36 | 0.52 ± 0.06 | -0.23 ± 0.05 | 0.26 ± 0.72 | 65/48 | 0.20 ± 0.04 | -0.20 ± 0.03 | 1.08 ± 0.61 | 74/47 |
| hpy3_depth^0.2 | 0.38 ± 0.04 | -0.02 ± 0.01 | 0.75 ± 0.41 | 93/47 | 0.74 ± 0.07 | -0.01 ± 0.01 | -3.97 ± 1.06 | 70/80 | 0.38 ± 0.05 | -0.02 ± 0.01 | 0.51 ± 0.61 | 81/79 |
| hpy3_depth^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.07 ± 0.56 | 112/73 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.45 ± 1.16 | 99/84 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.92 | 95/94 |
| mix(hpy3_depth,LOFO) | 0.37 ± 0.04 | -0.03 ± 0.01 | -0.01 ± 0.47 | 81/46 | 0.72 ± 0.07 | -0.03 ± 0.02 | -0.90 ± 0.82 | 64/55 | 0.36 ± 0.05 | -0.03 ± 0.01 | 0.35 ± 0.70 | 72/53 |
| tree_ad3 | 0.21 ± 0.03 | -0.19 ± 0.03 | 0.73 ± 0.44 | 72/43 | 0.44 ± 0.06 | -0.31 ± 0.05 | 0.03 ± 0.82 | 65/54 | 0.18 ± 0.04 | -0.21 ± 0.03 | 0.30 ± 0.63 | 77/54 |
| tree_ad3^0.15 | 0.39 ± 0.04 | -0.02 ± 0.01 | 0.93 ± 0.43 | 88/57 | 0.73 ± 0.07 | -0.02 ± 0.01 | -3.88 ± 1.10 | 76/78 | 0.37 ± 0.05 | -0.02 ± 0.01 | 1.27 ± 0.66 | 91/72 |
| tree_ad3^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.04 ± 0.56 | 110/71 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.48 ± 1.16 | 97/85 | 0.39 ± 0.05 | -0.00 ± 0.00 | -0.74 ± 0.91 | 95/92 |
| mix(tree_ad3,LOFO) | 0.37 ± 0.04 | -0.03 ± 0.01 | 0.02 ± 0.45 | 76/47 | 0.71 ± 0.06 | -0.04 ± 0.02 | -1.30 ± 0.84 | 67/57 | 0.36 ± 0.05 | -0.03 ± 0.01 | 0.09 ± 0.70 | 74/53 |
| form_ad3_depth | 0.21 ± 0.03 | -0.19 ± 0.03 | 0.73 ± 0.44 | 72/43 | 0.44 ± 0.06 | -0.31 ± 0.05 | 0.04 ± 0.82 | 65/53 | 0.18 ± 0.04 | -0.21 ± 0.03 | 0.30 ± 0.63 | 77/54 |
| form_ad3_depth^0.15 | 0.39 ± 0.04 | -0.02 ± 0.01 | 0.94 ± 0.43 | 89/54 | 0.74 ± 0.07 | -0.02 ± 0.01 | -3.89 ± 1.10 | 76/78 | 0.37 ± 0.05 | -0.02 ± 0.01 | 0.94 ± 0.61 | 89/74 |
| form_ad3_depth^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.04 ± 0.56 | 110/71 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.48 ± 1.16 | 97/85 | 0.39 ± 0.05 | -0.00 ± 0.00 | -0.74 ± 0.91 | 95/92 |
| mix(form_ad3_depth,LOFO) | 0.37 ± 0.04 | -0.03 ± 0.01 | 0.02 ± 0.45 | 76/47 | 0.71 ± 0.06 | -0.04 ± 0.02 | -1.30 ± 0.84 | 67/57 | 0.36 ± 0.05 | -0.03 ± 0.01 | 0.09 ± 0.70 | 74/53 |
| fnprior_kn | 0.21 ± 0.03 | -0.19 ± 0.03 | 0.55 ± 0.43 | 61/31 | 0.40 ± 0.05 | -0.35 ± 0.05 | 0.57 ± 0.70 | 47/36 | 0.20 ± 0.04 | -0.19 ± 0.03 | 1.20 ± 0.60 | 61/39 |
| fnprior_kn^0.2 | 0.38 ± 0.04 | -0.02 ± 0.01 | 0.76 ± 0.40 | 82/47 | 0.74 ± 0.07 | -0.01 ± 0.01 | -2.87 ± 1.01 | 69/72 | 0.37 ± 0.05 | -0.02 ± 0.01 | 0.47 ± 0.61 | 80/71 |
| fnprior_kn^LOFO | 0.40 ± 0.04 | 0.00 ± 0.00 | -0.07 ± 0.56 | 112/73 | 0.75 ± 0.08 | 0.00 ± 0.00 | -3.45 ± 1.16 | 99/84 | 0.40 ± 0.05 | 0.00 ± 0.00 | -0.73 ± 0.92 | 95/94 |
| mix(fnprior_kn,LOFO) | 0.38 ± 0.04 | -0.03 ± 0.01 | -0.22 ± 0.50 | 68/46 | 0.69 ± 0.07 | -0.06 ± 0.02 | -3.64 ± 1.05 | 62/64 | 0.37 ± 0.05 | -0.03 ± 0.01 | -0.88 ± 0.88 | 65/59 |

### L2: tempering curve (sensitivity; mean log BF vs flat / family-balanced)

| prior | tau 0 | tau 0.1 | tau 0.2 | tau 0.3 | tau 0.5 | tau 0.75 | tau 1 |
|---|---|---|---|---|---|---|---|
| sym0 | 0.00 / 0.00 | -0.05 / -0.08 | -0.28 / -0.29 | -0.62 / -0.59 | -1.53 / -1.42 | -2.89 / -2.71 | -4.21 / -3.99 |
| hpy2 | 0.00 / 0.00 | -0.13 / -0.12 | -0.32 / -0.25 | -0.52 / -0.38 | -1.01 / -0.71 | -1.67 / -1.19 | -2.30 / -1.68 |
| hpy3_depth | 0.00 / 0.00 | -0.18 / -0.17 | -0.47 / -0.39 | -0.75 / -0.59 | -1.24 / -0.96 | -1.73 / -1.31 | -2.14 / -1.60 |
| tree_ad3 | 0.00 / 0.00 | -0.15 / -0.13 | -0.49 / -0.39 | -0.83 / -0.64 | -1.35 / -1.01 | -1.82 / -1.32 | -2.15 / -1.54 |
| form_ad3_depth | 0.00 / 0.00 | -0.14 / -0.13 | -0.45 / -0.37 | -0.79 / -0.62 | -1.30 / -0.99 | -1.76 / -1.30 | -2.10 / -1.52 |
| fnprior_kn | 0.00 / 0.00 | -0.12 / -0.12 | -0.30 / -0.24 | -0.51 / -0.37 | -0.99 / -0.70 | -1.65 / -1.18 | -2.28 / -1.68 |

## Caveats

- Evidence is a Laplace approximation (hsr.likelihood); held-out densities are floored at LPD_FLOOR per point.
- Data are scaled by their root-mean-square on the full dataset (shared by all candidates and splits).
- Forms are scored by their code tree's probability (not the mass of all equivalent trees; see equivtrees.md); each prior is renormalised over the candidate set.
- The candidate sets contain PySR forms found on all of a dataset's points (adjudication only; the SR benchmark pools use PySR runs on the training points).

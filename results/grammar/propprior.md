# Property-tilted priors

Biological and ecological forms share semantic properties (positive, monotone, saturating, finite at x -> 0, ...) more than syntax. The tilted prior over coded trees (hsr.propprior)

    P_beta(T) = P_tree(T) exp(beta . phi(T)) / Z(beta),    Z(beta) = E_{P_tree}[exp(beta . phi(T))]

with phi(T) in [0, 1]^d is proper for every beta (exp(-|beta|_1) <= Z <= exp(|beta|_1); beta = 0 is P_tree). Base priors P_tree: hpy3_depth, fnprior_kn, tree_ad3, each retrained on GitHub Actions on exactly the training forms, weighting and seed of the committed runs (see Checks). Z is estimated by Monte Carlo from forward samples of P_tree at the run's test source: two independent sets of 5000 samples per run, A for fitting beta and B for every reported score, so beta is not tuned to the Monte Carlo noise in the reported log Z. Samples outside the one-variable space (fnprior's second variable) or over 200 nodes count with phi = 0. Scores are raw log P per model-form pair in nats, as in holdout.md. Built by `snakemake --use-conda --cores 1 propprior` from the Actions artifacts (run 46439398280).

## The properties

phi_k(T) = fraction of 64 constant draws for which property k holds. Magnitudes log-uniform on [0.1, 10.0] (one fixed set of draws for every tree; each constant leaf of the tree is its own constant, as the tree prior sees it); x on 200 log-spaced points on [0.01, 30.0] and probe points towards 0 (1e-4 ... 1e-16) and infinity (1e4 ... 1e16); s = median |f| on the grid, tol = 0.05. Ten properties at positive constants; the same ten with suffix _s at the same magnitudes with random signs (each constant negative with probability 1/2), because corpus keys absorb signs into constants (c0*exp(c1*x1) is usually a decay). Model positive: the first ten; model signed: all twenty. Definitions: hsr/propprior.py.

| property | holds for a draw when |
|---|---|
| varies | finite on the grid and not constant |
| finite | real and finite on the grid; no denominator, and no base of a negative power, is zero or changes sign there (no pole) |
| positive | finite and f > 0 on the grid |
| monotone | varies and f is non-decreasing or non-increasing on the grid |
| unimodal | varies and the steps of f change sign exactly once (one interior extremum) |
| saturating | monotone, \|f\| non-decreasing, and a finite nonzero limit at infinity |
| lim0 | finite limit as x -> 0+ (f(1e-12), f(1e-16) agree to tol (\|f\| + s)) |
| zero0 | lim0 and f -> 0 (f falls at least tenfold from x = 1e-4 to 1e-16) |
| liminf | finite limit as x -> infinity (f(1e12), f(1e16) agree to tol (\|f\| + s)) |
| polygrowth | at most polynomial growth: log-log slope of \|f\| from 1e4 to 1e8 <= 5.0 |

## Property profiles

Mean phi per model-form pair (equal weighting; P_tree samples: forward samples (set B) of each base prior trained on all training sources, at the hold-out test source).

| set | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| training pairs | 0.94 | 0.94 | 0.89 | 0.87 | 0.07 | 0.14 | 0.96 | 0.36 | 0.36 | 0.75 |
| hold-out seen pairs | 0.98 | 0.98 | 0.95 | 0.94 | 0.04 | 0.26 | 0.98 | 0.29 | 0.52 | 0.87 |
| hold-out novel pairs | 0.72 | 0.72 | 0.59 | 0.61 | 0.09 | 0.08 | 0.75 | 0.05 | 0.22 | 0.41 |
| mech_enzyme pairs | 1.00 | 1.00 | 1.00 | 0.83 | 0.17 | 0.48 | 0.99 | 0.57 | 0.96 | 0.99 |
| mech_compartment pairs | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0.02 | 0.00 | 0.00 |
| mech_temperature pairs | 0.92 | 0.92 | 0.80 | 0.79 | 0.13 | 0.28 | 0.00 | 0.00 | 0.74 | 1.00 |
| temporal 2010 seen pairs | 0.98 | 0.98 | 0.92 | 0.85 | 0.13 | 0.12 | 0.98 | 0.35 | 0.40 | 0.73 |
| temporal 2010 novel pairs | 0.83 | 0.83 | 0.73 | 0.62 | 0.18 | 0.04 | 0.95 | 0.11 | 0.36 | 0.55 |
| temporal 2015 seen pairs | 0.97 | 0.97 | 0.91 | 0.82 | 0.14 | 0.09 | 0.98 | 0.32 | 0.38 | 0.68 |
| temporal 2015 novel pairs | 0.77 | 0.77 | 0.69 | 0.59 | 0.16 | 0.07 | 0.91 | 0.10 | 0.43 | 0.55 |
| temporal 2020 seen pairs | 0.96 | 0.96 | 0.90 | 0.80 | 0.14 | 0.08 | 0.98 | 0.28 | 0.39 | 0.66 |
| temporal 2020 novel pairs | 0.89 | 0.89 | 0.83 | 0.69 | 0.18 | 0.03 | 0.97 | 0.04 | 0.35 | 0.49 |
| hpy3_depth samples | 0.93 | 0.93 | 0.86 | 0.82 | 0.10 | 0.09 | 0.96 | 0.36 | 0.34 | 0.73 |
| fnprior_kn samples | 0.91 | 0.92 | 0.86 | 0.84 | 0.06 | 0.05 | 0.95 | 0.38 | 0.24 | 0.80 |
| tree_ad3 samples | 0.94 | 0.94 | 0.89 | 0.86 | 0.07 | 0.14 | 0.97 | 0.38 | 0.36 | 0.76 |

| set | varies_s | finite_s | positive_s | monotone_s | unimodal_s | saturating_s | lim0_s | zero0_s | liminf_s | polygrowth_s |
|---|---|---|---|---|---|---|---|---|---|---|
| training pairs | 0.73 | 0.73 | 0.25 | 0.67 | 0.06 | 0.10 | 0.81 | 0.32 | 0.50 | 0.84 |
| hold-out seen pairs | 0.70 | 0.70 | 0.22 | 0.68 | 0.03 | 0.13 | 0.87 | 0.28 | 0.63 | 0.93 |
| hold-out novel pairs | 0.55 | 0.55 | 0.18 | 0.43 | 0.09 | 0.06 | 0.56 | 0.07 | 0.37 | 0.55 |
| mech_enzyme pairs | 0.52 | 0.52 | 0.18 | 0.41 | 0.10 | 0.25 | 0.97 | 0.63 | 0.98 | 1.00 |
| mech_compartment pairs | 1.00 | 1.00 | 0.35 | 0.92 | 0.07 | 0.04 | 0.99 | 0.02 | 0.35 | 0.36 |
| mech_temperature pairs | 0.67 | 0.67 | 0.21 | 0.61 | 0.06 | 0.28 | 0.38 | 0.38 | 0.74 | 1.00 |
| temporal 2010 seen pairs | 0.75 | 0.75 | 0.28 | 0.66 | 0.08 | 0.09 | 0.91 | 0.30 | 0.50 | 0.83 |
| temporal 2010 novel pairs | 0.46 | 0.46 | 0.15 | 0.30 | 0.13 | 0.02 | 0.74 | 0.09 | 0.42 | 0.59 |
| temporal 2015 seen pairs | 0.74 | 0.74 | 0.28 | 0.64 | 0.09 | 0.08 | 0.91 | 0.27 | 0.49 | 0.80 |
| temporal 2015 novel pairs | 0.43 | 0.43 | 0.13 | 0.29 | 0.12 | 0.03 | 0.73 | 0.06 | 0.45 | 0.56 |
| temporal 2020 seen pairs | 0.71 | 0.71 | 0.27 | 0.60 | 0.10 | 0.07 | 0.89 | 0.23 | 0.50 | 0.77 |
| temporal 2020 novel pairs | 0.55 | 0.55 | 0.17 | 0.39 | 0.14 | 0.03 | 0.82 | 0.03 | 0.42 | 0.55 |
| hpy3_depth samples | 0.71 | 0.72 | 0.24 | 0.65 | 0.06 | 0.08 | 0.80 | 0.32 | 0.46 | 0.83 |
| fnprior_kn samples | 0.75 | 0.76 | 0.29 | 0.71 | 0.04 | 0.04 | 0.82 | 0.35 | 0.34 | 0.87 |
| tree_ad3 samples | 0.72 | 0.72 | 0.25 | 0.66 | 0.06 | 0.10 | 0.81 | 0.33 | 0.49 | 0.85 |

## Model positive (10 properties)

### Fitted beta (LOSO)

beta maximises the mean over the 12 left-out sources of the mean log P_beta per pair (Z^ from set A), minus 0.001 |beta|^2. ± : jackknife standard error over sources (beta refitted with each source left out). Positive beta_k raises forms with property k. Correlated properties (e.g. varies and finite) share weight, so single coefficients are less stable than their sum.

equal weighting:

| prior | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | -0.03 ± 0.15 | -0.41 ± 0.17 | 0.02 ± 0.21 | 0.52 ± 0.20 | 0.00 ± 0.22 | 0.56 ± 0.35 | 0.11 ± 0.21 | -0.12 ± 0.27 | -0.07 ± 0.26 | 0.16 ± 0.44 |
| fnprior_kn | 0.88 ± 0.15 | -0.72 ± 0.24 | -0.16 ± 0.25 | 1.01 ± 0.18 | 0.92 ± 0.19 | 0.84 ± 0.37 | 0.31 ± 0.22 | 0.11 ± 0.27 | 0.66 ± 0.25 | -1.00 ± 0.42 |
| tree_ad3 | 0.00 ± 0.17 | -0.04 ± 0.17 | -0.01 ± 0.21 | 0.04 ± 0.23 | -0.01 ± 0.26 | 0.02 ± 0.37 | 0.03 ± 0.20 | 0.04 ± 0.26 | 0.02 ± 0.27 | -0.03 ± 0.47 |

pooled weighting:

| prior | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | -0.25 ± 0.16 | -1.06 ± 0.19 | 0.20 ± 0.23 | 0.76 ± 0.23 | -0.07 ± 0.21 | 0.48 ± 0.41 | -0.21 ± 0.20 | -0.48 ± 0.28 | -0.50 ± 0.25 | 0.40 ± 0.43 |
| fnprior_kn | 0.94 ± 0.14 | -1.43 ± 0.25 | 0.17 ± 0.21 | 1.07 ± 0.19 | 1.04 ± 0.18 | 1.21 ± 0.44 | 0.01 ± 0.23 | -0.32 ± 0.30 | -0.06 ± 0.25 | -0.30 ± 0.40 |
| tree_ad3 | -0.64 ± 0.19 | -0.89 ± 0.20 | -0.05 ± 0.28 | 0.61 ± 0.26 | -0.28 ± 0.24 | -0.02 ± 0.42 | -0.35 ± 0.24 | -0.24 ± 0.28 | -0.31 ± 0.27 | 0.18 ± 0.46 |

### Leave-one-source-out

Honest LOSO: each left-out source scored with beta fitted on the other 11 sources and its own Z^ (set B); mean over sources of the mean log P per pair. Gain seen / novel: mean over sources with such pairs of (tilted - base) on that subset. In-sample: the fitting objective at the full beta minus at beta = 0 (set A, ridge included).

| prior | weighting | base | tilted (honest) | gain | gain seen | gain novel | in-sample gain |
|---|---|---|---|---|---|---|---|
| hpy3_depth | equal | -8.34 | -8.40 | -0.06 | -0.03 | -0.19 | 0.03 |
| hpy3_depth | pooled | -8.44 | -8.47 | -0.03 | -0.01 | -0.08 | 0.06 |
| fnprior_kn | equal | -8.88 | -8.81 | 0.07 | 0.08 | 0.00 | 0.13 |
| fnprior_kn | pooled | -9.37 | -9.36 | 0.01 | 0.03 | -0.07 | 0.10 |
| tree_ad3 | equal | -7.69 | -7.78 | -0.09 | -0.08 | -0.08 | 0.00 |
| tree_ad3 | pooled | -7.61 | -7.65 | -0.04 | -0.05 | 0.00 | 0.05 |

Per source (equal weighting; base -> tilted (gain seen / gain novel)):

| source | pairs | novel | hpy3_depth | fnprior_kn | tree_ad3 |
|---|---|---|---|---|---|
| biomodels | 3481 | 110 | -5.41 -> -5.39 (0.03 / -0.15) | -6.03 -> -6.02 (0.02 / -0.05) | -4.28 -> -4.32 (-0.04 / -0.04) |
| sabiork | 7971 | 108 | -3.83 -> -3.85 (-0.02 / -0.15) | -4.56 -> -4.17 (0.39 / 0.04) | -3.34 -> -3.61 (-0.28 / -0.00) |
| cellml | 4493 | 562 | -7.69 -> -7.71 (-0.01 / -0.13) | -8.27 -> -8.25 (0.01 / 0.09) | -6.78 -> -6.82 (-0.04 / -0.03) |
| curvelib | 38 | 8 | -8.12 -> -8.26 (-0.11 / -0.23) | -9.06 -> -8.90 (0.28 / -0.29) | -7.89 -> -7.98 (-0.08 / -0.12) |
| biocat | 54 | 4 | -5.74 -> -5.80 (-0.06 / -0.21) | -7.24 -> -6.90 (0.32 / 0.50) | -5.38 -> -5.43 (-0.05 / -0.11) |
| biomodels_nc | 2400 | 272 | -7.54 -> -7.50 (0.05 / -0.06) | -8.31 -> -8.27 (0.05 / -0.07) | -6.52 -> -6.55 (-0.04 / -0.04) |
| thermal | 82 | 51 | -17.63 -> -17.80 (-0.06 / -0.24) | -16.60 -> -16.69 (0.01 / -0.16) | -17.03 -> -17.15 (-0.07 / -0.16) |
| ecocurves | 99 | 28 | -9.86 -> -9.99 (-0.09 / -0.23) | -10.38 -> -10.31 (0.09 / 0.03) | -10.14 -> -10.23 (-0.08 / -0.13) |
| modeldb | 19625 | 7287 | -16.15 -> -16.31 (-0.09 / -0.28) | -16.41 -> -16.27 (0.08 / 0.24) | -14.52 -> -14.59 (-0.05 / -0.13) |
| nlmixr2lib | 222 | 17 | -5.12 -> -5.10 (0.04 / -0.14) | -5.25 -> -5.36 (-0.12 / -0.05) | -5.10 -> -5.18 (-0.08 / -0.04) |
| allodb | 80 | 13 | -5.93 -> -6.07 (-0.13 / -0.21) | -6.38 -> -6.61 (-0.25 / -0.19) | -6.42 -> -6.55 (-0.13 / -0.13) |
| jws | 2929 | 68 | -7.09 -> -7.05 (0.04 / -0.21) | -8.02 -> -7.92 (0.10 / -0.09) | -4.92 -> -4.96 (-0.04 / -0.06) |

### Hold-out sources, mechanism-derived forms and temporal hold-out

Mean raw log P per model-form pair (finite pairs), base -> tilted with the full-LOSO beta; gain = tilted - base = beta . (mean phi of the pairs) - log Z^(beta), whose only Monte Carlo error is that of log Z^ (MC se, set B). Novel penalty: OLS coefficient of the novel indicator at fixed node count.

equal weighting:

| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | novel penalty base -> tilted | MC se |
|---|---|---|---|---|---|---|---|---|---|---|
| all hold-out sources | hpy3_depth | 537 (42) | -6.01 -> -5.89 | -4.75 -> -4.62 | -20.79 -> -20.88 | 0.11 | 0.13 | -0.08 | -8.47 -> -8.62 | 0.003 |
| all hold-out sources | fnprior_kn | 537 (42) | -6.97 -> -6.72 | -5.90 -> -5.63 | -19.55 -> -19.54 | 0.25 | 0.27 | 0.01 | -5.14 -> -5.50 | 0.008 |
| all hold-out sources | tree_ad3 | 537 (42) | -5.58 -> -5.58 | -4.06 -> -4.06 | -23.46 -> -23.47 | -0.00 | -0.00 | -0.01 | -13.37 -> -13.38 | 0.000 |
| rnls | hpy3_depth | 110 (12) | -6.82 -> -6.78 | -5.64 -> -5.59 | -16.44 -> -16.50 | 0.04 | 0.05 | -0.06 | -8.05 -> -8.14 | 0.003 |
| rnls | fnprior_kn | 110 (12) | -8.23 -> -8.01 | -7.21 -> -6.97 | -16.50 -> -16.50 | 0.22 | 0.25 | 0.00 | -4.98 -> -5.36 | 0.008 |
| rnls | tree_ad3 | 110 (12) | -6.37 -> -6.37 | -4.86 -> -4.86 | -18.66 -> -18.67 | -0.00 | -0.00 | -0.01 | -13.15 -> -13.16 | 0.000 |
| ratelaws | hpy3_depth | 338 (0) | -4.30 -> -4.13 | -4.30 -> -4.13 |  ->  | 0.17 | 0.17 |  |  | 0.003 |
| ratelaws | fnprior_kn | 338 (0) | -5.27 -> -4.99 | -5.27 -> -4.99 |  ->  | 0.28 | 0.28 |  |  | 0.008 |
| ratelaws | tree_ad3 | 338 (0) | -3.61 -> -3.61 | -3.61 -> -3.61 |  ->  | 0.00 | 0.00 |  |  | 0.000 |
| ecocat2 | hpy3_depth | 89 (30) | -11.47 -> -11.49 | -5.84 -> -5.82 | -22.53 -> -22.63 | -0.02 | 0.02 | -0.09 | -6.85 -> -6.88 | 0.003 |
| ecocat2 | fnprior_kn | 89 (30) | -11.86 -> -11.70 | -7.33 -> -7.09 | -20.77 -> -20.76 | 0.16 | 0.24 | 0.01 | -4.40 -> -4.47 | 0.008 |
| ecocat2 | tree_ad3 | 89 (30) | -12.09 -> -12.10 | -5.33 -> -5.34 | -25.38 -> -25.39 | -0.01 | -0.00 | -0.01 | -10.29 -> -10.30 | 0.000 |
| mechanisms: enzyme | hpy3_depth | 1000 (68) | -6.28 -> -6.13 | -5.66 -> -5.47 | -14.79 -> -15.08 | 0.15 | 0.18 | -0.30 | -0.15 -> -0.12 | 0.003 |
| mechanisms: enzyme | fnprior_kn | 1000 (68) | -7.20 -> -6.53 | -6.63 -> -5.93 | -15.08 -> -14.85 | 0.67 | 0.70 | 0.23 | 1.04 -> 1.04 | 0.008 |
| mechanisms: enzyme | tree_ad3 | 1000 (68) | -5.88 -> -5.86 | -5.03 -> -5.02 | -17.44 -> -17.46 | 0.02 | 0.02 | -0.01 | -4.24 -> -4.23 | 0.000 |
| mechanisms: compartment | hpy3_depth | 947 (117) | -5.47 -> -5.53 | -4.68 -> -4.74 | -11.02 -> -11.09 | -0.06 | -0.06 | -0.07 | -1.52 -> -1.54 | 0.003 |
| mechanisms: compartment | fnprior_kn | 947 (117) | -7.10 -> -6.53 | -6.01 -> -5.44 | -14.85 -> -14.27 | 0.58 | 0.58 | 0.58 | 0.49 -> 0.51 | 0.008 |
| mechanisms: compartment | tree_ad3 | 947 (117) | -5.30 -> -5.29 | -4.60 -> -4.60 | -10.20 -> -10.20 | 0.00 | 0.00 | 0.00 | -2.52 -> -2.51 | 0.000 |
| mechanisms: temperature | hpy3_depth | 283 (201) | -18.71 -> -18.69 | -8.70 -> -8.74 | -22.79 -> -22.75 | 0.02 | -0.04 | 0.04 | -2.95 -> -2.99 | 0.003 |
| mechanisms: temperature | fnprior_kn | 283 (201) | -23.99 -> -24.07 | -13.10 -> -13.09 | -28.43 -> -28.54 | -0.08 | 0.01 | -0.11 | -0.82 -> -1.44 | 0.008 |
| mechanisms: temperature | tree_ad3 | 283 (201) | -27.07 -> -27.11 | -6.48 -> -6.52 | -35.47 -> -35.51 | -0.04 | -0.04 | -0.04 | -14.72 -> -14.74 | 0.000 |
| temporal 2010 | hpy3_depth | 22914 (2241) | -10.72 -> -10.76 | -8.50 -> -8.53 | -31.17 -> -31.30 | -0.04 | -0.03 | -0.13 | -5.97 -> -5.97 | 0.004 |
| temporal 2010 | fnprior_kn | 22914 (2241) | -13.03 -> -12.86 | -10.75 -> -10.57 | -34.06 -> -33.99 | 0.17 | 0.18 | 0.07 | -2.47 -> -2.71 | 0.008 |
| temporal 2010 | tree_ad3 | 22914 (2241) | -7.28 -> -7.29 | -5.25 -> -5.25 | -26.07 -> -26.08 | -0.00 | -0.00 | -0.01 | -15.09 -> -15.09 | 0.000 |
| temporal 2015 | hpy3_depth | 14821 (1017) | -11.24 -> -11.28 | -9.50 -> -9.54 | -34.78 -> -34.88 | -0.04 | -0.04 | -0.10 | -8.04 -> -7.99 | 0.003 |
| temporal 2015 | fnprior_kn | 14821 (1017) | -14.04 -> -13.85 | -12.20 -> -12.01 | -38.90 -> -38.82 | 0.19 | 0.19 | 0.08 | -4.11 -> -4.36 | 0.008 |
| temporal 2015 | tree_ad3 | 14821 (1017) | -7.18 -> -7.18 | -5.56 -> -5.56 | -29.15 -> -29.16 | -0.00 | -0.00 | -0.01 | -17.96 -> -17.96 | 0.000 |
| temporal 2020 | hpy3_depth | 6369 (264) | -11.45 -> -11.51 | -10.40 -> -10.46 | -35.63 -> -35.75 | -0.06 | -0.06 | -0.12 | -6.92 -> -6.89 | 0.003 |
| temporal 2020 | fnprior_kn | 6369 (264) | -14.48 -> -14.31 | -13.43 -> -13.26 | -38.75 -> -38.58 | 0.17 | 0.17 | 0.16 | -1.59 -> -1.72 | 0.008 |
| temporal 2020 | tree_ad3 | 6369 (264) | -6.99 -> -7.00 | -6.00 -> -6.00 | -30.03 -> -30.04 | -0.01 | -0.01 | -0.01 | -16.75 -> -16.75 | 0.000 |

pooled weighting:

| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | novel penalty base -> tilted | MC se |
|---|---|---|---|---|---|---|---|---|---|---|
| all hold-out sources | hpy3_depth | 537 (42) | -6.43 -> -6.28 | -5.20 -> -5.06 | -20.92 -> -20.73 | 0.15 | 0.14 | 0.20 | -7.60 -> -7.50 | 0.004 |
| all hold-out sources | fnprior_kn | 537 (42) | -7.39 -> -7.15 | -6.26 -> -6.01 | -20.68 -> -20.66 | 0.23 | 0.25 | 0.02 | -5.47 -> -5.76 | 0.007 |
| all hold-out sources | tree_ad3 | 537 (42) | -5.71 -> -5.66 | -4.37 -> -4.34 | -21.58 -> -21.20 | 0.05 | 0.03 | 0.37 | -10.85 -> -10.51 | 0.005 |
| rnls | hpy3_depth | 110 (12) | -7.89 -> -7.74 | -6.68 -> -6.55 | -17.80 -> -17.53 | 0.15 | 0.13 | 0.27 | -6.09 -> -5.89 | 0.004 |
| rnls | fnprior_kn | 110 (12) | -8.92 -> -8.76 | -7.85 -> -7.67 | -17.68 -> -17.67 | 0.16 | 0.18 | 0.01 | -4.66 -> -4.91 | 0.007 |
| rnls | tree_ad3 | 110 (12) | -6.96 -> -6.80 | -5.68 -> -5.56 | -17.39 -> -16.91 | 0.15 | 0.11 | 0.47 | -10.14 -> -9.70 | 0.005 |
| ratelaws | hpy3_depth | 338 (0) | -4.52 -> -4.37 | -4.52 -> -4.37 |  ->  | 0.15 | 0.15 |  |  | 0.004 |
| ratelaws | fnprior_kn | 338 (0) | -5.49 -> -5.20 | -5.49 -> -5.20 |  ->  | 0.29 | 0.29 |  |  | 0.007 |
| ratelaws | tree_ad3 | 338 (0) | -3.69 -> -3.70 | -3.69 -> -3.70 |  ->  | -0.01 | -0.01 |  |  | 0.005 |
| ecocat2 | hpy3_depth | 89 (30) | -11.86 -> -11.74 | -6.62 -> -6.51 | -22.17 -> -22.01 | 0.12 | 0.10 | 0.17 | -6.67 -> -6.68 | 0.004 |
| ecocat2 | fnprior_kn | 89 (30) | -12.71 -> -12.59 | -8.05 -> -7.89 | -21.88 -> -21.85 | 0.12 | 0.17 | 0.03 | -4.73 -> -4.75 | 0.007 |
| ecocat2 | tree_ad3 | 89 (30) | -11.87 -> -11.70 | -6.08 -> -5.99 | -23.25 -> -22.92 | 0.17 | 0.09 | 0.33 | -7.51 -> -7.51 | 0.005 |
| mechanisms: enzyme | hpy3_depth | 1000 (68) | -6.23 -> -6.39 | -5.55 -> -5.67 | -15.60 -> -16.26 | -0.16 | -0.13 | -0.66 | -0.33 -> -0.30 | 0.004 |
| mechanisms: enzyme | fnprior_kn | 1000 (68) | -7.20 -> -6.81 | -6.57 -> -6.14 | -15.96 -> -16.09 | 0.39 | 0.43 | -0.14 | -0.27 -> -0.37 | 0.007 |
| mechanisms: enzyme | tree_ad3 | 1000 (68) | -5.45 -> -5.74 | -4.73 -> -5.00 | -15.33 -> -15.94 | -0.30 | -0.28 | -0.60 | -2.70 -> -2.60 | 0.005 |
| mechanisms: compartment | hpy3_depth | 947 (117) | -5.89 -> -5.80 | -5.10 -> -5.01 | -11.46 -> -11.41 | 0.09 | 0.09 | 0.06 | -1.66 -> -1.76 | 0.004 |
| mechanisms: compartment | fnprior_kn | 947 (117) | -7.30 -> -6.96 | -6.17 -> -5.83 | -15.27 -> -14.95 | 0.34 | 0.34 | 0.32 | 0.67 -> 0.60 | 0.007 |
| mechanisms: compartment | tree_ad3 | 947 (117) | -5.74 -> -5.63 | -5.10 -> -4.99 | -10.27 -> -10.18 | 0.11 | 0.11 | 0.09 | -2.04 -> -2.09 | 0.005 |
| mechanisms: temperature | hpy3_depth | 283 (201) | -28.37 -> -28.00 | -13.85 -> -13.62 | -34.29 -> -33.87 | 0.37 | 0.22 | 0.42 | -3.34 -> -3.07 | 0.004 |
| mechanisms: temperature | fnprior_kn | 283 (201) | -30.56 -> -30.31 | -16.70 -> -16.56 | -36.21 -> -35.92 | 0.24 | 0.14 | 0.29 | -0.72 -> -0.88 | 0.007 |
| mechanisms: temperature | tree_ad3 | 283 (201) | -26.35 -> -25.97 | -10.73 -> -10.42 | -32.72 -> -32.32 | 0.38 | 0.31 | 0.40 | -8.22 -> -7.99 | 0.005 |
| temporal 2010 | hpy3_depth | 22914 (2241) | -9.45 -> -9.48 | -7.48 -> -7.51 | -27.62 -> -27.64 | -0.03 | -0.03 | -0.02 | -6.81 -> -6.72 | 0.004 |
| temporal 2010 | fnprior_kn | 22914 (2241) | -12.35 -> -12.32 | -10.19 -> -10.16 | -32.24 -> -32.31 | 0.03 | 0.04 | -0.07 | -2.83 -> -2.98 | 0.007 |
| temporal 2010 | tree_ad3 | 22914 (2241) | -6.70 -> -6.71 | -4.78 -> -4.81 | -24.34 -> -24.23 | -0.01 | -0.03 | 0.11 | -14.27 -> -14.12 | 0.005 |
| temporal 2015 | hpy3_depth | 14821 (1017) | -10.01 -> -10.04 | -8.43 -> -8.47 | -31.40 -> -31.37 | -0.04 | -0.04 | 0.03 | -8.31 -> -8.17 | 0.005 |
| temporal 2015 | fnprior_kn | 14821 (1017) | -13.23 -> -13.19 | -11.52 -> -11.47 | -36.49 -> -36.53 | 0.04 | 0.05 | -0.04 | -4.22 -> -4.35 | 0.007 |
| temporal 2015 | tree_ad3 | 14821 (1017) | -6.58 -> -6.59 | -5.03 -> -5.06 | -27.64 -> -27.46 | -0.01 | -0.03 | 0.18 | -17.41 -> -17.20 | 0.005 |
| temporal 2020 | hpy3_depth | 6369 (264) | -10.11 -> -10.16 | -9.16 -> -9.20 | -32.29 -> -32.31 | -0.05 | -0.05 | -0.03 | -7.50 -> -7.42 | 0.004 |
| temporal 2020 | fnprior_kn | 6369 (264) | -13.34 -> -13.27 | -12.37 -> -12.30 | -35.84 -> -35.77 | 0.06 | 0.06 | 0.06 | -2.91 -> -2.97 | 0.007 |
| temporal 2020 | tree_ad3 | 6369 (264) | -6.30 -> -6.33 | -5.35 -> -5.38 | -28.24 -> -28.21 | -0.03 | -0.03 | 0.03 | -16.22 -> -16.16 | 0.005 |

### Monte Carlo error of log Z

At the fitted beta: log Z^ from set B with its delta-method standard error, the effective sample size of the tilted weights, |log Z^_A - log Z^_B| (two independent estimates) and the fraction of samples outside the space. An error in log Z^ shifts every form of a run by the same amount: it moves mean scores but not rankings within a run, and it cancels in the look-alike test.

| prior | weighting | run | log Z^_B | se | ESS / N | abs(A - B) | outside |
|---|---|---|---|---|---|---|---|
| hpy3_depth | equal | mechholdout_equal | 0.268 | 0.003 | 4729 / 5000 | 0.000 | 0.000 |
| hpy3_depth | equal | temporal_2010_equal | 0.276 | 0.004 | 4708 / 5000 | 0.002 | 0.000 |
| hpy3_depth | equal | temporal_2015_equal | 0.267 | 0.003 | 4733 / 5000 | 0.001 | 0.000 |
| hpy3_depth | equal | temporal_2020_equal | 0.272 | 0.003 | 4725 / 5000 | 0.004 | 0.000 |
| hpy3_depth | pooled | mechholdout_pooled | -0.660 | 0.004 | 4541 / 5000 | 0.000 | 0.000 |
| hpy3_depth | pooled | temporal_2010_pooled | -0.658 | 0.004 | 4558 / 5000 | 0.007 | 0.000 |
| hpy3_depth | pooled | temporal_2015_pooled | -0.662 | 0.005 | 4535 / 5000 | 0.006 | 0.000 |
| hpy3_depth | pooled | temporal_2020_pooled | -0.658 | 0.004 | 4550 / 5000 | 0.001 | 0.000 |
| fnprior_kn | equal | mechholdout_equal | 0.738 | 0.008 | 3810 / 5000 | 0.029 | 0.000 |
| fnprior_kn | equal | temporal_2010_equal | 0.769 | 0.008 | 3735 / 5000 | 0.002 | 0.000 |
| fnprior_kn | equal | temporal_2015_equal | 0.755 | 0.008 | 3810 / 5000 | 0.011 | 0.000 |
| fnprior_kn | equal | temporal_2020_equal | 0.775 | 0.008 | 3750 / 5000 | 0.002 | 0.000 |
| fnprior_kn | pooled | mechholdout_pooled | 0.423 | 0.007 | 4122 / 5000 | 0.011 | 0.000 |
| fnprior_kn | pooled | temporal_2010_pooled | 0.482 | 0.007 | 3962 / 5000 | 0.015 | 0.000 |
| fnprior_kn | pooled | temporal_2015_pooled | 0.455 | 0.007 | 4003 / 5000 | 0.002 | 0.000 |
| fnprior_kn | pooled | temporal_2020_pooled | 0.436 | 0.007 | 4089 / 5000 | 0.017 | 0.000 |
| tree_ad3 | equal | mechholdout_equal | 0.015 | 0.000 | 4997 / 5000 | 0.001 | 0.000 |
| tree_ad3 | equal | temporal_2010_equal | 0.016 | 0.000 | 4997 / 5000 | 0.001 | 0.000 |
| tree_ad3 | equal | temporal_2015_equal | 0.015 | 0.000 | 4997 / 5000 | 0.001 | 0.000 |
| tree_ad3 | equal | temporal_2020_equal | 0.015 | 0.000 | 4997 / 5000 | 0.000 | 0.000 |
| tree_ad3 | pooled | mechholdout_pooled | -1.434 | 0.005 | 4434 / 5000 | 0.008 | 0.000 |
| tree_ad3 | pooled | temporal_2010_pooled | -1.459 | 0.005 | 4475 / 5000 | 0.008 | 0.000 |
| tree_ad3 | pooled | temporal_2015_pooled | -1.453 | 0.005 | 4508 / 5000 | 0.003 | 0.001 |
| tree_ad3 | pooled | temporal_2020_pooled | -1.442 | 0.005 | 4490 / 5000 | 0.010 | 0.000 |

### Look-alike test

Committed designs and evidence shards (lookalike.md); P_beta renormalised over each dataset's candidate set (Z cancels), with the full-LOSO beta of the same weighting. P(true): mean posterior probability of the truth over the candidate set; MAP: fraction of datasets where the truth is the posterior mode; log P(true): mean over datasets where the true-form fit succeeded.

#### Design A: at most 5 constants and 15 nodes (evidence: Actions run 46439398082)

equal weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.052 | 0.042 | 0.062 | 0.066 | 0.060 | 0.073 | -10.00 | -9.80 |
| hpy3_depth | 0.071 | 0.112 | 0.029 | 0.095 | 0.157 | 0.031 | -9.03 | -15.16 |
| hpy3_depth + phi | 0.072 | 0.113 | 0.029 | 0.097 | 0.157 | 0.035 | -9.08 | -15.30 |
| fnprior_kn | 0.072 | 0.115 | 0.026 | 0.080 | 0.137 | 0.021 | -10.15 | -13.57 |
| fnprior_kn + phi | 0.075 | 0.122 | 0.027 | 0.087 | 0.150 | 0.021 | -9.94 | -13.76 |
| tree_ad3 | 0.069 | 0.107 | 0.029 | 0.088 | 0.140 | 0.035 | -8.59 | -17.62 |
| tree_ad3 + phi | 0.069 | 0.108 | 0.029 | 0.088 | 0.140 | 0.035 | -8.59 | -17.64 |

pooled weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.052 | 0.042 | 0.062 | 0.066 | 0.060 | 0.073 | -10.00 | -9.80 |
| hpy3_depth | 0.067 | 0.110 | 0.022 | 0.078 | 0.133 | 0.021 | -9.70 | -15.03 |
| hpy3_depth + phi | 0.068 | 0.111 | 0.023 | 0.080 | 0.137 | 0.021 | -9.73 | -15.07 |
| fnprior_kn | 0.069 | 0.112 | 0.025 | 0.078 | 0.130 | 0.024 | -10.56 | -13.69 |
| fnprior_kn + phi | 0.071 | 0.116 | 0.025 | 0.082 | 0.137 | 0.024 | -10.51 | -13.84 |
| tree_ad3 | 0.068 | 0.111 | 0.022 | 0.087 | 0.140 | 0.031 | -9.35 | -16.23 |
| tree_ad3 + phi | 0.069 | 0.116 | 0.021 | 0.082 | 0.143 | 0.017 | -9.29 | -16.12 |

#### Design B: at most 7 constants and 25 nodes (evidence: Actions run 46439519095)

equal weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.025 | 0.027 | 0.023 | 0.038 | 0.043 | 0.034 | -11.11 | -19.59 |
| hpy3_depth | 0.050 | 0.105 | 0.018 | 0.061 | 0.127 | 0.022 | -9.96 | -27.36 |
| hpy3_depth + phi | 0.051 | 0.107 | 0.018 | 0.065 | 0.139 | 0.022 | -10.01 | -27.47 |
| fnprior_kn | 0.047 | 0.102 | 0.014 | 0.053 | 0.114 | 0.016 | -10.85 | -27.00 |
| fnprior_kn + phi | 0.050 | 0.111 | 0.014 | 0.056 | 0.123 | 0.016 | -10.70 | -26.90 |
| tree_ad3 | 0.046 | 0.095 | 0.017 | 0.061 | 0.127 | 0.022 | -9.80 | -29.73 |
| tree_ad3 + phi | 0.046 | 0.096 | 0.017 | 0.061 | 0.127 | 0.022 | -9.80 | -29.74 |

pooled weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.025 | 0.027 | 0.023 | 0.038 | 0.043 | 0.034 | -11.11 | -19.59 |
| hpy3_depth | 0.047 | 0.102 | 0.014 | 0.057 | 0.123 | 0.018 | -10.64 | -27.49 |
| hpy3_depth + phi | 0.048 | 0.104 | 0.015 | 0.056 | 0.120 | 0.018 | -10.63 | -27.55 |
| fnprior_kn | 0.045 | 0.103 | 0.011 | 0.048 | 0.114 | 0.009 | -11.06 | -27.09 |
| fnprior_kn + phi | 0.047 | 0.109 | 0.011 | 0.051 | 0.120 | 0.011 | -11.00 | -27.06 |
| tree_ad3 | 0.043 | 0.095 | 0.013 | 0.051 | 0.111 | 0.016 | -10.56 | -27.79 |
| tree_ad3 + phi | 0.045 | 0.097 | 0.014 | 0.050 | 0.105 | 0.018 | -10.47 | -27.78 |

## Model signed (20 properties)

### Fitted beta (LOSO)

beta maximises the mean over the 12 left-out sources of the mean log P_beta per pair (Z^ from set A), minus 0.001 |beta|^2. ± : jackknife standard error over sources (beta refitted with each source left out). Positive beta_k raises forms with property k. Correlated properties (e.g. varies and finite) share weight, so single coefficients are less stable than their sum.

equal weighting:

| prior | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | -0.07 ± 0.18 | -0.46 ± 0.15 | 0.06 ± 0.20 | 0.45 ± 0.26 | -0.12 ± 0.25 | 0.52 ± 0.37 | -0.12 ± 0.49 | 0.37 ± 0.48 | -0.39 ± 0.29 | 0.70 ± 0.21 |
| fnprior_kn | 0.36 ± 0.21 | -0.74 ± 0.22 | 0.59 ± 0.35 | 0.84 ± 0.25 | 0.52 ± 0.21 | 0.04 ± 0.39 | 0.67 ± 0.55 | 0.61 ± 0.46 | 0.07 ± 0.25 | -0.21 ± 0.16 |
| tree_ad3 | 0.01 ± 0.17 | -0.03 ± 0.17 | -0.02 ± 0.22 | 0.04 ± 0.27 | 0.00 ± 0.33 | -0.00 ± 0.34 | 0.02 ± 0.44 | -0.02 ± 0.44 | -0.04 ± 0.43 | 0.02 ± 0.41 |

| prior | varies_s | finite_s | positive_s | monotone_s | unimodal_s | saturating_s | lim0_s | zero0_s | liminf_s | polygrowth_s |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | 0.19 ± 0.22 | -0.08 ± 0.23 | 0.28 ± 0.77 | -0.09 ± 0.37 | 0.82 ± 0.41 | 0.49 ± 1.05 | 0.30 ± 0.64 | -0.71 ± 0.59 | 0.29 ± 0.47 | -0.61 ± 0.45 |
| fnprior_kn | 1.16 ± 0.19 | 0.48 ± 0.20 | -3.69 ± 0.81 | 0.06 ± 0.34 | 1.71 ± 0.35 | 2.25 ± 0.99 | -0.42 ± 0.68 | -0.55 ± 0.54 | 0.80 ± 0.44 | -1.00 ± 0.51 |
| tree_ad3 | -0.01 ± 0.21 | -0.05 ± 0.21 | 0.06 ± 0.78 | 0.01 ± 0.38 | 0.01 ± 0.35 | 0.04 ± 0.95 | 0.01 ± 0.56 | 0.07 ± 0.57 | 0.05 ± 0.58 | -0.05 ± 0.34 |

pooled weighting:

| prior | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | -0.31 ± 0.18 | -1.10 ± 0.22 | 0.21 ± 0.28 | 0.82 ± 0.32 | -0.03 ± 0.34 | 0.36 ± 0.56 | 1.15 ± 0.52 | -0.38 ± 0.54 | -0.52 ± 0.21 | 0.35 ± 0.23 |
| fnprior_kn | 0.31 ± 0.21 | -1.27 ± 0.23 | 0.95 ± 0.30 | 0.96 ± 0.26 | 0.67 ± 0.23 | 0.26 ± 0.43 | 1.91 ± 0.57 | 0.27 ± 0.55 | -0.62 ± 0.30 | 0.36 ± 0.17 |
| tree_ad3 | -0.59 ± 0.17 | -0.71 ± 0.16 | -0.15 ± 0.34 | 0.65 ± 0.33 | -0.45 ± 0.41 | -0.04 ± 0.45 | 1.14 ± 0.49 | -0.64 ± 0.53 | -0.32 ± 0.26 | -0.21 ± 0.41 |

| prior | varies_s | finite_s | positive_s | monotone_s | unimodal_s | saturating_s | lim0_s | zero0_s | liminf_s | polygrowth_s |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | 0.01 ± 0.25 | -0.36 ± 0.26 | -0.96 ± 0.65 | 0.96 ± 0.41 | 0.71 ± 0.49 | 0.47 ± 1.43 | -1.63 ± 0.65 | -0.11 ± 0.63 | 0.29 ± 0.43 | -0.01 ± 0.49 |
| fnprior_kn | 1.17 ± 0.21 | 0.45 ± 0.23 | -4.26 ± 0.72 | 0.53 ± 0.30 | 1.75 ± 0.37 | 2.78 ± 0.96 | -2.24 ± 0.65 | -0.51 ± 0.60 | 0.95 ± 0.46 | -0.97 ± 0.55 |
| tree_ad3 | 0.24 ± 0.31 | -0.19 ± 0.30 | -1.04 ± 0.63 | 0.50 ± 0.42 | 0.50 ± 0.58 | -0.12 ± 1.14 | -1.72 ± 0.58 | 0.56 ± 0.65 | 0.41 ± 0.42 | 0.42 ± 0.36 |

### Leave-one-source-out

Honest LOSO: each left-out source scored with beta fitted on the other 11 sources and its own Z^ (set B); mean over sources of the mean log P per pair. Gain seen / novel: mean over sources with such pairs of (tilted - base) on that subset. In-sample: the fitting objective at the full beta minus at beta = 0 (set A, ridge included).

| prior | weighting | base | tilted (honest) | gain | gain seen | gain novel | in-sample gain |
|---|---|---|---|---|---|---|---|
| hpy3_depth | equal | -8.34 | -8.45 | -0.11 | -0.08 | -0.23 | 0.04 |
| hpy3_depth | pooled | -8.44 | -8.47 | -0.02 | -0.01 | 0.05 | 0.13 |
| fnprior_kn | equal | -8.88 | -8.73 | 0.15 | 0.19 | 0.12 | 0.26 |
| fnprior_kn | pooled | -9.37 | -9.10 | 0.27 | 0.31 | 0.38 | 0.38 |
| tree_ad3 | equal | -7.69 | -7.84 | -0.15 | -0.13 | -0.15 | 0.00 |
| tree_ad3 | pooled | -7.61 | -7.64 | -0.03 | -0.04 | 0.13 | 0.12 |

### Hold-out sources, mechanism-derived forms and temporal hold-out

Mean raw log P per model-form pair (finite pairs), base -> tilted with the full-LOSO beta; gain = tilted - base = beta . (mean phi of the pairs) - log Z^(beta), whose only Monte Carlo error is that of log Z^ (MC se, set B). Novel penalty: OLS coefficient of the novel indicator at fixed node count.

equal weighting:

| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | novel penalty base -> tilted | MC se |
|---|---|---|---|---|---|---|---|---|---|---|
| all hold-out sources | hpy3_depth | 537 (42) | -6.01 -> -5.90 | -4.75 -> -4.64 | -20.79 -> -20.84 | 0.10 | 0.11 | -0.05 | -8.47 -> -8.56 | 0.004 |
| all hold-out sources | fnprior_kn | 537 (42) | -6.97 -> -6.58 | -5.90 -> -5.49 | -19.55 -> -19.47 | 0.38 | 0.41 | 0.08 | -5.14 -> -5.50 | 0.011 |
| all hold-out sources | tree_ad3 | 537 (42) | -5.58 -> -5.58 | -4.06 -> -4.06 | -23.46 -> -23.47 | -0.00 | -0.00 | -0.01 | -13.37 -> -13.38 | 0.000 |
| rnls | hpy3_depth | 110 (12) | -6.82 -> -6.77 | -5.64 -> -5.58 | -16.44 -> -16.53 | 0.05 | 0.06 | -0.09 | -8.05 -> -8.19 | 0.004 |
| rnls | fnprior_kn | 110 (12) | -8.23 -> -7.81 | -7.21 -> -6.75 | -16.50 -> -16.50 | 0.42 | 0.47 | 0.00 | -4.98 -> -5.55 | 0.011 |
| rnls | tree_ad3 | 110 (12) | -6.37 -> -6.37 | -4.86 -> -4.86 | -18.66 -> -18.67 | -0.00 | -0.00 | -0.01 | -13.15 -> -13.16 | 0.000 |
| ratelaws | hpy3_depth | 338 (0) | -4.30 -> -4.16 | -4.30 -> -4.16 |  ->  | 0.14 | 0.14 |  |  | 0.004 |
| ratelaws | fnprior_kn | 338 (0) | -5.27 -> -4.88 | -5.27 -> -4.88 |  ->  | 0.39 | 0.39 |  |  | 0.011 |
| ratelaws | tree_ad3 | 338 (0) | -3.61 -> -3.61 | -3.61 -> -3.61 |  ->  | -0.00 | -0.00 |  |  | 0.000 |
| ecocat2 | hpy3_depth | 89 (30) | -11.47 -> -11.45 | -5.84 -> -5.79 | -22.53 -> -22.56 | 0.02 | 0.05 | -0.03 | -6.85 -> -6.82 | 0.004 |
| ecocat2 | fnprior_kn | 89 (30) | -11.86 -> -11.54 | -7.33 -> -6.91 | -20.77 -> -20.66 | 0.31 | 0.42 | 0.11 | -4.40 -> -4.38 | 0.011 |
| ecocat2 | tree_ad3 | 89 (30) | -12.09 -> -12.09 | -5.33 -> -5.33 | -25.38 -> -25.39 | -0.00 | 0.00 | -0.01 | -10.29 -> -10.30 | 0.000 |
| mechanisms: enzyme | hpy3_depth | 1000 (68) | -6.28 -> -6.14 | -5.66 -> -5.48 | -14.79 -> -15.19 | 0.14 | 0.18 | -0.40 | -0.15 -> -0.24 | 0.004 |
| mechanisms: enzyme | fnprior_kn | 1000 (68) | -7.20 -> -6.39 | -6.63 -> -5.78 | -15.08 -> -14.80 | 0.81 | 0.85 | 0.28 | 1.04 -> 0.73 | 0.011 |
| mechanisms: enzyme | tree_ad3 | 1000 (68) | -5.88 -> -5.85 | -5.03 -> -5.01 | -17.44 -> -17.43 | 0.02 | 0.02 | 0.01 | -4.24 -> -4.24 | 0.000 |
| mechanisms: compartment | hpy3_depth | 947 (117) | -5.47 -> -5.44 | -4.68 -> -4.68 | -11.02 -> -10.85 | 0.02 | 0.00 | 0.17 | -1.52 -> -1.59 | 0.004 |
| mechanisms: compartment | fnprior_kn | 947 (117) | -7.10 -> -6.31 | -6.01 -> -5.28 | -14.85 -> -13.67 | 0.79 | 0.73 | 1.19 | 0.49 -> 0.32 | 0.011 |
| mechanisms: compartment | tree_ad3 | 947 (117) | -5.30 -> -5.30 | -4.60 -> -4.61 | -10.20 -> -10.21 | -0.00 | -0.00 | -0.01 | -2.52 -> -2.51 | 0.000 |
| mechanisms: temperature | hpy3_depth | 283 (201) | -18.71 -> -18.75 | -8.70 -> -8.78 | -22.79 -> -22.82 | -0.04 | -0.08 | -0.03 | -2.95 -> -2.99 | 0.004 |
| mechanisms: temperature | fnprior_kn | 283 (201) | -23.99 -> -24.04 | -13.10 -> -12.85 | -28.43 -> -28.60 | -0.05 | 0.26 | -0.17 | -0.82 -> -1.72 | 0.011 |
| mechanisms: temperature | tree_ad3 | 283 (201) | -27.07 -> -27.08 | -6.48 -> -6.49 | -35.47 -> -35.49 | -0.01 | -0.01 | -0.02 | -14.72 -> -14.74 | 0.000 |
| temporal 2010 | hpy3_depth | 22914 (2241) | -10.72 -> -10.70 | -8.50 -> -8.48 | -31.17 -> -31.23 | 0.02 | 0.02 | -0.06 | -5.97 -> -5.99 | 0.004 |
| temporal 2010 | fnprior_kn | 22914 (2241) | -13.03 -> -12.83 | -10.75 -> -10.54 | -34.06 -> -33.92 | 0.20 | 0.21 | 0.13 | -2.47 -> -2.72 | 0.011 |
| temporal 2010 | tree_ad3 | 22914 (2241) | -7.28 -> -7.29 | -5.25 -> -5.25 | -26.07 -> -26.08 | -0.00 | -0.00 | -0.01 | -15.09 -> -15.09 | 0.000 |
| temporal 2015 | hpy3_depth | 14821 (1017) | -11.24 -> -11.22 | -9.50 -> -9.48 | -34.78 -> -34.80 | 0.02 | 0.02 | -0.02 | -8.04 -> -8.01 | 0.004 |
| temporal 2015 | fnprior_kn | 14821 (1017) | -14.04 -> -13.82 | -12.20 -> -11.98 | -38.90 -> -38.73 | 0.22 | 0.23 | 0.16 | -4.11 -> -4.34 | 0.011 |
| temporal 2015 | tree_ad3 | 14821 (1017) | -7.18 -> -7.18 | -5.56 -> -5.56 | -29.15 -> -29.17 | -0.00 | -0.00 | -0.01 | -17.96 -> -17.96 | 0.000 |
| temporal 2020 | hpy3_depth | 6369 (264) | -11.45 -> -11.44 | -10.40 -> -10.39 | -35.63 -> -35.65 | 0.01 | 0.01 | -0.02 | -6.92 -> -6.88 | 0.004 |
| temporal 2020 | fnprior_kn | 6369 (264) | -14.48 -> -14.30 | -13.43 -> -13.26 | -38.75 -> -38.41 | 0.18 | 0.17 | 0.34 | -1.59 -> -1.61 | 0.011 |
| temporal 2020 | tree_ad3 | 6369 (264) | -6.99 -> -7.00 | -6.00 -> -6.00 | -30.03 -> -30.04 | -0.01 | -0.01 | -0.01 | -16.75 -> -16.75 | 0.000 |

pooled weighting:

| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | novel penalty base -> tilted | MC se |
|---|---|---|---|---|---|---|---|---|---|---|
| all hold-out sources | hpy3_depth | 537 (42) | -6.43 -> -6.23 | -5.20 -> -5.01 | -20.92 -> -20.64 | 0.20 | 0.20 | 0.28 | -7.60 -> -7.57 | 0.007 |
| all hold-out sources | fnprior_kn | 537 (42) | -7.39 -> -6.87 | -6.26 -> -5.72 | -20.68 -> -20.41 | 0.52 | 0.54 | 0.27 | -5.47 -> -5.81 | 0.014 |
| all hold-out sources | tree_ad3 | 537 (42) | -5.71 -> -5.58 | -4.37 -> -4.26 | -21.58 -> -21.14 | 0.13 | 0.11 | 0.43 | -10.85 -> -10.64 | 0.008 |
| rnls | hpy3_depth | 110 (12) | -7.89 -> -7.65 | -6.68 -> -6.45 | -17.80 -> -17.39 | 0.25 | 0.23 | 0.41 | -6.09 -> -5.81 | 0.007 |
| rnls | fnprior_kn | 110 (12) | -8.92 -> -8.39 | -7.85 -> -7.27 | -17.68 -> -17.46 | 0.54 | 0.58 | 0.22 | -4.66 -> -5.03 | 0.014 |
| rnls | tree_ad3 | 110 (12) | -6.96 -> -6.68 | -5.68 -> -5.45 | -17.39 -> -16.74 | 0.28 | 0.23 | 0.65 | -10.14 -> -9.64 | 0.008 |
| ratelaws | hpy3_depth | 338 (0) | -4.52 -> -4.34 | -4.52 -> -4.34 |  ->  | 0.19 | 0.19 |  |  | 0.007 |
| ratelaws | fnprior_kn | 338 (0) | -5.49 -> -4.95 | -5.49 -> -4.95 |  ->  | 0.53 | 0.53 |  |  | 0.014 |
| ratelaws | tree_ad3 | 338 (0) | -3.69 -> -3.63 | -3.69 -> -3.63 |  ->  | 0.06 | 0.06 |  |  | 0.008 |
| ecocat2 | hpy3_depth | 89 (30) | -11.86 -> -11.66 | -6.62 -> -6.43 | -22.17 -> -21.94 | 0.20 | 0.18 | 0.23 | -6.67 -> -6.61 | 0.007 |
| ecocat2 | fnprior_kn | 89 (30) | -12.71 -> -12.27 | -8.05 -> -7.52 | -21.88 -> -21.60 | 0.45 | 0.53 | 0.29 | -4.73 -> -4.57 | 0.014 |
| ecocat2 | tree_ad3 | 89 (30) | -11.87 -> -11.63 | -6.08 -> -5.90 | -23.25 -> -22.91 | 0.24 | 0.18 | 0.35 | -7.51 -> -7.46 | 0.008 |
| mechanisms: enzyme | hpy3_depth | 1000 (68) | -6.23 -> -6.48 | -5.55 -> -5.76 | -15.60 -> -16.41 | -0.25 | -0.21 | -0.82 | -0.33 -> -0.31 | 0.007 |
| mechanisms: enzyme | fnprior_kn | 1000 (68) | -7.20 -> -6.65 | -6.57 -> -5.96 | -15.96 -> -16.07 | 0.55 | 0.60 | -0.11 | -0.27 -> -0.65 | 0.014 |
| mechanisms: enzyme | tree_ad3 | 1000 (68) | -5.45 -> -5.72 | -4.73 -> -4.99 | -15.33 -> -15.84 | -0.28 | -0.26 | -0.51 | -2.70 -> -2.66 | 0.008 |
| mechanisms: compartment | hpy3_depth | 947 (117) | -5.89 -> -5.91 | -5.10 -> -5.12 | -11.46 -> -11.53 | -0.03 | -0.02 | -0.06 | -1.66 -> -1.61 | 0.007 |
| mechanisms: compartment | fnprior_kn | 947 (117) | -7.30 -> -6.75 | -6.17 -> -5.68 | -15.27 -> -14.36 | 0.55 | 0.49 | 0.91 | 0.67 -> 0.61 | 0.014 |
| mechanisms: compartment | tree_ad3 | 947 (117) | -5.74 -> -5.73 | -5.10 -> -5.08 | -10.27 -> -10.32 | 0.01 | 0.02 | -0.06 | -2.04 -> -1.87 | 0.008 |
| mechanisms: temperature | hpy3_depth | 283 (201) | -28.37 -> -28.46 | -13.85 -> -13.99 | -34.29 -> -34.36 | -0.09 | -0.14 | -0.07 | -3.34 -> -3.42 | 0.007 |
| mechanisms: temperature | fnprior_kn | 283 (201) | -30.56 -> -30.73 | -16.70 -> -16.68 | -36.21 -> -36.47 | -0.18 | 0.03 | -0.26 | -0.72 -> -1.49 | 0.014 |
| mechanisms: temperature | tree_ad3 | 283 (201) | -26.35 -> -26.37 | -10.73 -> -10.76 | -32.72 -> -32.74 | -0.02 | -0.03 | -0.02 | -8.22 -> -8.30 | 0.008 |
| temporal 2010 | hpy3_depth | 22914 (2241) | -9.45 -> -9.54 | -7.48 -> -7.59 | -27.62 -> -27.61 | -0.10 | -0.11 | 0.01 | -6.81 -> -6.52 | 0.007 |
| temporal 2010 | fnprior_kn | 22914 (2241) | -12.35 -> -12.31 | -10.19 -> -10.15 | -32.24 -> -32.18 | 0.04 | 0.04 | 0.05 | -2.83 -> -2.78 | 0.013 |
| temporal 2010 | tree_ad3 | 22914 (2241) | -6.70 -> -6.79 | -4.78 -> -4.90 | -24.34 -> -24.23 | -0.10 | -0.12 | 0.11 | -14.27 -> -13.95 | 0.008 |
| temporal 2015 | hpy3_depth | 14821 (1017) | -10.01 -> -10.13 | -8.43 -> -8.56 | -31.40 -> -31.36 | -0.12 | -0.13 | 0.03 | -8.31 -> -7.96 | 0.007 |
| temporal 2015 | fnprior_kn | 14821 (1017) | -13.23 -> -13.17 | -11.52 -> -11.46 | -36.49 -> -36.41 | 0.06 | 0.06 | 0.08 | -4.22 -> -4.13 | 0.013 |
| temporal 2015 | tree_ad3 | 14821 (1017) | -6.58 -> -6.70 | -5.03 -> -5.16 | -27.64 -> -27.52 | -0.12 | -0.14 | 0.12 | -17.41 -> -17.07 | 0.008 |
| temporal 2020 | hpy3_depth | 6369 (264) | -10.11 -> -10.25 | -9.16 -> -9.29 | -32.29 -> -32.34 | -0.13 | -0.13 | -0.05 | -7.50 -> -7.27 | 0.007 |
| temporal 2020 | fnprior_kn | 6369 (264) | -13.34 -> -13.25 | -12.37 -> -12.29 | -35.84 -> -35.55 | 0.09 | 0.08 | 0.28 | -2.91 -> -2.70 | 0.014 |
| temporal 2020 | tree_ad3 | 6369 (264) | -6.30 -> -6.41 | -5.35 -> -5.47 | -28.24 -> -28.25 | -0.11 | -0.12 | -0.01 | -16.22 -> -16.04 | 0.008 |

### Monte Carlo error of log Z

At the fitted beta: log Z^ from set B with its delta-method standard error, the effective sample size of the tilted weights, |log Z^_A - log Z^_B| (two independent estimates) and the fraction of samples outside the space. An error in log Z^ shifts every form of a run by the same amount: it moves mean scores but not rankings within a run, and it cancels in the look-alike test.

| prior | weighting | run | log Z^_B | se | ESS / N | abs(A - B) | outside |
|---|---|---|---|---|---|---|---|
| hpy3_depth | equal | mechholdout_equal | 0.214 | 0.004 | 4668 / 5000 | 0.002 | 0.000 |
| hpy3_depth | equal | temporal_2010_equal | 0.218 | 0.004 | 4651 / 5000 | 0.001 | 0.000 |
| hpy3_depth | equal | temporal_2015_equal | 0.215 | 0.004 | 4675 / 5000 | 0.002 | 0.000 |
| hpy3_depth | equal | temporal_2020_equal | 0.213 | 0.004 | 4659 / 5000 | 0.003 | 0.000 |
| hpy3_depth | pooled | mechholdout_pooled | -0.463 | 0.007 | 3961 / 5000 | 0.005 | 0.000 |
| hpy3_depth | pooled | temporal_2010_pooled | -0.473 | 0.007 | 4041 / 5000 | 0.015 | 0.000 |
| hpy3_depth | pooled | temporal_2015_pooled | -0.469 | 0.007 | 3970 / 5000 | 0.013 | 0.000 |
| hpy3_depth | pooled | temporal_2020_pooled | -0.464 | 0.007 | 3964 / 5000 | 0.002 | 0.000 |
| fnprior_kn | equal | mechholdout_equal | 1.054 | 0.011 | 3159 / 5000 | 0.030 | 0.000 |
| fnprior_kn | equal | temporal_2010_equal | 1.089 | 0.011 | 3098 / 5000 | 0.005 | 0.000 |
| fnprior_kn | equal | temporal_2015_equal | 1.068 | 0.011 | 3186 / 5000 | 0.000 | 0.000 |
| fnprior_kn | equal | temporal_2020_equal | 1.095 | 0.011 | 3135 / 5000 | 0.009 | 0.000 |
| fnprior_kn | pooled | mechholdout_pooled | 0.952 | 0.014 | 2573 / 5000 | 0.008 | 0.000 |
| fnprior_kn | pooled | temporal_2010_pooled | 1.077 | 0.013 | 2648 / 5000 | 0.012 | 0.000 |
| fnprior_kn | pooled | temporal_2015_pooled | 1.026 | 0.013 | 2669 / 5000 | 0.003 | 0.000 |
| fnprior_kn | pooled | temporal_2020_pooled | 0.981 | 0.014 | 2530 / 5000 | 0.032 | 0.000 |
| tree_ad3 | equal | mechholdout_equal | 0.015 | 0.000 | 4995 / 5000 | 0.001 | 0.000 |
| tree_ad3 | equal | temporal_2010_equal | 0.016 | 0.000 | 4995 / 5000 | 0.001 | 0.000 |
| tree_ad3 | equal | temporal_2015_equal | 0.016 | 0.000 | 4995 / 5000 | 0.001 | 0.000 |
| tree_ad3 | equal | temporal_2020_equal | 0.016 | 0.000 | 4995 / 5000 | 0.000 | 0.000 |
| tree_ad3 | pooled | mechholdout_pooled | -0.907 | 0.008 | 3840 / 5000 | 0.010 | 0.000 |
| tree_ad3 | pooled | temporal_2010_pooled | -0.922 | 0.008 | 3878 / 5000 | 0.022 | 0.000 |
| tree_ad3 | pooled | temporal_2015_pooled | -0.913 | 0.008 | 3896 / 5000 | 0.001 | 0.001 |
| tree_ad3 | pooled | temporal_2020_pooled | -0.917 | 0.008 | 3894 / 5000 | 0.013 | 0.000 |

### Look-alike test

Committed designs and evidence shards (lookalike.md); P_beta renormalised over each dataset's candidate set (Z cancels), with the full-LOSO beta of the same weighting. P(true): mean posterior probability of the truth over the candidate set; MAP: fraction of datasets where the truth is the posterior mode; log P(true): mean over datasets where the true-form fit succeeded.

#### Design A: at most 5 constants and 15 nodes (evidence: Actions run 46439398082)

equal weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.052 | 0.042 | 0.062 | 0.066 | 0.060 | 0.073 | -10.00 | -9.80 |
| hpy3_depth | 0.071 | 0.112 | 0.029 | 0.095 | 0.157 | 0.031 | -9.03 | -15.16 |
| hpy3_depth + phi | 0.072 | 0.113 | 0.030 | 0.097 | 0.157 | 0.035 | -9.07 | -15.24 |
| fnprior_kn | 0.072 | 0.115 | 0.026 | 0.080 | 0.137 | 0.021 | -10.15 | -13.57 |
| fnprior_kn + phi | 0.070 | 0.109 | 0.030 | 0.080 | 0.127 | 0.031 | -10.03 | -13.79 |
| tree_ad3 | 0.069 | 0.107 | 0.029 | 0.088 | 0.140 | 0.035 | -8.59 | -17.62 |
| tree_ad3 + phi | 0.070 | 0.108 | 0.029 | 0.088 | 0.140 | 0.035 | -8.58 | -17.63 |

pooled weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.052 | 0.042 | 0.062 | 0.066 | 0.060 | 0.073 | -10.00 | -9.80 |
| hpy3_depth | 0.067 | 0.110 | 0.022 | 0.078 | 0.133 | 0.021 | -9.70 | -15.03 |
| hpy3_depth + phi | 0.065 | 0.105 | 0.024 | 0.082 | 0.133 | 0.028 | -9.89 | -15.11 |
| fnprior_kn | 0.069 | 0.112 | 0.025 | 0.078 | 0.130 | 0.024 | -10.56 | -13.69 |
| fnprior_kn + phi | 0.064 | 0.098 | 0.029 | 0.078 | 0.123 | 0.031 | -10.70 | -13.87 |
| tree_ad3 | 0.068 | 0.111 | 0.022 | 0.087 | 0.140 | 0.031 | -9.35 | -16.23 |
| tree_ad3 + phi | 0.068 | 0.111 | 0.024 | 0.090 | 0.143 | 0.035 | -9.39 | -16.18 |

#### Design B: at most 7 constants and 25 nodes (evidence: Actions run 46439519095)

equal weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.025 | 0.027 | 0.023 | 0.038 | 0.043 | 0.034 | -11.11 | -19.59 |
| hpy3_depth | 0.050 | 0.105 | 0.018 | 0.061 | 0.127 | 0.022 | -9.96 | -27.36 |
| hpy3_depth + phi | 0.051 | 0.106 | 0.018 | 0.067 | 0.142 | 0.024 | -9.99 | -27.46 |
| fnprior_kn | 0.047 | 0.102 | 0.014 | 0.053 | 0.114 | 0.016 | -10.85 | -27.00 |
| fnprior_kn + phi | 0.051 | 0.111 | 0.016 | 0.061 | 0.130 | 0.020 | -10.59 | -26.86 |
| tree_ad3 | 0.046 | 0.095 | 0.017 | 0.061 | 0.127 | 0.022 | -9.80 | -29.73 |
| tree_ad3 + phi | 0.046 | 0.096 | 0.017 | 0.061 | 0.127 | 0.022 | -9.80 | -29.73 |

pooled weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.025 | 0.027 | 0.023 | 0.038 | 0.043 | 0.034 | -11.11 | -19.59 |
| hpy3_depth | 0.047 | 0.102 | 0.014 | 0.057 | 0.123 | 0.018 | -10.64 | -27.49 |
| hpy3_depth + phi | 0.048 | 0.102 | 0.017 | 0.056 | 0.117 | 0.020 | -10.72 | -27.72 |
| fnprior_kn | 0.045 | 0.103 | 0.011 | 0.048 | 0.114 | 0.009 | -11.06 | -27.09 |
| fnprior_kn + phi | 0.047 | 0.105 | 0.013 | 0.053 | 0.120 | 0.013 | -10.95 | -27.11 |
| tree_ad3 | 0.043 | 0.095 | 0.013 | 0.051 | 0.111 | 0.016 | -10.56 | -27.79 |
| tree_ad3 + phi | 0.045 | 0.096 | 0.016 | 0.055 | 0.111 | 0.022 | -10.51 | -27.90 |

## Checks

Base log P of the Actions retraining against the committed run scores (every support form of each run with a committed score file; same training list, weighting and seed as hpyv_score.py / fnprior_score.py). finite mismatch: forms finite in one and not the other.

| prior | weighting | runs compared | max abs difference (nats) | finite mismatch |
|---|---|---|---|---|
| hpy3_depth | equal | 16 | 0.000000 | 0 |
| hpy3_depth | pooled | 16 | 0.000000 | 0 |
| fnprior_kn | equal | 16 | 0.000000 | 0 |
| fnprior_kn | pooled | 16 | 0.000000 | 0 |
| tree_ad3 | equal | 16 | 0.000000 | 0 |
| tree_ad3 | pooled | 16 | 0.000000 | 0 |

phi of a support form is the same in every job except for 157 of 6445 forms, all containing sin, where up to 3 of the 64 constant draws differ in a limit property: sin at the probe x = 1e16 (arguments near 1e32) differs between runner CPUs. Each job's Z^ and scores use its own phi, so every fit is self-consistent.

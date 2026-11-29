# Property-tilted priors

Biological and ecological forms share semantic properties (positive, monotone, saturating, finite at x -> 0, ...) more than syntax. The tilted prior over coded trees (hsr.propprior)

    P_beta(T) = P_tree(T) exp(beta . phi(T)) / Z(beta),    Z(beta) = E_{P_tree}[exp(beta . phi(T))]

with phi(T) in [0, 1]^d is proper for every beta (exp(-|beta|_1) <= Z <= exp(|beta|_1); beta = 0 is P_tree). Base priors P_tree: hpy3_depth, fnprior_kn, tree_ad3, each retrained on GitHub Actions on exactly the training forms, weighting and seed of the committed runs (see Checks). Z is estimated by Monte Carlo from forward samples of P_tree at the run's test source: two independent sets of 5000 samples per run, A for fitting beta and B for every reported score, so beta is not tuned to the Monte Carlo noise in the reported log Z. Samples outside the one-variable space (fnprior's second variable) or over 200 nodes count with phi = 0. Scores are raw log P per model-form pair in nats, as in holdout.md. Built by `snakemake --use-conda --cores 1 propprior` from the Actions artifacts (run 46198190567).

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
| hold-out seen pairs | 0.98 | 0.98 | 0.96 | 0.94 | 0.04 | 0.26 | 0.98 | 0.29 | 0.52 | 0.88 |
| hold-out novel pairs | 0.77 | 0.77 | 0.63 | 0.66 | 0.09 | 0.12 | 0.78 | 0.06 | 0.32 | 0.51 |
| mech_enzyme pairs | 1.00 | 1.00 | 1.00 | 0.83 | 0.17 | 0.48 | 0.99 | 0.57 | 0.96 | 0.99 |
| mech_compartment pairs | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0.02 | 0.00 | 0.00 |
| mech_temperature pairs | 0.92 | 0.92 | 0.80 | 0.79 | 0.13 | 0.28 | 0.00 | 0.00 | 0.74 | 1.00 |
| temporal 2010 seen pairs | 0.98 | 0.98 | 0.92 | 0.85 | 0.12 | 0.12 | 0.98 | 0.35 | 0.40 | 0.73 |
| temporal 2010 novel pairs | 0.84 | 0.85 | 0.75 | 0.63 | 0.18 | 0.05 | 0.95 | 0.10 | 0.41 | 0.59 |
| temporal 2015 seen pairs | 0.97 | 0.97 | 0.90 | 0.83 | 0.13 | 0.09 | 0.98 | 0.32 | 0.38 | 0.68 |
| temporal 2015 novel pairs | 0.79 | 0.79 | 0.72 | 0.61 | 0.16 | 0.07 | 0.92 | 0.09 | 0.45 | 0.59 |
| temporal 2020 seen pairs | 0.96 | 0.96 | 0.89 | 0.81 | 0.14 | 0.08 | 0.98 | 0.27 | 0.40 | 0.67 |
| temporal 2020 novel pairs | 0.90 | 0.90 | 0.85 | 0.70 | 0.18 | 0.03 | 0.97 | 0.04 | 0.36 | 0.50 |
| hpy3_depth samples | 0.93 | 0.93 | 0.87 | 0.82 | 0.10 | 0.09 | 0.96 | 0.35 | 0.34 | 0.73 |
| fnprior_kn samples | 0.90 | 0.92 | 0.86 | 0.83 | 0.06 | 0.05 | 0.95 | 0.37 | 0.25 | 0.80 |
| tree_ad3 samples | 0.95 | 0.95 | 0.89 | 0.88 | 0.07 | 0.14 | 0.96 | 0.37 | 0.36 | 0.75 |

| set | varies_s | finite_s | positive_s | monotone_s | unimodal_s | saturating_s | lim0_s | zero0_s | liminf_s | polygrowth_s |
|---|---|---|---|---|---|---|---|---|---|---|
| training pairs | 0.71 | 0.71 | 0.24 | 0.65 | 0.06 | 0.10 | 0.81 | 0.31 | 0.49 | 0.83 |
| hold-out seen pairs | 0.69 | 0.69 | 0.21 | 0.67 | 0.02 | 0.13 | 0.87 | 0.28 | 0.62 | 0.91 |
| hold-out novel pairs | 0.53 | 0.53 | 0.17 | 0.43 | 0.08 | 0.08 | 0.59 | 0.09 | 0.40 | 0.57 |
| mech_enzyme pairs | 0.52 | 0.52 | 0.18 | 0.41 | 0.10 | 0.25 | 0.97 | 0.63 | 0.98 | 1.00 |
| mech_compartment pairs | 1.00 | 1.00 | 0.35 | 0.92 | 0.07 | 0.04 | 0.99 | 0.02 | 0.35 | 0.36 |
| mech_temperature pairs | 0.67 | 0.67 | 0.21 | 0.61 | 0.06 | 0.28 | 0.38 | 0.38 | 0.74 | 1.00 |
| temporal 2010 seen pairs | 0.75 | 0.75 | 0.28 | 0.66 | 0.08 | 0.09 | 0.91 | 0.30 | 0.50 | 0.82 |
| temporal 2010 novel pairs | 0.44 | 0.44 | 0.14 | 0.30 | 0.12 | 0.02 | 0.73 | 0.08 | 0.38 | 0.53 |
| temporal 2015 seen pairs | 0.74 | 0.74 | 0.28 | 0.64 | 0.09 | 0.08 | 0.91 | 0.27 | 0.49 | 0.79 |
| temporal 2015 novel pairs | 0.42 | 0.42 | 0.12 | 0.28 | 0.12 | 0.02 | 0.73 | 0.07 | 0.38 | 0.50 |
| temporal 2020 seen pairs | 0.71 | 0.71 | 0.27 | 0.60 | 0.09 | 0.07 | 0.89 | 0.23 | 0.49 | 0.76 |
| temporal 2020 novel pairs | 0.53 | 0.53 | 0.16 | 0.37 | 0.14 | 0.02 | 0.82 | 0.04 | 0.39 | 0.52 |
| hpy3_depth samples | 0.71 | 0.71 | 0.24 | 0.64 | 0.06 | 0.07 | 0.80 | 0.31 | 0.46 | 0.82 |
| fnprior_kn samples | 0.74 | 0.76 | 0.29 | 0.70 | 0.03 | 0.04 | 0.82 | 0.34 | 0.34 | 0.86 |
| tree_ad3 samples | 0.72 | 0.72 | 0.24 | 0.66 | 0.05 | 0.10 | 0.81 | 0.32 | 0.49 | 0.83 |

## Model positive (10 properties)

### Fitted beta (LOSO)

beta maximises the mean over the 12 left-out sources of the mean log P_beta per pair (Z^ from set A), minus 0.001 |beta|^2. ± : jackknife standard error over sources (beta refitted with each source left out). Positive beta_k raises forms with property k. Correlated properties (e.g. varies and finite) share weight, so single coefficients are less stable than their sum.

equal weighting:

| prior | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | 0.19 ± 0.16 | -0.67 ± 0.20 | 0.02 ± 0.21 | 0.59 ± 0.22 | 0.06 ± 0.24 | 0.57 ± 0.36 | 0.10 ± 0.21 | -0.09 ± 0.27 | -0.04 ± 0.26 | 0.13 ± 0.44 |
| fnprior_kn | 1.01 ± 0.14 | -0.89 ± 0.25 | -0.11 ± 0.25 | 1.04 ± 0.19 | 0.94 ± 0.21 | 0.81 ± 0.36 | 0.36 ± 0.22 | 0.18 ± 0.28 | 0.78 ± 0.26 | -1.09 ± 0.41 |
| tree_ad3 | -0.00 ± 0.18 | 0.00 ± 0.18 | -0.01 ± 0.22 | -0.01 ± 0.24 | -0.02 ± 0.26 | 0.04 ± 0.37 | 0.00 ± 0.19 | 0.04 ± 0.27 | 0.01 ± 0.27 | -0.03 ± 0.47 |

pooled weighting:

| prior | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | -0.03 ± 0.15 | -1.05 ± 0.20 | 0.36 ± 0.22 | 0.76 ± 0.23 | -0.07 ± 0.22 | 0.45 ± 0.41 | -0.22 ± 0.21 | -0.49 ± 0.28 | -0.46 ± 0.24 | 0.29 ± 0.43 |
| fnprior_kn | 1.12 ± 0.15 | -1.56 ± 0.27 | 0.17 ± 0.21 | 1.03 ± 0.19 | 0.94 ± 0.17 | 1.07 ± 0.43 | 0.13 ± 0.22 | -0.19 ± 0.30 | 0.14 ± 0.25 | -0.43 ± 0.40 |
| tree_ad3 | -0.59 ± 0.19 | -0.82 ± 0.20 | -0.01 ± 0.28 | 0.58 ± 0.27 | -0.26 ± 0.25 | -0.02 ± 0.42 | -0.40 ± 0.21 | -0.23 ± 0.28 | -0.33 ± 0.26 | 0.15 ± 0.45 |

### Leave-one-source-out

Honest LOSO: each left-out source scored with beta fitted on the other 11 sources and its own Z^ (set B); mean over sources of the mean log P per pair. Gain seen / novel: mean over sources with such pairs of (tilted - base) on that subset. In-sample: the fitting objective at the full beta minus at beta = 0 (set A, ridge included).

| prior | weighting | base | tilted (honest) | gain | gain seen | gain novel | in-sample gain |
|---|---|---|---|---|---|---|---|
| hpy3_depth | equal | -9.25 | -9.31 | -0.06 | -0.03 | -0.18 | 0.03 |
| hpy3_depth | pooled | -9.39 | -9.42 | -0.03 | -0.01 | -0.07 | 0.05 |
| fnprior_kn | equal | -9.66 | -9.59 | 0.07 | 0.09 | 0.00 | 0.15 |
| fnprior_kn | pooled | -10.14 | -10.12 | 0.02 | 0.05 | -0.05 | 0.10 |
| tree_ad3 | equal | -8.51 | -8.60 | -0.09 | -0.08 | -0.08 | 0.00 |
| tree_ad3 | pooled | -8.36 | -8.40 | -0.04 | -0.05 | 0.01 | 0.05 |

Per source (equal weighting; base -> tilted (gain seen / gain novel)):

| source | pairs | novel | hpy3_depth | fnprior_kn | tree_ad3 |
|---|---|---|---|---|---|
| biomodels | 3526 | 149 | -6.14 -> -6.12 (0.03 / -0.12) | -6.84 -> -6.83 (0.01 / -0.02) | -4.50 -> -4.54 (-0.04 / -0.03) |
| sabiork | 7976 | 122 | -3.92 -> -3.91 (0.01 / -0.14) | -4.80 -> -4.37 (0.43 / 0.05) | -3.39 -> -3.66 (-0.27 / -0.01) |
| cellml | 4570 | 641 | -8.22 -> -8.25 (-0.02 / -0.13) | -8.72 -> -8.71 (-0.01 / 0.07) | -7.29 -> -7.33 (-0.04 / -0.03) |
| curvelib | 38 | 9 | -8.45 -> -8.59 (-0.11 / -0.21) | -9.26 -> -9.08 (0.34 / -0.34) | -8.52 -> -8.60 (-0.08 / -0.10) |
| biocat | 54 | 4 | -6.02 -> -6.08 (-0.05 / -0.22) | -7.52 -> -7.15 (0.36 / 0.54) | -5.51 -> -5.57 (-0.05 / -0.12) |
| biomodels_nc | 2480 | 332 | -9.10 -> -9.06 (0.06 / -0.07) | -9.85 -> -9.79 (0.08 / -0.06) | -7.92 -> -7.96 (-0.04 / -0.03) |
| thermal | 82 | 54 | -20.64 -> -20.84 (-0.09 / -0.27) | -18.44 -> -18.57 (-0.01 / -0.19) | -19.96 -> -20.08 (-0.07 / -0.16) |
| ecocurves | 99 | 31 | -10.03 -> -10.17 (-0.10 / -0.22) | -10.57 -> -10.50 (0.11 / 0.01) | -10.58 -> -10.68 (-0.08 / -0.12) |
| modeldb | 19849 | 8224 | -18.06 -> -18.21 (-0.08 / -0.26) | -18.18 -> -18.03 (0.08 / 0.24) | -16.47 -> -16.55 (-0.04 / -0.11) |
| nlmixr2lib | 225 | 22 | -5.59 -> -5.58 (0.03 / -0.14) | -5.64 -> -5.75 (-0.13 / 0.03) | -5.58 -> -5.65 (-0.08 / -0.02) |
| allodb | 80 | 13 | -6.14 -> -6.28 (-0.13 / -0.20) | -6.47 -> -6.72 (-0.26 / -0.18) | -6.86 -> -7.00 (-0.14 / -0.13) |
| jws | 3007 | 126 | -8.64 -> -8.60 (0.05 / -0.14) | -9.68 -> -9.58 (0.11 / -0.11) | -5.50 -> -5.54 (-0.04 / -0.06) |

### Hold-out sources, mechanism-derived forms and temporal hold-out

Mean raw log P per model-form pair (finite pairs), base -> tilted with the full-LOSO beta; gain = tilted - base = beta . (mean phi of the pairs) - log Z^(beta), whose only Monte Carlo error is that of log Z^ (MC se, set B). Novel penalty: OLS coefficient of the novel indicator at fixed node count.

equal weighting:

| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | novel penalty base -> tilted | MC se |
|---|---|---|---|---|---|---|---|---|---|---|
| all hold-out sources | hpy3_depth | 543 (52) | -7.04 -> -6.92 | -5.19 -> -5.05 | -24.52 -> -24.57 | 0.12 | 0.14 | -0.05 | -9.44 -> -9.59 | 0.004 |
| all hold-out sources | fnprior_kn | 543 (52) | -7.91 -> -7.65 | -6.29 -> -6.01 | -23.14 -> -23.09 | 0.26 | 0.28 | 0.05 | -6.72 -> -7.03 | 0.008 |
| all hold-out sources | tree_ad3 | 543 (52) | -6.31 -> -6.31 | -4.23 -> -4.23 | -25.96 -> -25.97 | -0.00 | -0.00 | -0.00 | -15.48 -> -15.48 | 0.000 |
| rnls | hpy3_depth | 110 (14) | -7.29 -> -7.25 | -5.67 -> -5.63 | -18.33 -> -18.38 | 0.04 | 0.05 | -0.05 | -9.01 -> -9.10 | 0.004 |
| rnls | fnprior_kn | 110 (14) | -8.63 -> -8.41 | -7.17 -> -6.91 | -18.67 -> -18.68 | 0.22 | 0.25 | -0.01 | -6.40 -> -6.78 | 0.008 |
| rnls | tree_ad3 | 110 (14) | -6.89 -> -6.90 | -4.90 -> -4.90 | -20.55 -> -20.56 | -0.00 | -0.00 | -0.00 | -14.39 -> -14.39 | 0.000 |
| ratelaws | hpy3_depth | 344 (3) | -5.06 -> -4.88 | -4.95 -> -4.78 | -17.46 -> -17.04 | 0.18 | 0.18 | 0.42 | -2.38 -> -2.12 | 0.004 |
| ratelaws | fnprior_kn | 344 (3) | -5.99 -> -5.69 | -5.88 -> -5.59 | -17.90 -> -17.08 | 0.30 | 0.29 | 0.83 | -0.00 -> 0.23 | 0.008 |
| ratelaws | tree_ad3 | 344 (3) | -4.03 -> -4.03 | -3.87 -> -3.87 | -21.33 -> -21.32 | -0.00 | -0.00 | 0.01 | -13.06 -> -13.05 | 0.000 |
| ecocat2 | hpy3_depth | 89 (35) | -14.38 -> -14.40 | -5.82 -> -5.78 | -27.60 -> -27.70 | -0.02 | 0.03 | -0.10 | -4.34 -> -4.39 | 0.004 |
| ecocat2 | fnprior_kn | 89 (35) | -14.42 -> -14.28 | -7.33 -> -7.09 | -25.37 -> -25.37 | 0.14 | 0.24 | -0.00 | -2.87 -> -2.92 | 0.008 |
| ecocat2 | tree_ad3 | 89 (35) | -14.40 -> -14.40 | -5.24 -> -5.25 | -28.53 -> -28.53 | -0.00 | -0.00 | -0.00 | -9.46 -> -9.46 | 0.000 |
| mechanisms: enzyme | hpy3_depth | 1000 (68) | -6.16 -> -5.99 | -5.53 -> -5.33 | -14.75 -> -15.04 | 0.17 | 0.20 | -0.28 | -1.01 -> -0.98 | 0.004 |
| mechanisms: enzyme | fnprior_kn | 1000 (68) | -7.47 -> -6.74 | -6.86 -> -6.10 | -15.86 -> -15.58 | 0.73 | 0.76 | 0.28 | 0.58 -> 0.60 | 0.008 |
| mechanisms: enzyme | tree_ad3 | 1000 (68) | -5.97 -> -5.95 | -5.06 -> -5.04 | -18.46 -> -18.47 | 0.02 | 0.02 | -0.00 | -5.23 -> -5.23 | 0.000 |
| mechanisms: compartment | hpy3_depth | 947 (129) | -5.62 -> -5.67 | -4.72 -> -4.78 | -11.28 -> -11.34 | -0.06 | -0.06 | -0.06 | -1.83 -> -1.85 | 0.004 |
| mechanisms: compartment | fnprior_kn | 947 (129) | -7.10 -> -6.50 | -5.94 -> -5.34 | -14.49 -> -13.88 | 0.60 | 0.60 | 0.61 | -0.10 -> -0.07 | 0.008 |
| mechanisms: compartment | tree_ad3 | 947 (129) | -5.45 -> -5.45 | -4.62 -> -4.62 | -10.71 -> -10.71 | -0.00 | -0.00 | 0.00 | -3.71 -> -3.70 | 0.000 |
| mechanisms: temperature | hpy3_depth | 283 (201) | -19.88 -> -19.86 | -8.99 -> -9.01 | -24.33 -> -24.29 | 0.03 | -0.02 | 0.04 | -2.84 -> -2.91 | 0.004 |
| mechanisms: temperature | fnprior_kn | 283 (201) | -24.96 -> -25.10 | -13.70 -> -13.71 | -29.56 -> -29.75 | -0.14 | -0.01 | -0.19 | -0.75 -> -1.45 | 0.008 |
| mechanisms: temperature | tree_ad3 | 283 (201) | -27.55 -> -27.56 | -6.49 -> -6.50 | -36.14 -> -36.16 | -0.02 | -0.02 | -0.02 | -15.23 -> -15.24 | 0.000 |
| temporal 2010 | hpy3_depth | 23279 (2515) | -12.27 -> -12.31 | -9.52 -> -9.55 | -34.93 -> -35.07 | -0.04 | -0.03 | -0.14 | -5.99 -> -5.99 | 0.004 |
| temporal 2010 | fnprior_kn | 23279 (2515) | -14.65 -> -14.45 | -11.84 -> -11.62 | -37.91 -> -37.82 | 0.20 | 0.21 | 0.08 | -1.58 -> -1.86 | 0.009 |
| temporal 2010 | tree_ad3 | 23279 (2515) | -8.05 -> -8.06 | -5.40 -> -5.40 | -29.97 -> -29.98 | -0.00 | -0.00 | -0.01 | -17.37 -> -17.37 | 0.000 |
| temporal 2015 | hpy3_depth | 15050 (1170) | -12.99 -> -13.05 | -10.89 -> -10.94 | -37.93 -> -38.04 | -0.06 | -0.05 | -0.11 | -6.63 -> -6.58 | 0.004 |
| temporal 2015 | fnprior_kn | 15050 (1170) | -15.74 -> -15.53 | -13.53 -> -13.32 | -41.91 -> -41.83 | 0.21 | 0.22 | 0.08 | -2.59 -> -2.85 | 0.009 |
| temporal 2015 | tree_ad3 | 15050 (1170) | -7.82 -> -7.83 | -5.73 -> -5.73 | -32.69 -> -32.70 | -0.00 | -0.00 | -0.01 | -20.56 -> -20.56 | 0.000 |
| temporal 2020 | hpy3_depth | 6515 (309) | -13.54 -> -13.61 | -12.32 -> -12.39 | -38.04 -> -38.17 | -0.07 | -0.06 | -0.13 | -6.53 -> -6.52 | 0.004 |
| temporal 2020 | fnprior_kn | 6515 (309) | -16.60 -> -16.40 | -15.37 -> -15.17 | -41.31 -> -41.11 | 0.20 | 0.20 | 0.19 | -1.85 -> -1.97 | 0.009 |
| temporal 2020 | tree_ad3 | 6515 (309) | -7.33 -> -7.34 | -6.19 -> -6.20 | -30.30 -> -30.31 | -0.01 | -0.01 | -0.01 | -18.84 -> -18.84 | 0.000 |

pooled weighting:

| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | novel penalty base -> tilted | MC se |
|---|---|---|---|---|---|---|---|---|---|---|
| all hold-out sources | hpy3_depth | 543 (52) | -7.40 -> -7.25 | -5.67 -> -5.51 | -23.77 -> -23.64 | 0.15 | 0.15 | 0.12 | -7.98 -> -7.98 | 0.004 |
| all hold-out sources | fnprior_kn | 543 (52) | -8.26 -> -8.01 | -6.61 -> -6.34 | -23.80 -> -23.75 | 0.24 | 0.27 | 0.05 | -7.03 -> -7.31 | 0.007 |
| all hold-out sources | tree_ad3 | 543 (52) | -6.38 -> -6.33 | -4.53 -> -4.51 | -23.79 -> -23.50 | 0.04 | 0.02 | 0.29 | -12.89 -> -12.60 | 0.005 |
| rnls | hpy3_depth | 110 (14) | -8.40 -> -8.25 | -6.68 -> -6.54 | -20.17 -> -19.99 | 0.14 | 0.14 | 0.18 | -7.39 -> -7.30 | 0.004 |
| rnls | fnprior_kn | 110 (14) | -9.29 -> -9.13 | -7.72 -> -7.53 | -20.07 -> -20.07 | 0.16 | 0.19 | -0.00 | -6.51 -> -6.79 | 0.007 |
| rnls | tree_ad3 | 110 (14) | -7.40 -> -7.25 | -5.70 -> -5.59 | -19.06 -> -18.63 | 0.15 | 0.11 | 0.43 | -11.21 -> -10.82 | 0.005 |
| ratelaws | hpy3_depth | 344 (3) | -5.30 -> -5.14 | -5.19 -> -5.03 | -17.84 -> -17.51 | 0.16 | 0.16 | 0.33 | -1.36 -> -1.09 | 0.004 |
| ratelaws | fnprior_kn | 344 (3) | -6.17 -> -5.87 | -6.07 -> -5.77 | -17.25 -> -16.46 | 0.30 | 0.30 | 0.80 | 0.98 -> 1.25 | 0.007 |
| ratelaws | tree_ad3 | 344 (3) | -4.09 -> -4.11 | -3.96 -> -3.98 | -18.65 -> -18.70 | -0.02 | -0.02 | -0.05 | -10.09 -> -9.93 | 0.005 |
| ecocat2 | hpy3_depth | 89 (35) | -14.27 -> -14.16 | -6.86 -> -6.73 | -25.71 -> -25.63 | 0.11 | 0.12 | 0.08 | -3.35 -> -3.46 | 0.004 |
| ecocat2 | fnprior_kn | 89 (35) | -15.03 -> -14.92 | -8.02 -> -7.84 | -25.85 -> -25.85 | 0.11 | 0.18 | 0.00 | -3.09 -> -3.14 | 0.007 |
| ecocat2 | tree_ad3 | 89 (35) | -13.96 -> -13.79 | -6.07 -> -5.96 | -26.13 -> -25.86 | 0.17 | 0.10 | 0.27 | -6.62 -> -6.69 | 0.005 |
| mechanisms: enzyme | hpy3_depth | 1000 (68) | -6.09 -> -6.25 | -5.38 -> -5.49 | -15.90 -> -16.54 | -0.15 | -0.12 | -0.64 | -1.75 -> -1.71 | 0.004 |
| mechanisms: enzyme | fnprior_kn | 1000 (68) | -7.55 -> -7.09 | -6.88 -> -6.38 | -16.74 -> -16.78 | 0.47 | 0.50 | -0.04 | 0.04 -> -0.02 | 0.007 |
| mechanisms: enzyme | tree_ad3 | 1000 (68) | -5.54 -> -5.85 | -4.75 -> -5.04 | -16.36 -> -16.95 | -0.30 | -0.28 | -0.59 | -3.67 -> -3.58 | 0.005 |
| mechanisms: compartment | hpy3_depth | 947 (129) | -6.04 -> -5.86 | -5.14 -> -4.95 | -11.77 -> -11.61 | 0.18 | 0.19 | 0.16 | -2.08 -> -2.17 | 0.004 |
| mechanisms: compartment | fnprior_kn | 947 (129) | -7.39 -> -7.02 | -6.18 -> -5.82 | -15.03 -> -14.67 | 0.36 | 0.37 | 0.35 | 0.41 -> 0.38 | 0.007 |
| mechanisms: compartment | tree_ad3 | 947 (129) | -5.81 -> -5.69 | -5.03 -> -4.91 | -10.76 -> -10.65 | 0.12 | 0.13 | 0.11 | -3.49 -> -3.53 | 0.005 |
| mechanisms: temperature | hpy3_depth | 283 (201) | -28.72 -> -28.38 | -14.28 -> -14.05 | -34.61 -> -34.23 | 0.34 | 0.22 | 0.39 | -2.79 -> -2.56 | 0.004 |
| mechanisms: temperature | fnprior_kn | 283 (201) | -30.41 -> -30.29 | -16.49 -> -16.41 | -36.09 -> -35.95 | 0.12 | 0.08 | 0.14 | -0.89 -> -1.17 | 0.007 |
| mechanisms: temperature | tree_ad3 | 283 (201) | -27.25 -> -26.86 | -10.79 -> -10.47 | -33.97 -> -33.54 | 0.40 | 0.33 | 0.42 | -8.91 -> -8.67 | 0.005 |
| temporal 2010 | hpy3_depth | 23279 (2515) | -10.98 -> -11.01 | -8.47 -> -8.50 | -31.70 -> -31.75 | -0.03 | -0.02 | -0.05 | -6.86 -> -6.81 | 0.004 |
| temporal 2010 | fnprior_kn | 23279 (2515) | -13.91 -> -13.89 | -11.25 -> -11.21 | -35.92 -> -36.00 | 0.02 | 0.03 | -0.08 | -2.21 -> -2.37 | 0.008 |
| temporal 2010 | tree_ad3 | 23279 (2515) | -7.42 -> -7.43 | -4.90 -> -4.92 | -28.22 -> -28.14 | -0.01 | -0.02 | 0.08 | -16.60 -> -16.48 | 0.004 |
| temporal 2015 | hpy3_depth | 15050 (1170) | -11.67 -> -11.70 | -9.72 -> -9.76 | -34.74 -> -34.76 | -0.03 | -0.03 | -0.02 | -7.35 -> -7.26 | 0.004 |
| temporal 2015 | fnprior_kn | 15050 (1170) | -14.87 -> -14.81 | -12.81 -> -12.73 | -39.38 -> -39.40 | 0.06 | 0.07 | -0.02 | -3.01 -> -3.14 | 0.007 |
| temporal 2015 | tree_ad3 | 15050 (1170) | -7.17 -> -7.18 | -5.16 -> -5.18 | -31.01 -> -30.87 | -0.01 | -0.02 | 0.14 | -19.89 -> -19.73 | 0.004 |
| temporal 2020 | hpy3_depth | 6515 (309) | -12.10 -> -12.13 | -10.97 -> -11.00 | -34.79 -> -34.80 | -0.03 | -0.03 | -0.02 | -7.11 -> -7.04 | 0.004 |
| temporal 2020 | fnprior_kn | 6515 (309) | -15.44 -> -15.36 | -14.29 -> -14.20 | -38.71 -> -38.63 | 0.08 | 0.08 | 0.08 | -2.84 -> -2.89 | 0.007 |
| temporal 2020 | tree_ad3 | 6515 (309) | -6.61 -> -6.63 | -5.52 -> -5.54 | -28.58 -> -28.55 | -0.02 | -0.02 | 0.03 | -18.16 -> -18.11 | 0.005 |

### Monte Carlo error of log Z

At the fitted beta: log Z^ from set B with its delta-method standard error, the effective sample size of the tilted weights, |log Z^_A - log Z^_B| (two independent estimates) and the fraction of samples outside the space. An error in log Z^ shifts every form of a run by the same amount: it moves mean scores but not rankings within a run, and it cancels in the look-alike test.

| prior | weighting | run | log Z^_B | se | ESS / N | abs(A - B) | outside |
|---|---|---|---|---|---|---|---|
| hpy3_depth | equal | mechholdout_equal | 0.287 | 0.004 | 4707 / 5000 | 0.006 | 0.000 |
| hpy3_depth | equal | temporal_2010_equal | 0.304 | 0.004 | 4687 / 5000 | 0.007 | 0.000 |
| hpy3_depth | equal | temporal_2015_equal | 0.301 | 0.004 | 4702 / 5000 | 0.012 | 0.000 |
| hpy3_depth | equal | temporal_2020_equal | 0.301 | 0.004 | 4685 / 5000 | 0.005 | 0.000 |
| hpy3_depth | pooled | mechholdout_pooled | -0.369 | 0.004 | 4556 / 5000 | 0.004 | 0.000 |
| hpy3_depth | pooled | temporal_2010_pooled | -0.368 | 0.004 | 4584 / 5000 | 0.005 | 0.000 |
| hpy3_depth | pooled | temporal_2015_pooled | -0.368 | 0.004 | 4572 / 5000 | 0.004 | 0.000 |
| hpy3_depth | pooled | temporal_2020_pooled | -0.368 | 0.004 | 4567 / 5000 | 0.000 | 0.000 |
| fnprior_kn | equal | mechholdout_equal | 0.819 | 0.008 | 3682 / 5000 | 0.010 | 0.000 |
| fnprior_kn | equal | temporal_2010_equal | 0.831 | 0.009 | 3601 / 5000 | 0.009 | 0.000 |
| fnprior_kn | equal | temporal_2015_equal | 0.828 | 0.009 | 3627 / 5000 | 0.017 | 0.000 |
| fnprior_kn | equal | temporal_2020_equal | 0.836 | 0.009 | 3626 / 5000 | 0.007 | 0.000 |
| fnprior_kn | pooled | mechholdout_pooled | 0.520 | 0.007 | 4047 / 5000 | 0.003 | 0.001 |
| fnprior_kn | pooled | temporal_2010_pooled | 0.609 | 0.008 | 3892 / 5000 | 0.020 | 0.000 |
| fnprior_kn | pooled | temporal_2015_pooled | 0.558 | 0.007 | 3998 / 5000 | 0.008 | 0.000 |
| fnprior_kn | pooled | temporal_2020_pooled | 0.541 | 0.007 | 4006 / 5000 | 0.014 | 0.000 |
| tree_ad3 | equal | mechholdout_equal | -0.012 | 0.000 | 4997 / 5000 | 0.000 | 0.000 |
| tree_ad3 | equal | temporal_2010_equal | -0.012 | 0.000 | 4997 / 5000 | 0.000 | 0.000 |
| tree_ad3 | equal | temporal_2015_equal | -0.012 | 0.000 | 4997 / 5000 | 0.001 | 0.000 |
| tree_ad3 | equal | temporal_2020_equal | -0.011 | 0.000 | 4996 / 5000 | 0.001 | 0.000 |
| tree_ad3 | pooled | mechholdout_pooled | -1.375 | 0.005 | 4499 / 5000 | 0.012 | 0.000 |
| tree_ad3 | pooled | temporal_2010_pooled | -1.406 | 0.004 | 4543 / 5000 | 0.003 | 0.000 |
| tree_ad3 | pooled | temporal_2015_pooled | -1.401 | 0.004 | 4575 / 5000 | 0.002 | 0.000 |
| tree_ad3 | pooled | temporal_2020_pooled | -1.390 | 0.005 | 4519 / 5000 | 0.003 | 0.001 |

### Look-alike test

Committed designs and evidence shards (lookalike.md); P_beta renormalised over each dataset's candidate set (Z cancels), with the full-LOSO beta of the same weighting. P(true): mean posterior probability of the truth over the candidate set; MAP: fraction of datasets where the truth is the posterior mode; log P(true): mean over datasets where the true-form fit succeeded.

#### Design A: at most 5 constants and 15 nodes (evidence: Actions run 45719012957)

equal weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.045 | 0.031 | 0.058 | 0.056 | 0.038 | 0.073 | -21.91 | -10.06 |
| hpy3_depth | 0.080 | 0.134 | 0.029 | 0.097 | 0.167 | 0.030 | -20.41 | -16.56 |
| hpy3_depth + phi | 0.081 | 0.135 | 0.029 | 0.090 | 0.153 | 0.030 | -20.43 | -16.63 |
| fnprior_kn | 0.080 | 0.131 | 0.030 | 0.085 | 0.146 | 0.027 | -21.30 | -15.27 |
| fnprior_kn + phi | 0.081 | 0.136 | 0.028 | 0.088 | 0.153 | 0.027 | -21.14 | -15.35 |
| tree_ad3 | 0.074 | 0.127 | 0.024 | 0.085 | 0.149 | 0.023 | -20.24 | -19.89 |
| tree_ad3 + phi | 0.074 | 0.126 | 0.024 | 0.085 | 0.149 | 0.023 | -20.24 | -19.90 |

pooled weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.045 | 0.031 | 0.058 | 0.056 | 0.038 | 0.073 | -21.91 | -10.06 |
| hpy3_depth | 0.072 | 0.121 | 0.024 | 0.083 | 0.142 | 0.027 | -21.18 | -16.33 |
| hpy3_depth + phi | 0.076 | 0.129 | 0.024 | 0.088 | 0.153 | 0.027 | -21.12 | -16.27 |
| fnprior_kn | 0.077 | 0.128 | 0.028 | 0.083 | 0.135 | 0.033 | -21.64 | -15.40 |
| fnprior_kn + phi | 0.080 | 0.134 | 0.028 | 0.090 | 0.149 | 0.033 | -21.56 | -15.49 |
| tree_ad3 | 0.068 | 0.118 | 0.021 | 0.083 | 0.139 | 0.030 | -20.83 | -18.07 |
| tree_ad3 + phi | 0.071 | 0.122 | 0.021 | 0.082 | 0.142 | 0.023 | -20.76 | -17.77 |

#### Design B: at most 7 constants and 25 nodes (evidence: Actions run 45902288688)

equal weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.025 | 0.041 | 0.017 | 0.035 | 0.058 | 0.023 | -14.01 | -17.78 |
| hpy3_depth | 0.064 | 0.167 | 0.007 | 0.074 | 0.192 | 0.009 | -12.30 | -26.96 |
| hpy3_depth + phi | 0.066 | 0.171 | 0.007 | 0.078 | 0.202 | 0.009 | -12.32 | -27.05 |
| fnprior_kn | 0.061 | 0.160 | 0.007 | 0.074 | 0.196 | 0.007 | -13.35 | -26.56 |
| fnprior_kn + phi | 0.067 | 0.176 | 0.007 | 0.076 | 0.202 | 0.007 | -13.11 | -26.47 |
| tree_ad3 | 0.063 | 0.161 | 0.009 | 0.076 | 0.199 | 0.009 | -12.32 | -29.77 |
| tree_ad3 + phi | 0.063 | 0.162 | 0.009 | 0.076 | 0.199 | 0.009 | -12.32 | -29.78 |

pooled weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.025 | 0.041 | 0.017 | 0.035 | 0.058 | 0.023 | -14.01 | -17.78 |
| hpy3_depth | 0.058 | 0.156 | 0.004 | 0.068 | 0.186 | 0.004 | -13.22 | -27.38 |
| hpy3_depth + phi | 0.058 | 0.155 | 0.004 | 0.065 | 0.176 | 0.004 | -13.28 | -27.39 |
| fnprior_kn | 0.058 | 0.155 | 0.005 | 0.065 | 0.176 | 0.004 | -13.76 | -26.84 |
| fnprior_kn + phi | 0.062 | 0.164 | 0.005 | 0.066 | 0.179 | 0.004 | -13.65 | -26.81 |
| tree_ad3 | 0.058 | 0.155 | 0.005 | 0.070 | 0.186 | 0.005 | -13.02 | -27.81 |
| tree_ad3 + phi | 0.058 | 0.155 | 0.005 | 0.067 | 0.179 | 0.005 | -13.04 | -27.74 |

## Model signed (20 properties)

### Fitted beta (LOSO)

beta maximises the mean over the 12 left-out sources of the mean log P_beta per pair (Z^ from set A), minus 0.001 |beta|^2. ± : jackknife standard error over sources (beta refitted with each source left out). Positive beta_k raises forms with property k. Correlated properties (e.g. varies and finite) share weight, so single coefficients are less stable than their sum.

equal weighting:

| prior | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | 0.15 ± 0.18 | -0.69 ± 0.17 | 0.05 ± 0.21 | 0.58 ± 0.23 | -0.06 ± 0.28 | 0.47 ± 0.40 | -0.13 ± 0.44 | 0.37 ± 0.52 | -0.35 ± 0.29 | 0.57 ± 0.35 |
| fnprior_kn | 0.52 ± 0.20 | -0.84 ± 0.21 | 0.50 ± 0.34 | 0.96 ± 0.22 | 0.55 ± 0.23 | -0.15 ± 0.38 | 0.56 ± 0.49 | 0.63 ± 0.48 | 0.02 ± 0.28 | -0.02 ± 0.31 |
| tree_ad3 | 0.00 ± 0.18 | 0.01 ± 0.17 | -0.02 ± 0.24 | -0.01 ± 0.22 | -0.02 ± 0.34 | 0.03 ± 0.35 | 0.04 ± 0.46 | -0.02 ± 0.45 | -0.01 ± 0.48 | -0.03 ± 0.51 |

| prior | varies_s | finite_s | positive_s | monotone_s | unimodal_s | saturating_s | lim0_s | zero0_s | liminf_s | polygrowth_s |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | 0.21 ± 0.22 | -0.27 ± 0.25 | 0.33 ± 0.80 | -0.07 ± 0.38 | 0.85 ± 0.44 | 0.61 ± 1.07 | 0.29 ± 0.60 | -0.66 ± 0.61 | 0.22 ± 0.48 | -0.43 ± 0.46 |
| fnprior_kn | 1.15 ± 0.22 | 0.37 ± 0.23 | -3.21 ± 0.83 | -0.14 ± 0.34 | 1.75 ± 0.31 | 2.78 ± 0.99 | -0.29 ± 0.61 | -0.50 ± 0.55 | 0.85 ± 0.44 | -1.37 ± 0.42 |
| tree_ad3 | -0.01 ± 0.21 | -0.02 ± 0.23 | 0.08 ± 0.75 | 0.00 ± 0.38 | 0.01 ± 0.38 | 0.04 ± 0.95 | -0.04 ± 0.56 | 0.05 ± 0.58 | 0.01 ± 0.63 | 0.02 ± 0.45 |

pooled weighting:

| prior | varies | finite | positive | monotone | unimodal | saturating | lim0 | zero0 | liminf | polygrowth |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | -0.08 ± 0.17 | -1.14 ± 0.21 | 0.42 ± 0.27 | 1.03 ± 0.28 | -0.07 ± 0.32 | 0.28 ± 0.53 | 0.93 ± 0.46 | -0.40 ± 0.57 | -0.64 ± 0.24 | 0.53 ± 0.32 |
| fnprior_kn | 0.40 ± 0.21 | -1.37 ± 0.22 | 0.85 ± 0.29 | 1.15 ± 0.26 | 0.56 ± 0.23 | 0.05 ± 0.41 | 1.89 ± 0.53 | 0.30 ± 0.56 | -0.43 ± 0.29 | 0.45 ± 0.25 |
| tree_ad3 | -0.51 ± 0.17 | -0.63 ± 0.17 | -0.10 ± 0.34 | 0.70 ± 0.30 | -0.42 ± 0.41 | -0.08 ± 0.45 | 1.00 ± 0.46 | -0.59 ± 0.55 | -0.46 ± 0.33 | -0.05 ± 0.47 |

| prior | varies_s | finite_s | positive_s | monotone_s | unimodal_s | saturating_s | lim0_s | zero0_s | liminf_s | polygrowth_s |
|---|---|---|---|---|---|---|---|---|---|---|
| hpy3_depth | 0.04 ± 0.25 | -0.45 ± 0.29 | -0.86 ± 0.71 | 0.61 ± 0.39 | 0.85 ± 0.49 | 0.51 ± 1.33 | -1.45 ± 0.58 | -0.05 ± 0.67 | 0.31 ± 0.43 | -0.32 ± 0.45 |
| fnprior_kn | 1.24 ± 0.22 | 0.32 ± 0.24 | -3.81 ± 0.74 | 0.29 ± 0.29 | 1.91 ± 0.37 | 3.10 ± 0.98 | -2.20 ± 0.67 | -0.40 ± 0.60 | 0.88 ± 0.44 | -1.35 ± 0.43 |
| tree_ad3 | 0.12 ± 0.31 | -0.34 ± 0.32 | -1.08 ± 0.66 | 0.52 ± 0.44 | 0.52 ± 0.60 | -0.13 ± 1.12 | -1.66 ± 0.56 | 0.52 ± 0.66 | 0.48 ± 0.46 | 0.24 ± 0.47 |

### Leave-one-source-out

Honest LOSO: each left-out source scored with beta fitted on the other 11 sources and its own Z^ (set B); mean over sources of the mean log P per pair. Gain seen / novel: mean over sources with such pairs of (tilted - base) on that subset. In-sample: the fitting objective at the full beta minus at beta = 0 (set A, ridge included).

| prior | weighting | base | tilted (honest) | gain | gain seen | gain novel | in-sample gain |
|---|---|---|---|---|---|---|---|
| hpy3_depth | equal | -9.25 | -9.36 | -0.11 | -0.08 | -0.20 | 0.04 |
| hpy3_depth | pooled | -9.39 | -9.41 | -0.02 | -0.02 | 0.10 | 0.12 |
| fnprior_kn | equal | -9.66 | -9.51 | 0.16 | 0.19 | 0.18 | 0.27 |
| fnprior_kn | pooled | -10.14 | -9.86 | 0.28 | 0.30 | 0.43 | 0.38 |
| tree_ad3 | equal | -8.51 | -8.66 | -0.15 | -0.13 | -0.15 | 0.00 |
| tree_ad3 | pooled | -8.36 | -8.38 | -0.03 | -0.04 | 0.14 | 0.12 |

### Hold-out sources, mechanism-derived forms and temporal hold-out

Mean raw log P per model-form pair (finite pairs), base -> tilted with the full-LOSO beta; gain = tilted - base = beta . (mean phi of the pairs) - log Z^(beta), whose only Monte Carlo error is that of log Z^ (MC se, set B). Novel penalty: OLS coefficient of the novel indicator at fixed node count.

equal weighting:

| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | novel penalty base -> tilted | MC se |
|---|---|---|---|---|---|---|---|---|---|---|
| all hold-out sources | hpy3_depth | 543 (52) | -7.04 -> -6.93 | -5.19 -> -5.07 | -24.52 -> -24.55 | 0.11 | 0.12 | -0.03 | -9.44 -> -9.58 | 0.004 |
| all hold-out sources | fnprior_kn | 543 (52) | -7.91 -> -7.51 | -6.29 -> -5.87 | -23.14 -> -22.94 | 0.40 | 0.42 | 0.20 | -6.72 -> -7.03 | 0.011 |
| all hold-out sources | tree_ad3 | 543 (52) | -6.31 -> -6.31 | -4.23 -> -4.23 | -25.96 -> -25.97 | -0.00 | -0.00 | -0.00 | -15.48 -> -15.48 | 0.000 |
| rnls | hpy3_depth | 110 (14) | -7.29 -> -7.24 | -5.67 -> -5.61 | -18.33 -> -18.41 | 0.04 | 0.06 | -0.08 | -9.01 -> -9.17 | 0.004 |
| rnls | fnprior_kn | 110 (14) | -8.63 -> -8.21 | -7.17 -> -6.69 | -18.67 -> -18.65 | 0.42 | 0.48 | 0.02 | -6.40 -> -6.96 | 0.011 |
| rnls | tree_ad3 | 110 (14) | -6.89 -> -6.89 | -4.90 -> -4.90 | -20.55 -> -20.55 | -0.00 | -0.00 | -0.00 | -14.39 -> -14.39 | 0.000 |
| ratelaws | hpy3_depth | 344 (3) | -5.06 -> -4.91 | -4.95 -> -4.81 | -17.46 -> -17.07 | 0.15 | 0.15 | 0.38 | -2.38 -> -2.16 | 0.004 |
| ratelaws | fnprior_kn | 344 (3) | -5.99 -> -5.59 | -5.88 -> -5.49 | -17.90 -> -17.21 | 0.39 | 0.39 | 0.69 | -0.00 -> -0.10 | 0.011 |
| ratelaws | tree_ad3 | 344 (3) | -4.03 -> -4.03 | -3.87 -> -3.88 | -21.33 -> -21.34 | -0.00 | -0.00 | -0.01 | -13.06 -> -13.07 | 0.000 |
| ecocat2 | hpy3_depth | 89 (35) | -14.38 -> -14.36 | -5.82 -> -5.75 | -27.60 -> -27.65 | 0.02 | 0.06 | -0.05 | -4.34 -> -4.39 | 0.004 |
| ecocat2 | fnprior_kn | 89 (35) | -14.42 -> -14.03 | -7.33 -> -6.83 | -25.37 -> -25.14 | 0.39 | 0.49 | 0.23 | -2.87 -> -2.87 | 0.011 |
| ecocat2 | tree_ad3 | 89 (35) | -14.40 -> -14.40 | -5.24 -> -5.25 | -28.53 -> -28.53 | -0.00 | -0.00 | -0.01 | -9.46 -> -9.46 | 0.000 |
| mechanisms: enzyme | hpy3_depth | 1000 (68) | -6.16 -> -6.00 | -5.53 -> -5.33 | -14.75 -> -15.14 | 0.16 | 0.20 | -0.38 | -1.01 -> -1.09 | 0.004 |
| mechanisms: enzyme | fnprior_kn | 1000 (68) | -7.47 -> -6.57 | -6.86 -> -5.92 | -15.86 -> -15.50 | 0.90 | 0.94 | 0.36 | 0.58 -> 0.28 | 0.011 |
| mechanisms: enzyme | tree_ad3 | 1000 (68) | -5.97 -> -5.95 | -5.06 -> -5.04 | -18.46 -> -18.46 | 0.02 | 0.02 | 0.01 | -5.23 -> -5.23 | 0.000 |
| mechanisms: compartment | hpy3_depth | 947 (129) | -5.62 -> -5.63 | -4.72 -> -4.75 | -11.28 -> -11.16 | -0.01 | -0.03 | 0.11 | -1.83 -> -1.84 | 0.004 |
| mechanisms: compartment | fnprior_kn | 947 (129) | -7.10 -> -6.29 | -5.94 -> -5.21 | -14.49 -> -13.18 | 0.81 | 0.73 | 1.31 | -0.10 -> -0.06 | 0.011 |
| mechanisms: compartment | tree_ad3 | 947 (129) | -5.45 -> -5.46 | -4.62 -> -4.63 | -10.71 -> -10.73 | -0.01 | -0.01 | -0.02 | -3.71 -> -3.70 | 0.000 |
| mechanisms: temperature | hpy3_depth | 283 (201) | -19.88 -> -19.90 | -8.99 -> -9.04 | -24.33 -> -24.33 | -0.01 | -0.05 | 0.00 | -2.84 -> -2.89 | 0.004 |
| mechanisms: temperature | fnprior_kn | 283 (201) | -24.96 -> -24.90 | -13.70 -> -13.29 | -29.56 -> -29.64 | 0.06 | 0.41 | -0.08 | -0.75 -> -1.71 | 0.011 |
| mechanisms: temperature | tree_ad3 | 283 (201) | -27.55 -> -27.55 | -6.49 -> -6.48 | -36.14 -> -36.15 | -0.00 | 0.00 | -0.00 | -15.23 -> -15.24 | 0.000 |
| temporal 2010 | hpy3_depth | 23279 (2515) | -12.27 -> -12.26 | -9.52 -> -9.51 | -34.93 -> -35.00 | 0.01 | 0.02 | -0.07 | -5.99 -> -6.01 | 0.004 |
| temporal 2010 | fnprior_kn | 23279 (2515) | -14.65 -> -14.42 | -11.84 -> -11.60 | -37.91 -> -37.67 | 0.24 | 0.24 | 0.24 | -1.58 -> -1.80 | 0.012 |
| temporal 2010 | tree_ad3 | 23279 (2515) | -8.05 -> -8.06 | -5.40 -> -5.40 | -29.97 -> -29.98 | -0.01 | -0.00 | -0.02 | -17.37 -> -17.37 | 0.000 |
| temporal 2015 | hpy3_depth | 15050 (1170) | -12.99 -> -12.99 | -10.89 -> -10.88 | -37.93 -> -37.97 | 0.00 | 0.01 | -0.04 | -6.63 -> -6.61 | 0.004 |
| temporal 2015 | fnprior_kn | 15050 (1170) | -15.74 -> -15.48 | -13.53 -> -13.27 | -41.91 -> -41.65 | 0.26 | 0.26 | 0.27 | -2.59 -> -2.77 | 0.012 |
| temporal 2015 | tree_ad3 | 15050 (1170) | -7.82 -> -7.83 | -5.73 -> -5.73 | -32.69 -> -32.71 | -0.01 | -0.01 | -0.02 | -20.56 -> -20.56 | 0.000 |
| temporal 2020 | hpy3_depth | 6515 (309) | -13.54 -> -13.55 | -12.32 -> -12.33 | -38.04 -> -38.09 | -0.01 | -0.01 | -0.05 | -6.53 -> -6.52 | 0.004 |
| temporal 2020 | fnprior_kn | 6515 (309) | -16.60 -> -16.36 | -15.37 -> -15.14 | -41.31 -> -40.88 | 0.24 | 0.23 | 0.42 | -1.85 -> -1.84 | 0.012 |
| temporal 2020 | tree_ad3 | 6515 (309) | -7.33 -> -7.34 | -6.19 -> -6.20 | -30.30 -> -30.32 | -0.01 | -0.01 | -0.02 | -18.84 -> -18.84 | 0.000 |

pooled weighting:

| test set | prior | pairs (novel) | all | seen | novel | gain all | gain seen | gain novel | novel penalty base -> tilted | MC se |
|---|---|---|---|---|---|---|---|---|---|---|
| all hold-out sources | hpy3_depth | 543 (52) | -7.40 -> -7.20 | -5.67 -> -5.47 | -23.77 -> -23.51 | 0.20 | 0.19 | 0.26 | -7.98 -> -8.02 | 0.007 |
| all hold-out sources | fnprior_kn | 543 (52) | -8.26 -> -7.74 | -6.61 -> -6.08 | -23.80 -> -23.41 | 0.51 | 0.53 | 0.38 | -7.03 -> -7.31 | 0.014 |
| all hold-out sources | tree_ad3 | 543 (52) | -6.38 -> -6.25 | -4.53 -> -4.44 | -23.79 -> -23.42 | 0.12 | 0.09 | 0.38 | -12.89 -> -12.67 | 0.008 |
| rnls | hpy3_depth | 110 (14) | -8.40 -> -8.19 | -6.68 -> -6.48 | -20.17 -> -19.91 | 0.21 | 0.20 | 0.26 | -7.39 -> -7.29 | 0.007 |
| rnls | fnprior_kn | 110 (14) | -9.29 -> -8.78 | -7.72 -> -7.15 | -20.07 -> -19.91 | 0.52 | 0.57 | 0.15 | -6.51 -> -6.95 | 0.014 |
| rnls | tree_ad3 | 110 (14) | -7.40 -> -7.15 | -5.70 -> -5.49 | -19.06 -> -18.51 | 0.25 | 0.21 | 0.55 | -11.21 -> -10.81 | 0.008 |
| ratelaws | hpy3_depth | 344 (3) | -5.30 -> -5.11 | -5.19 -> -5.00 | -17.84 -> -17.60 | 0.19 | 0.19 | 0.25 | -1.36 -> -1.58 | 0.007 |
| ratelaws | fnprior_kn | 344 (3) | -6.17 -> -5.67 | -6.07 -> -5.57 | -17.25 -> -16.66 | 0.50 | 0.50 | 0.59 | 0.98 -> 0.47 | 0.014 |
| ratelaws | tree_ad3 | 344 (3) | -4.09 -> -4.04 | -3.96 -> -3.91 | -18.65 -> -18.68 | 0.05 | 0.05 | -0.03 | -10.09 -> -10.30 | 0.008 |
| ecocat2 | hpy3_depth | 89 (35) | -14.27 -> -14.05 | -6.86 -> -6.66 | -25.71 -> -25.45 | 0.22 | 0.20 | 0.26 | -3.35 -> -3.34 | 0.007 |
| ecocat2 | fnprior_kn | 89 (35) | -15.03 -> -14.49 | -8.02 -> -7.42 | -25.85 -> -25.39 | 0.54 | 0.59 | 0.46 | -3.09 -> -2.95 | 0.014 |
| ecocat2 | tree_ad3 | 89 (35) | -13.96 -> -13.70 | -6.07 -> -5.87 | -26.13 -> -25.78 | 0.25 | 0.19 | 0.35 | -6.62 -> -6.60 | 0.008 |
| mechanisms: enzyme | hpy3_depth | 1000 (68) | -6.09 -> -6.29 | -5.38 -> -5.54 | -15.90 -> -16.62 | -0.20 | -0.16 | -0.72 | -1.75 -> -1.76 | 0.007 |
| mechanisms: enzyme | fnprior_kn | 1000 (68) | -7.55 -> -6.93 | -6.88 -> -6.21 | -16.74 -> -16.79 | 0.63 | 0.68 | -0.05 | 0.04 -> -0.31 | 0.014 |
| mechanisms: enzyme | tree_ad3 | 1000 (68) | -5.54 -> -5.81 | -4.75 -> -5.00 | -16.36 -> -16.81 | -0.26 | -0.25 | -0.46 | -3.67 -> -3.63 | 0.008 |
| mechanisms: compartment | hpy3_depth | 947 (129) | -6.04 -> -6.03 | -5.14 -> -5.14 | -11.77 -> -11.67 | 0.01 | -0.01 | 0.10 | -2.08 -> -2.03 | 0.007 |
| mechanisms: compartment | fnprior_kn | 947 (129) | -7.39 -> -6.83 | -6.18 -> -5.71 | -15.03 -> -13.94 | 0.56 | 0.47 | 1.09 | 0.41 -> 0.56 | 0.014 |
| mechanisms: compartment | tree_ad3 | 947 (129) | -5.81 -> -5.85 | -5.03 -> -5.07 | -10.76 -> -10.82 | -0.04 | -0.04 | -0.06 | -3.49 -> -3.29 | 0.008 |
| mechanisms: temperature | hpy3_depth | 283 (201) | -28.72 -> -28.75 | -14.28 -> -14.40 | -34.61 -> -34.61 | -0.03 | -0.12 | 0.01 | -2.79 -> -2.78 | 0.007 |
| mechanisms: temperature | fnprior_kn | 283 (201) | -30.41 -> -30.56 | -16.49 -> -16.37 | -36.09 -> -36.34 | -0.15 | 0.12 | -0.26 | -0.89 -> -1.75 | 0.014 |
| mechanisms: temperature | tree_ad3 | 283 (201) | -27.25 -> -27.22 | -10.79 -> -10.81 | -33.97 -> -33.91 | 0.03 | -0.01 | 0.05 | -8.91 -> -8.95 | 0.008 |
| temporal 2010 | hpy3_depth | 23279 (2515) | -10.98 -> -11.07 | -8.47 -> -8.58 | -31.70 -> -31.61 | -0.09 | -0.11 | 0.08 | -6.86 -> -6.55 | 0.007 |
| temporal 2010 | fnprior_kn | 23279 (2515) | -13.91 -> -13.85 | -11.25 -> -11.21 | -35.92 -> -35.73 | 0.06 | 0.04 | 0.19 | -2.21 -> -2.06 | 0.014 |
| temporal 2010 | tree_ad3 | 23279 (2515) | -7.42 -> -7.51 | -4.90 -> -5.02 | -28.22 -> -28.10 | -0.09 | -0.12 | 0.12 | -16.60 -> -16.28 | 0.007 |
| temporal 2015 | hpy3_depth | 15050 (1170) | -11.67 -> -11.78 | -9.72 -> -9.85 | -34.74 -> -34.66 | -0.12 | -0.13 | 0.08 | -7.35 -> -7.01 | 0.007 |
| temporal 2015 | fnprior_kn | 15050 (1170) | -14.87 -> -14.79 | -12.81 -> -12.74 | -39.38 -> -39.17 | 0.08 | 0.07 | 0.21 | -3.01 -> -2.83 | 0.014 |
| temporal 2015 | tree_ad3 | 15050 (1170) | -7.17 -> -7.28 | -5.16 -> -5.29 | -31.01 -> -30.90 | -0.11 | -0.13 | 0.12 | -19.89 -> -19.57 | 0.007 |
| temporal 2020 | hpy3_depth | 6515 (309) | -12.10 -> -12.21 | -10.97 -> -11.08 | -34.79 -> -34.76 | -0.11 | -0.11 | 0.03 | -7.11 -> -6.90 | 0.007 |
| temporal 2020 | fnprior_kn | 6515 (309) | -15.44 -> -15.33 | -14.29 -> -14.18 | -38.71 -> -38.35 | 0.12 | 0.10 | 0.36 | -2.84 -> -2.62 | 0.014 |
| temporal 2020 | tree_ad3 | 6515 (309) | -6.61 -> -6.72 | -5.52 -> -5.64 | -28.58 -> -28.57 | -0.11 | -0.12 | 0.01 | -18.16 -> -17.99 | 0.007 |

### Monte Carlo error of log Z

At the fitted beta: log Z^ from set B with its delta-method standard error, the effective sample size of the tilted weights, |log Z^_A - log Z^_B| (two independent estimates) and the fraction of samples outside the space. An error in log Z^ shifts every form of a run by the same amount: it moves mean scores but not rankings within a run, and it cancels in the look-alike test.

| prior | weighting | run | log Z^_B | se | ESS / N | abs(A - B) | outside |
|---|---|---|---|---|---|---|---|
| hpy3_depth | equal | mechholdout_equal | 0.244 | 0.004 | 4654 / 5000 | 0.008 | 0.000 |
| hpy3_depth | equal | temporal_2010_equal | 0.256 | 0.004 | 4635 / 5000 | 0.004 | 0.000 |
| hpy3_depth | equal | temporal_2015_equal | 0.255 | 0.004 | 4650 / 5000 | 0.011 | 0.000 |
| hpy3_depth | equal | temporal_2020_equal | 0.254 | 0.004 | 4633 / 5000 | 0.002 | 0.000 |
| hpy3_depth | pooled | mechholdout_pooled | -0.369 | 0.007 | 4026 / 5000 | 0.005 | 0.000 |
| hpy3_depth | pooled | temporal_2010_pooled | -0.370 | 0.007 | 4100 / 5000 | 0.013 | 0.000 |
| hpy3_depth | pooled | temporal_2015_pooled | -0.362 | 0.007 | 4028 / 5000 | 0.002 | 0.000 |
| hpy3_depth | pooled | temporal_2020_pooled | -0.368 | 0.007 | 4048 / 5000 | 0.000 | 0.000 |
| fnprior_kn | equal | mechholdout_equal | 0.911 | 0.011 | 3051 / 5000 | 0.020 | 0.000 |
| fnprior_kn | equal | temporal_2010_equal | 0.951 | 0.012 | 2933 / 5000 | 0.013 | 0.000 |
| fnprior_kn | equal | temporal_2015_equal | 0.934 | 0.012 | 2953 / 5000 | 0.002 | 0.000 |
| fnprior_kn | equal | temporal_2020_equal | 0.942 | 0.012 | 2951 / 5000 | 0.004 | 0.000 |
| fnprior_kn | pooled | mechholdout_pooled | 0.752 | 0.014 | 2542 / 5000 | 0.004 | 0.001 |
| fnprior_kn | pooled | temporal_2010_pooled | 0.886 | 0.014 | 2589 / 5000 | 0.017 | 0.000 |
| fnprior_kn | pooled | temporal_2015_pooled | 0.841 | 0.014 | 2540 / 5000 | 0.001 | 0.000 |
| fnprior_kn | pooled | temporal_2020_pooled | 0.785 | 0.014 | 2552 / 5000 | 0.020 | 0.000 |
| tree_ad3 | equal | mechholdout_equal | 0.011 | 0.000 | 4996 / 5000 | 0.000 | 0.000 |
| tree_ad3 | equal | temporal_2010_equal | 0.012 | 0.000 | 4996 / 5000 | 0.000 | 0.000 |
| tree_ad3 | equal | temporal_2015_equal | 0.012 | 0.000 | 4996 / 5000 | 0.001 | 0.000 |
| tree_ad3 | equal | temporal_2020_equal | 0.013 | 0.000 | 4995 / 5000 | 0.001 | 0.000 |
| tree_ad3 | pooled | mechholdout_pooled | -0.974 | 0.008 | 3836 / 5000 | 0.025 | 0.000 |
| tree_ad3 | pooled | temporal_2010_pooled | -1.001 | 0.007 | 3941 / 5000 | 0.006 | 0.000 |
| tree_ad3 | pooled | temporal_2015_pooled | -0.996 | 0.007 | 3947 / 5000 | 0.011 | 0.000 |
| tree_ad3 | pooled | temporal_2020_pooled | -0.995 | 0.007 | 3940 / 5000 | 0.003 | 0.001 |

### Look-alike test

Committed designs and evidence shards (lookalike.md); P_beta renormalised over each dataset's candidate set (Z cancels), with the full-LOSO beta of the same weighting. P(true): mean posterior probability of the truth over the candidate set; MAP: fraction of datasets where the truth is the posterior mode; log P(true): mean over datasets where the true-form fit succeeded.

#### Design A: at most 5 constants and 15 nodes (evidence: Actions run 45719012957)

equal weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.045 | 0.031 | 0.058 | 0.056 | 0.038 | 0.073 | -21.91 | -10.06 |
| hpy3_depth | 0.080 | 0.134 | 0.029 | 0.097 | 0.167 | 0.030 | -20.41 | -16.56 |
| hpy3_depth + phi | 0.080 | 0.134 | 0.029 | 0.090 | 0.153 | 0.030 | -20.43 | -16.59 |
| fnprior_kn | 0.080 | 0.131 | 0.030 | 0.085 | 0.146 | 0.027 | -21.30 | -15.27 |
| fnprior_kn + phi | 0.081 | 0.137 | 0.028 | 0.094 | 0.163 | 0.027 | -21.02 | -15.40 |
| tree_ad3 | 0.074 | 0.127 | 0.024 | 0.085 | 0.149 | 0.023 | -20.24 | -19.89 |
| tree_ad3 + phi | 0.074 | 0.127 | 0.024 | 0.085 | 0.149 | 0.023 | -20.24 | -19.90 |

pooled weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.045 | 0.031 | 0.058 | 0.056 | 0.038 | 0.073 | -21.91 | -10.06 |
| hpy3_depth | 0.072 | 0.121 | 0.024 | 0.083 | 0.142 | 0.027 | -21.18 | -16.33 |
| hpy3_depth + phi | 0.075 | 0.127 | 0.024 | 0.092 | 0.160 | 0.027 | -21.16 | -16.28 |
| fnprior_kn | 0.077 | 0.128 | 0.028 | 0.083 | 0.135 | 0.033 | -21.64 | -15.40 |
| fnprior_kn + phi | 0.078 | 0.131 | 0.028 | 0.087 | 0.146 | 0.030 | -21.46 | -15.55 |
| tree_ad3 | 0.068 | 0.118 | 0.021 | 0.083 | 0.139 | 0.030 | -20.83 | -18.07 |
| tree_ad3 + phi | 0.071 | 0.122 | 0.021 | 0.085 | 0.149 | 0.023 | -20.79 | -17.85 |

#### Design B: at most 7 constants and 25 nodes (evidence: Actions run 45902288688)

equal weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.025 | 0.041 | 0.017 | 0.035 | 0.058 | 0.023 | -14.01 | -17.78 |
| hpy3_depth | 0.064 | 0.167 | 0.007 | 0.074 | 0.192 | 0.009 | -12.30 | -26.96 |
| hpy3_depth + phi | 0.065 | 0.170 | 0.008 | 0.081 | 0.208 | 0.011 | -12.31 | -27.05 |
| fnprior_kn | 0.061 | 0.160 | 0.007 | 0.074 | 0.196 | 0.007 | -13.35 | -26.56 |
| fnprior_kn + phi | 0.066 | 0.169 | 0.008 | 0.078 | 0.199 | 0.011 | -13.06 | -26.38 |
| tree_ad3 | 0.063 | 0.161 | 0.009 | 0.076 | 0.199 | 0.009 | -12.32 | -29.77 |
| tree_ad3 + phi | 0.063 | 0.162 | 0.009 | 0.076 | 0.199 | 0.009 | -12.32 | -29.78 |

pooled weighting:

| prior | P(true) all | seen | novel | MAP all | seen | novel | log P(true) seen | novel |
|---|---|---|---|---|---|---|---|---|
| flat | 0.025 | 0.041 | 0.017 | 0.035 | 0.058 | 0.023 | -14.01 | -17.78 |
| hpy3_depth | 0.058 | 0.156 | 0.004 | 0.068 | 0.186 | 0.004 | -13.22 | -27.38 |
| hpy3_depth + phi | 0.056 | 0.150 | 0.004 | 0.065 | 0.176 | 0.004 | -13.36 | -27.42 |
| fnprior_kn | 0.058 | 0.155 | 0.005 | 0.065 | 0.176 | 0.004 | -13.76 | -26.84 |
| fnprior_kn + phi | 0.059 | 0.153 | 0.007 | 0.070 | 0.183 | 0.007 | -13.68 | -26.74 |
| tree_ad3 | 0.058 | 0.155 | 0.005 | 0.070 | 0.186 | 0.005 | -13.02 | -27.81 |
| tree_ad3 + phi | 0.057 | 0.150 | 0.005 | 0.070 | 0.186 | 0.005 | -13.12 | -27.81 |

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

phi of a support form is the same in every job except for 158 of 6717 forms, all containing sin, where up to 3 of the 64 constant draws differ in a limit property: sin at the probe x = 1e16 (arguments near 1e32) differs between runner CPUs. Each job's Z^ and scores use its own phi, so every fit is self-consistent.

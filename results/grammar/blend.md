# Blended priors

P_w(f) = sum_k w_k P_k(f) over tree priors, computed per form as logsumexp_k(log w_k + log P_k(f)) (hsr.blend). Every tree prior is proper over the one shared space of coded trees (docs/prior_models.tex), so every blend is proper. For two components P_w = w P_A + (1 - w) P_B and w is the weight of the first.

Selection uses the leave-one-source-out runs only: for each source weighting, w maximises the mean over the 12 left-out sources of the mean raw log P_w per model-form pair of that source (each source counts equally), with the priors trained under that weighting. Two components: grid over w in [0, 1] (spacing 0.005, plus spacing 0.05 in logit(w) out to |logit w| = 12); three or more: EM (the objective is concave in w, so both reach the global maximum; the EM fit of every pair agrees to within the grid spacing with its grid choice, see blend.json `loso_em_check`). Jackknife: w re-chosen with each LOSO source left out of the objective in turn. The chosen w is then applied, untouched, to the hold-out sources (holdout.md) and the temporal hold-out (temporal.md), with the priors trained under the same weighting. "all tree priors": EM mixture of every tree prior. Built by `snakemake --cores 1 blend`.

## Weights chosen on LOSO

LOSO columns: mean over left-out sources of mean raw log P per pair (the selection objective).

| blend | weighting | chosen w | jackknife w range | LOSO first component | LOSO second component | LOSO blend | gain over best component |
|---|---|---|---|---|---|---|---|
| tree_ad3 + hpy3_depth | equal | 0.730 | 0.705 - 0.775 | -7.69 | -8.34 | -7.43 | 0.26 |
| tree_ad3 + hpy3_depth | pooled | 0.795 | 0.770 - 0.839 | -7.61 | -8.44 | -7.52 | 0.10 |
| tree_ad3 + hpy2 | equal | 0.770 | 0.750 - 0.818 | -7.69 | -8.87 | -7.35 | 0.34 |
| tree_ad3 + hpy2 | pooled | 0.858 | 0.845 - 0.895 | -7.61 | -9.37 | -7.50 | 0.11 |
| tree_ad3 + fnprior_kn | equal | 0.770 | 0.750 - 0.820 | -7.69 | -8.88 | -7.36 | 0.33 |
| tree_ad3 + fnprior_kn | pooled | 0.860 | 0.846 - 0.895 | -7.61 | -9.37 | -7.51 | 0.10 |
| form_ad3_depth + hpy3_depth | equal | 0.735 | 0.711 - 0.785 | -7.67 | -8.34 | -7.45 | 0.22 |
| form_ad3_depth + hpy3_depth | pooled | 0.825 | 0.800 - 0.870 | -7.60 | -8.44 | -7.56 | 0.05 |
| form_ad3_depth + hpy2 | equal | 0.769 | 0.750 - 0.810 | -7.67 | -8.87 | -7.38 | 0.29 |
| form_ad3_depth + hpy2 | pooled | 0.875 | 0.864 - 0.910 | -7.60 | -9.37 | -7.52 | 0.08 |
| form_ad3_depth + fnprior_kn | equal | 0.770 | 0.750 - 0.810 | -7.67 | -8.88 | -7.38 | 0.29 |
| form_ad3_depth + fnprior_kn | pooled | 0.875 | 0.864 - 0.910 | -7.60 | -9.37 | -7.52 | 0.08 |
| tree_ad3 + sym0 | equal | 0.993 | 0.992 - 0.995 | -7.69 | -16.60 | -7.68 | 0.01 |
| tree_ad3 + sym0 | pooled | 0.998 | 0.998 - 1.000 | -7.61 | -17.04 | -7.61 | 0.00 |
| tree_ad3 + hpy3_depth + fnprior_kn | equal | tree_ad3 0.675, hpy3_depth 0.180, fnprior_kn 0.145 | see blend.json |  |  | -7.27 | 0.42 |
| tree_ad3 + hpy3_depth + fnprior_kn | pooled | tree_ad3 0.752, hpy3_depth 0.150, fnprior_kn 0.097 | see blend.json |  |  | -7.46 | 0.15 |
| tree_ad3 + form_ad3_depth + hpy3_depth | equal | tree_ad3 0.387, form_ad3_depth 0.360, hpy3_depth 0.252 | see blend.json |  |  | -7.39 | 0.28 |
| tree_ad3 + form_ad3_depth + hpy3_depth | pooled | tree_ad3 0.462, form_ad3_depth 0.374, hpy3_depth 0.164 | see blend.json |  |  | -7.48 | 0.12 |
| all tree priors | equal | tree_ad3 0.410, form_ad3_depth 0.235, hpy3_depth 0.152, hpy2 0.099, hpy2_src 0.068, form_ad 0.037 | see blend.json |  |  | -7.22 | 0.45 |
| all tree priors | pooled | tree_ad3 0.456, form_ad3_depth 0.298, hpy2_src 0.115, hpy3_depth 0.095, hpy2 0.036 | see blend.json |  |  | -7.36 | 0.24 |

Tree priors alone on LOSO (same objective): form_ad3_depth -7.67 / -7.60; tree_ad3 -7.69 / -7.61; form_ad -7.93 / -7.85; hpy3_depth -8.34 / -8.44; hpy2 -8.87 / -9.37; fnprior_kn -8.88 / -9.37; hpy -8.88 / -9.37; fnprior_kn_tuned -8.92 / -9.38; hpy2_src -9.48 / -9.26; sym0 -16.60 / -17.04 (equal / pooled).

## Hold-out sources

All hold-out pairs pooled (holdout.md "all"): mean raw log P per pair on all / seen / novel pairs, and the novelty penalty at fixed node count (OLS coefficient of the novel indicator; negative = novel forms score lower than seen forms of the same size). Blends use the LOSO weights above.

### equal weighting

| prior | weights | all | seen | novel | novel penalty |
|---|---|---|---|---|---|
| tree_ad3 |  | -5.58 | -4.06 | -23.46 | -13.37 |
| hpy3_depth |  | -6.01 | -4.75 | -20.79 | -8.47 |
| hpy2 |  | -6.97 | -5.90 | -19.62 | -5.19 |
| fnprior_kn |  | -6.97 | -5.90 | -19.55 | -5.14 |
| form_ad3_depth |  | -5.54 | -4.06 | -23.04 | -13.65 |
| sym0 |  | -14.47 | -13.01 | -31.63 | -1.59 |
| tree_ad3 + hpy3_depth | 0.730 | -5.45 | -4.14 | -20.86 | -10.60 |
| tree_ad3 + hpy2 | 0.770 | -5.41 | -4.19 | -19.82 | -10.21 |
| tree_ad3 + fnprior_kn | 0.770 | -5.41 | -4.19 | -19.84 | -10.23 |
| form_ad3_depth + hpy3_depth | 0.735 | -5.44 | -4.14 | -20.84 | -10.94 |
| form_ad3_depth + hpy2 | 0.769 | -5.41 | -4.19 | -19.83 | -10.26 |
| form_ad3_depth + fnprior_kn | 0.770 | -5.41 | -4.19 | -19.85 | -10.28 |
| tree_ad3 + sym0 | 0.993 | -5.58 | -4.07 | -23.46 | -13.37 |
| tree_ad3 + hpy3_depth + fnprior_kn | tree_ad3 0.675, hpy3_depth 0.180, fnprior_kn 0.145 | -5.37 | -4.19 | -19.25 | -9.52 |
| tree_ad3 + form_ad3_depth + hpy3_depth | tree_ad3 0.387, form_ad3_depth 0.360, hpy3_depth 0.252 | -5.43 | -4.13 | -20.69 | -10.75 |
| all tree priors | tree_ad3 0.410, form_ad3_depth 0.235, hpy3_depth 0.152, hpy2 0.099, hpy2_src 0.068, form_ad 0.037 | -5.38 | -4.20 | -19.24 | -9.47 |

### pooled weighting

| prior | weights | all | seen | novel | novel penalty |
|---|---|---|---|---|---|
| tree_ad3 |  | -5.71 | -4.37 | -21.58 | -10.85 |
| hpy3_depth |  | -6.43 | -5.20 | -20.92 | -7.60 |
| hpy2 |  | -7.39 | -6.26 | -20.67 | -5.46 |
| fnprior_kn |  | -7.39 | -6.26 | -20.68 | -5.47 |
| form_ad3_depth |  | -5.67 | -4.37 | -20.96 | -10.89 |
| sym0 |  | -14.61 | -13.12 | -32.12 | -1.82 |
| tree_ad3 + hpy3_depth | 0.795 | -5.68 | -4.43 | -20.42 | -10.03 |
| tree_ad3 + hpy2 | 0.858 | -5.68 | -4.43 | -20.34 | -9.99 |
| tree_ad3 + fnprior_kn | 0.860 | -5.68 | -4.43 | -20.35 | -10.00 |
| form_ad3_depth + hpy3_depth | 0.825 | -5.68 | -4.42 | -20.52 | -10.27 |
| form_ad3_depth + hpy2 | 0.875 | -5.66 | -4.43 | -20.16 | -9.94 |
| form_ad3_depth + fnprior_kn | 0.875 | -5.66 | -4.43 | -20.16 | -9.94 |
| tree_ad3 + sym0 | 0.998 | -5.72 | -4.37 | -21.58 | -10.85 |
| tree_ad3 + hpy3_depth + fnprior_kn | tree_ad3 0.752, hpy3_depth 0.150, fnprior_kn 0.097 | -5.67 | -4.46 | -19.92 | -9.50 |
| tree_ad3 + form_ad3_depth + hpy3_depth | tree_ad3 0.462, form_ad3_depth 0.374, hpy3_depth 0.164 | -5.66 | -4.42 | -20.38 | -10.10 |
| all tree priors | tree_ad3 0.456, form_ad3_depth 0.298, hpy2_src 0.115, hpy3_depth 0.095, hpy2 0.036 | -5.64 | -4.48 | -19.32 | -8.91 |

## Temporal hold-out

Per cutoff Y (temporal.md): all / seen / novel / novelty penalty at fixed size. Blends use the LOSO weights above.

### equal weighting

| prior | 2010 all | 2010 seen | 2010 novel | 2010 penalty | 2015 all | 2015 seen | 2015 novel | 2015 penalty | 2020 all | 2020 seen | 2020 novel | 2020 penalty |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tree_ad3 | -7.28 | -5.25 | -26.07 | -15.09 | -7.18 | -5.56 | -29.15 | -17.96 | -6.99 | -6.00 | -30.03 | -16.75 |
| hpy3_depth | -10.72 | -8.50 | -31.17 | -5.97 | -11.24 | -9.50 | -34.78 | -8.04 | -11.45 | -10.40 | -35.63 | -6.92 |
| hpy2 | -13.02 | -10.75 | -34.00 | -2.41 | -14.03 | -12.20 | -38.81 | -4.03 | -14.48 | -13.43 | -38.81 | -1.64 |
| fnprior_kn | -13.03 | -10.75 | -34.06 | -2.47 | -14.04 | -12.20 | -38.90 | -4.11 | -14.48 | -13.43 | -38.75 | -1.59 |
| form_ad3_depth | -7.43 | -5.24 | -27.61 | -15.70 | -7.30 | -5.56 | -30.95 | -18.88 | -7.09 | -5.99 | -32.39 | -18.15 |
| sym0 | -22.23 | -19.28 | -49.46 | -2.46 | -23.74 | -21.45 | -54.89 | -3.21 | -24.71 | -23.27 | -58.07 | -1.71 |
| tree_ad3 + hpy3_depth | -7.32 | -5.35 | -25.46 | -14.19 | -7.27 | -5.68 | -28.73 | -17.26 | -7.09 | -6.14 | -29.14 | -15.58 |
| tree_ad3 + hpy2 | -7.31 | -5.35 | -25.39 | -14.12 | -7.24 | -5.67 | -28.55 | -17.08 | -7.07 | -6.12 | -29.07 | -15.53 |
| tree_ad3 + fnprior_kn | -7.31 | -5.35 | -25.40 | -14.14 | -7.25 | -5.67 | -28.58 | -17.11 | -7.08 | -6.12 | -29.08 | -15.54 |
| form_ad3_depth + hpy3_depth | -7.47 | -5.35 | -27.00 | -14.80 | -7.39 | -5.68 | -30.59 | -18.23 | -7.19 | -6.13 | -31.71 | -17.16 |
| form_ad3_depth + hpy2 | -7.46 | -5.35 | -26.97 | -14.76 | -7.37 | -5.67 | -30.44 | -18.08 | -7.17 | -6.12 | -31.46 | -16.94 |
| form_ad3_depth + fnprior_kn | -7.46 | -5.35 | -26.98 | -14.78 | -7.37 | -5.67 | -30.47 | -18.12 | -7.17 | -6.12 | -31.47 | -16.96 |
| tree_ad3 + sym0 | -7.29 | -5.25 | -26.07 | -15.08 | -7.18 | -5.56 | -29.16 | -17.95 | -6.99 | -6.00 | -30.01 | -16.72 |
| tree_ad3 + hpy3_depth + fnprior_kn | -7.32 | -5.38 | -25.17 | -13.81 | -7.27 | -5.72 | -28.41 | -16.84 | -7.11 | -6.17 | -28.70 | -15.05 |
| tree_ad3 + form_ad3_depth + hpy3_depth | -7.30 | -5.34 | -25.32 | -14.11 | -7.24 | -5.67 | -28.45 | -17.04 | -7.06 | -6.12 | -28.78 | -15.31 |
| all tree priors | -7.29 | -5.38 | -24.90 | -13.58 | -7.25 | -5.72 | -28.00 | -16.48 | -7.09 | -6.17 | -28.34 | -14.76 |

### pooled weighting

| prior | 2010 all | 2010 seen | 2010 novel | 2010 penalty | 2015 all | 2015 seen | 2015 novel | 2015 penalty | 2020 all | 2020 seen | 2020 novel | 2020 penalty |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tree_ad3 | -6.70 | -4.78 | -24.34 | -14.27 | -6.58 | -5.03 | -27.64 | -17.41 | -6.30 | -5.35 | -28.24 | -16.22 |
| hpy3_depth | -9.45 | -7.48 | -27.62 | -6.81 | -10.01 | -8.43 | -31.40 | -8.31 | -10.11 | -9.16 | -32.29 | -7.50 |
| hpy2 | -12.35 | -10.19 | -32.19 | -2.78 | -13.23 | -11.52 | -36.39 | -4.11 | -13.34 | -12.36 | -35.87 | -2.94 |
| fnprior_kn | -12.35 | -10.19 | -32.24 | -2.83 | -13.23 | -11.52 | -36.49 | -4.22 | -13.34 | -12.37 | -35.84 | -2.91 |
| form_ad3_depth | -6.84 | -4.78 | -25.88 | -14.93 | -6.70 | -5.03 | -29.39 | -18.29 | -6.41 | -5.35 | -30.80 | -17.63 |
| sym0 | -22.09 | -19.08 | -49.87 | -3.11 | -23.44 | -21.14 | -54.70 | -3.61 | -24.15 | -22.73 | -56.90 | -2.20 |
| tree_ad3 + hpy3_depth | -6.73 | -4.86 | -24.02 | -13.78 | -6.64 | -5.12 | -27.28 | -16.87 | -6.36 | -5.45 | -27.32 | -15.17 |
| tree_ad3 + hpy2 | -6.73 | -4.85 | -24.03 | -13.84 | -6.63 | -5.11 | -27.25 | -16.87 | -6.35 | -5.44 | -27.44 | -15.36 |
| tree_ad3 + fnprior_kn | -6.73 | -4.85 | -24.04 | -13.85 | -6.63 | -5.11 | -27.29 | -16.93 | -6.35 | -5.44 | -27.44 | -15.37 |
| form_ad3_depth + hpy3_depth | -6.87 | -4.84 | -25.58 | -14.49 | -6.75 | -5.10 | -29.14 | -17.88 | -6.47 | -5.44 | -30.28 | -16.94 |
| form_ad3_depth + hpy2 | -6.88 | -4.84 | -25.73 | -14.65 | -6.75 | -5.10 | -29.21 | -17.97 | -6.47 | -5.43 | -30.61 | -17.29 |
| form_ad3_depth + fnprior_kn | -6.89 | -4.84 | -25.74 | -14.66 | -6.75 | -5.10 | -29.24 | -18.00 | -6.47 | -5.43 | -30.62 | -17.30 |
| tree_ad3 + sym0 | -6.70 | -4.78 | -24.34 | -14.27 | -6.58 | -5.03 | -27.64 | -17.41 | -6.30 | -5.35 | -28.24 | -16.21 |
| tree_ad3 + hpy3_depth + fnprior_kn | -6.74 | -4.89 | -23.85 | -13.58 | -6.65 | -5.15 | -27.07 | -16.62 | -6.39 | -5.49 | -27.12 | -14.93 |
| tree_ad3 + form_ad3_depth + hpy3_depth | -6.70 | -4.84 | -23.91 | -13.74 | -6.60 | -5.10 | -27.06 | -16.72 | -6.33 | -5.43 | -27.19 | -15.12 |
| all tree priors | -6.73 | -4.90 | -23.59 | -13.31 | -6.65 | -5.17 | -26.69 | -16.21 | -6.40 | -5.51 | -26.99 | -14.79 |

## Oracle weights (for reference only; NOT a valid selection)

Weights maximising the mean raw log P over all pairs of each test set itself, and that maximum minus the score at the LOSO-chosen weights (the most any re-tuning on the test set could gain). Two components: weight of the first.

| blend | weighting | LOSO w | hold-out oracle w (gain) | temporal 2010 oracle w (gain) | temporal 2015 oracle w (gain) | temporal 2020 oracle w (gain) |
|---|---|---|---|---|---|---|
| tree_ad3 + hpy3_depth | equal | 0.730 | 0.845 (0.01) | 0.960 (0.07) | 0.984 (0.10) | 0.985 (0.11) |
| tree_ad3 + hpy3_depth | pooled | 0.795 | 0.917 (0.01) | 0.975 (0.05) | 0.987 (0.06) | 0.988 (0.08) |
| tree_ad3 + hpy2 | equal | 0.770 | 0.905 (0.03) | 0.955 (0.06) | 0.973 (0.08) | 0.982 (0.10) |
| tree_ad3 + hpy2 | pooled | 0.858 | 0.945 (0.02) | 0.985 (0.04) | 0.989 (0.05) | 0.996 (0.07) |
| tree_ad3 + fnprior_kn | equal | 0.770 | 0.905 (0.03) | 0.957 (0.06) | 0.973 (0.08) | 0.982 (0.10) |
| tree_ad3 + fnprior_kn | pooled | 0.860 | 0.945 (0.02) | 0.985 (0.04) | 0.991 (0.05) | 0.996 (0.07) |
| form_ad3_depth + hpy3_depth | equal | 0.735 | 0.846 (0.01) | 0.953 (0.06) | 0.987 (0.09) | 0.990 (0.11) |
| form_ad3_depth + hpy3_depth | pooled | 0.825 | 0.959 (0.02) | 0.978 (0.03) | 0.994 (0.05) | 0.993 (0.06) |
| form_ad3_depth + hpy2 | equal | 0.769 | 0.905 (0.03) | 0.955 (0.06) | 0.978 (0.09) | 0.985 (0.11) |
| form_ad3_depth + hpy2 | pooled | 0.875 | 0.959 (0.02) | 0.996 (0.04) | 0.998 (0.05) | 0.999 (0.07) |
| form_ad3_depth + fnprior_kn | equal | 0.770 | 0.905 (0.03) | 0.955 (0.06) | 0.980 (0.09) | 0.985 (0.11) |
| form_ad3_depth + fnprior_kn | pooled | 0.875 | 0.959 (0.02) | 0.996 (0.04) | 0.999 (0.05) | 0.999 (0.07) |
| tree_ad3 + sym0 | equal | 0.993 | 1.000 (0.01) | 1.000 (0.00) | 1.000 (0.00) | 1.000 (0.00) |
| tree_ad3 + sym0 | pooled | 0.998 | 1.000 (0.00) | 1.000 (0.00) | 1.000 (0.00) | 1.000 (0.00) |
| tree_ad3 + hpy3_depth + fnprior_kn | equal | tree_ad3 0.675, hpy3_depth 0.180, fnprior_kn 0.145 | tree_ad3 0.839, hpy3_depth 0.100, fnprior_kn 0.061 (0.03) | tree_ad3 0.940, fnprior_kn 0.031, hpy3_depth 0.029 (0.08) | tree_ad3 0.968, fnprior_kn 0.022, hpy3_depth 0.010 (0.11) | tree_ad3 0.976, fnprior_kn 0.013, hpy3_depth 0.011 (0.14) |
| tree_ad3 + hpy3_depth + fnprior_kn | pooled | tree_ad3 0.752, hpy3_depth 0.150, fnprior_kn 0.097 | tree_ad3 0.895, hpy3_depth 0.065, fnprior_kn 0.040 (0.02) | tree_ad3 0.969, hpy3_depth 0.021, fnprior_kn 0.010 (0.07) | tree_ad3 0.982, hpy3_depth 0.011, fnprior_kn 0.007 (0.09) | tree_ad3 0.990, hpy3_depth 0.007, fnprior_kn 0.004 (0.11) |
| tree_ad3 + form_ad3_depth + hpy3_depth | equal | tree_ad3 0.387, form_ad3_depth 0.360, hpy3_depth 0.252 | tree_ad3 0.480, form_ad3_depth 0.381, hpy3_depth 0.140 (0.01) | tree_ad3 0.735, form_ad3_depth 0.232, hpy3_depth 0.033 (0.07) | tree_ad3 0.654, form_ad3_depth 0.337, hpy3_depth 0.009 (0.09) | tree_ad3 0.688, form_ad3_depth 0.304, hpy3_depth 0.009 (0.11) |
| tree_ad3 + form_ad3_depth + hpy3_depth | pooled | tree_ad3 0.462, form_ad3_depth 0.374, hpy3_depth 0.164 | form_ad3_depth 0.574, tree_ad3 0.391, hpy3_depth 0.035 (0.01) | tree_ad3 0.714, form_ad3_depth 0.280, hpy3_depth 0.006 (0.05) | tree_ad3 0.640, form_ad3_depth 0.360 (0.06) | tree_ad3 0.709, form_ad3_depth 0.291, hpy3_depth 0.001 (0.07) |
| all tree priors | equal | tree_ad3 0.410, form_ad3_depth 0.235, hpy3_depth 0.152, hpy2 0.099, hpy2_src 0.068, form_ad 0.037 | tree_ad3 0.508, form_ad3_depth 0.335, hpy3_depth 0.096, hpy2 0.058, hpy 0.003 (0.04) | tree_ad3 0.759, form_ad3_depth 0.163, hpy3_depth 0.024, hpy2_src 0.023, form_ad 0.020, hpy 0.010 (0.09) | tree_ad3 0.660, form_ad3_depth 0.275, form_ad 0.041, hpy 0.009, hpy2_src 0.009, hpy3_depth 0.006 (0.12) | tree_ad3 0.679, form_ad3_depth 0.296, hpy2 0.010, hpy3_depth 0.007, form_ad 0.007 (0.15) |
| all tree priors | pooled | tree_ad3 0.456, form_ad3_depth 0.298, hpy2_src 0.115, hpy3_depth 0.095, hpy2 0.036 | form_ad3_depth 0.666, tree_ad3 0.274, hpy2_src 0.042, hpy3_depth 0.010, fnprior_kn 0.008 (0.04) | tree_ad3 0.758, form_ad3_depth 0.219, hpy2_src 0.014, hpy3_depth 0.005, form_ad 0.004 (0.08) | tree_ad3 0.653, form_ad3_depth 0.300, form_ad 0.041, hpy2_src 0.007 (0.11) | tree_ad3 0.718, form_ad3_depth 0.280, hpy2_src 0.001, hpy3_depth 0.001 (0.13) |

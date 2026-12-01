# Look-alike discrimination test

When the data barely distinguish candidate forms, does the prior put its mass on the true one? True forms are drawn from the hold-out sources (seen and novel relative to the training sources), the mechanism classes (hsr.mechanisms) and the forms first used from the temporal cutoff on; datasets are simulated from each (hsr.simulate: constants N(0, 1.5^2) with rejection, x uniform on [0.1, 5], noise sd = noise x range of the curve); every candidate's Laplace log evidence is computed on every dataset (hsr.likelihood; GitHub Actions, .github/workflows/lookalike.yml). Design and scores: hsr.lookalike. Priors: trained on all training sources (runs mechholdout_<weighting>; for temporal true forms the priors trained on models dated before the cutoff, run temporal_<cutoff>_<weighting>), raw log P(form). The main tables use equal source weighting; pooled weighting is compared at the end of each design's section. Prior tempering: lookalike_tempering.md.

Look-alike set A_D: candidates within D nats of the best log evidence. rank: rank of the truth in A_D under the prior (1 = the prior's favourite, ties count half), given the truth is in A_D; top: fraction of those datasets where the truth is the prior's strict favourite in A_D; mass: prior probability of the truth renormalised within A_D (flat: 1/|A_D|); gain: median over datasets of log(mass x |A_D|), the log factor by which the prior beats the flat prior on the truth; P(true): posterior probability of the truth over the whole candidate set (log evidence + log prior); MAP: fraction of datasets where the truth is the posterior mode.

## Designs

| design | max constants | max nodes | candidates | true forms | datasets | true fit | evidence CPU h | Actions run |
|---|---|---|---|---|---|---|---|---|
| Design A: at most 5 constants and 15 nodes | 5 | 15 | 5134 | 49 | 588 | 93.7% | 3.2 | 46439398082 |
| Design B: at most 7 constants and 25 nodes | 7 | 25 | 5758 | 73 | 876 | 90.6% | 8.0 | 46439519095 |

## Design A: at most 5 constants and 15 nodes

Candidate set: the 5134 support forms of the mechanism hold-out run with at most 5 constants and 15 nodes (5114 of them in the temporal run's support, the candidate set for temporal true forms). 588 datasets: 49 true forms x 4 (n, noise) settings x 3 replicates. The true form's fit succeeded on 93.7% of datasets. Evidence: 3.2 CPU hours (GitHub Actions run 46439398082).

### True forms

| stratum | eligible distinct forms | chosen | seen | not simulable (skipped) |
|---|---|---|---|---|
| holdout_seen | 76 | 10 | 10 | 1 |
| holdout_novel | 23 | 10 | 0 | 0 |
| mech_enzyme | 6 | 6 | 6 | 0 |
| mech_compartment | 8 | 8 | 7 | 0 |
| mech_temperature | 3 | 3 | 2 | 0 |
| temporal_novel | 125 | 12 | 0 | 0 |

### How often is the truth a look-alike?

Fraction of datasets whose true form is in A_D, and the median size of A_D.

| group | datasets | truth in A_2 | median A_2 | truth in A_5 | median A_5 | truth in A_10 | median A_10 |
|---|---|---|---|---|---|---|---|
| all | 588 | 0.17 | 6 | 0.41 | 54 | 0.76 | 278 |
| holdout_seen | 120 | 0.22 | 6 | 0.50 | 49 | 0.76 | 252 |
| holdout_novel | 120 | 0.07 | 10 | 0.23 | 64 | 0.68 | 328 |
| mech_enzyme | 72 | 0.12 | 6 | 0.40 | 56 | 0.67 | 296 |
| mech_compartment | 96 | 0.15 | 6 | 0.40 | 53 | 0.86 | 254 |
| mech_temperature | 36 | 0.17 | 6 | 0.61 | 60 | 0.83 | 313 |
| temporal_novel | 144 | 0.26 | 4 | 0.46 | 37 | 0.77 | 252 |
| seen | 300 | 0.16 | 6 | 0.44 | 53 | 0.76 | 283 |
| novel | 288 | 0.18 | 6 | 0.39 | 56 | 0.75 | 264 |
| n=10, noise=0.02 | 147 | 0.14 | 6 | 0.32 | 49 | 0.73 | 283 |
| n=10, noise=0.1 | 147 | 0.06 | 10 | 0.35 | 121 | 0.71 | 670 |
| n=40, noise=0.02 | 147 | 0.33 | 4 | 0.57 | 29 | 0.84 | 135 |
| n=40, noise=0.1 | 147 | 0.15 | 6 | 0.40 | 59 | 0.74 | 295 |

### All datasets, D = 2

Truth in A_2 on 101 of 588 datasets.

| prior | family | mean rank | rank percentile | top | mass | gain | P(true) | MAP |
|---|---|---|---|---|---|---|---|---|
| flat | - | 4.27 | 0.43 | 0.14 | 0.325 | 0.00 | 0.052 | 0.07 |
| sym0 | tree | 2.53 | 0.23 | 0.54 | 0.552 | 0.00 | 0.088 | 0.10 |
| uniform symbols | tree | 3.34 | 0.28 | 0.49 | 0.519 | 0.00 | 0.072 | 0.08 |
| fnprior_kn_tuned | tree | 2.77 | 0.27 | 0.49 | 0.483 | 0.00 | 0.072 | 0.08 |
| fnprior_kn | tree | 2.76 | 0.27 | 0.49 | 0.486 | 0.00 | 0.072 | 0.08 |
| hpy2 | tree | 2.78 | 0.28 | 0.49 | 0.482 | 0.00 | 0.072 | 0.08 |
| hpy | tree | 2.77 | 0.27 | 0.49 | 0.483 | 0.00 | 0.072 | 0.08 |
| hpy3_depth | tree | 2.80 | 0.27 | 0.50 | 0.493 | 0.00 | 0.071 | 0.10 |
| form_ad3_depth | tree | 2.74 | 0.27 | 0.50 | 0.487 | 0.00 | 0.069 | 0.09 |
| tree_ad3 | tree | 2.75 | 0.27 | 0.50 | 0.485 | 0.00 | 0.069 | 0.09 |
| form_ad | tree | 2.72 | 0.26 | 0.51 | 0.491 | 0.00 | 0.069 | 0.09 |
| hpy2_src | tree | 2.81 | 0.28 | 0.47 | 0.462 | 0.00 | 0.066 | 0.08 |
| cf | pcfg | 2.58 | 0.21 | 0.57 | 0.539 | 0.00 | 0.092 | 0.11 |
| position | pcfg | 2.61 | 0.23 | 0.55 | 0.537 | 0.00 | 0.085 | 0.10 |
| position_backoff20 | pcfg | 2.66 | 0.25 | 0.48 | 0.537 | 0.00 | 0.084 | 0.10 |
| parent | pcfg | 2.74 | 0.27 | 0.48 | 0.529 | 0.00 | 0.083 | 0.10 |
| parent_backoff20 | pcfg | 2.69 | 0.25 | 0.48 | 0.529 | 0.00 | 0.083 | 0.10 |
| term | pcfg | 2.71 | 0.27 | 0.46 | 0.519 | 0.00 | 0.075 | 0.09 |
| term_backoff20 | pcfg | 2.66 | 0.25 | 0.46 | 0.520 | 0.00 | 0.075 | 0.09 |
| default_prior | pcfg | 3.45 | 0.34 | 0.43 | 0.482 | 0.00 | 0.074 | 0.09 |
| term_root | pcfg | 2.80 | 0.28 | 0.48 | 0.518 | 0.00 | 0.072 | 0.08 |
| term_root_backoff20 | pcfg | 2.75 | 0.26 | 0.55 | 0.516 | 0.00 | 0.072 | 0.08 |

### All datasets, D = 5

Truth in A_5 on 242 of 588 datasets.

| prior | family | mean rank | rank percentile | top | mass | gain | P(true) | MAP |
|---|---|---|---|---|---|---|---|---|
| flat | - | 47.59 | 0.50 | 0.00 | 0.055 | 0.00 | 0.052 | 0.07 |
| sym0 | tree | 23.39 | 0.26 | 0.16 | 0.173 | -1.42 | 0.088 | 0.10 |
| uniform symbols | tree | 54.52 | 0.42 | 0.10 | 0.145 | -4.04 | 0.072 | 0.08 |
| fnprior_kn_tuned | tree | 17.62 | 0.26 | 0.13 | 0.120 | -0.90 | 0.072 | 0.08 |
| fnprior_kn | tree | 17.61 | 0.26 | 0.13 | 0.120 | -0.90 | 0.072 | 0.08 |
| hpy2 | tree | 17.71 | 0.26 | 0.13 | 0.120 | -0.90 | 0.072 | 0.08 |
| hpy | tree | 17.66 | 0.26 | 0.13 | 0.120 | -0.90 | 0.072 | 0.08 |
| hpy3_depth | tree | 16.02 | 0.24 | 0.12 | 0.115 | -0.42 | 0.071 | 0.10 |
| form_ad3_depth | tree | 18.45 | 0.28 | 0.14 | 0.118 | -0.08 | 0.069 | 0.09 |
| tree_ad3 | tree | 18.82 | 0.27 | 0.14 | 0.118 | -0.09 | 0.069 | 0.09 |
| form_ad | tree | 19.69 | 0.28 | 0.14 | 0.118 | -0.09 | 0.069 | 0.09 |
| hpy2_src | tree | 18.26 | 0.27 | 0.12 | 0.107 | -1.46 | 0.066 | 0.08 |
| cf | pcfg | 35.63 | 0.31 | 0.18 | 0.180 | -2.18 | 0.092 | 0.11 |
| position | pcfg | 33.20 | 0.31 | 0.16 | 0.165 | -2.30 | 0.085 | 0.10 |
| position_backoff20 | pcfg | 32.64 | 0.31 | 0.13 | 0.165 | -2.30 | 0.084 | 0.10 |
| parent | pcfg | 34.05 | 0.32 | 0.13 | 0.162 | -2.52 | 0.083 | 0.10 |
| parent_backoff20 | pcfg | 33.55 | 0.32 | 0.13 | 0.162 | -2.52 | 0.083 | 0.10 |
| term | pcfg | 31.55 | 0.33 | 0.12 | 0.143 | -2.65 | 0.075 | 0.09 |
| term_backoff20 | pcfg | 30.19 | 0.32 | 0.12 | 0.143 | -2.65 | 0.075 | 0.09 |
| default_prior | pcfg | 53.25 | 0.43 | 0.12 | 0.141 | -3.15 | 0.074 | 0.09 |
| term_root | pcfg | 31.66 | 0.33 | 0.13 | 0.145 | -2.88 | 0.072 | 0.08 |
| term_root_backoff20 | pcfg | 30.25 | 0.32 | 0.16 | 0.145 | -2.88 | 0.072 | 0.08 |

### All datasets, D = 10

Truth in A_10 on 444 of 588 datasets.

| prior | family | mean rank | rank percentile | top | mass | gain | P(true) | MAP |
|---|---|---|---|---|---|---|---|---|
| flat | - | 254.57 | 0.50 | 0.00 | 0.011 | 0.00 | 0.052 | 0.07 |
| sym0 | tree | 186.53 | 0.31 | 0.04 | 0.043 | -4.57 | 0.088 | 0.10 |
| uniform symbols | tree | 328.64 | 0.49 | 0.02 | 0.039 | -8.98 | 0.072 | 0.08 |
| fnprior_kn_tuned | tree | 96.85 | 0.26 | 0.02 | 0.026 | -1.79 | 0.072 | 0.08 |
| fnprior_kn | tree | 98.00 | 0.26 | 0.02 | 0.026 | -1.79 | 0.072 | 0.08 |
| hpy2 | tree | 97.57 | 0.26 | 0.02 | 0.026 | -1.79 | 0.072 | 0.08 |
| hpy | tree | 97.42 | 0.26 | 0.02 | 0.026 | -1.79 | 0.072 | 0.08 |
| hpy3_depth | tree | 96.99 | 0.28 | 0.03 | 0.026 | -0.56 | 0.071 | 0.10 |
| form_ad3_depth | tree | 112.72 | 0.32 | 0.03 | 0.021 | -0.54 | 0.069 | 0.09 |
| tree_ad3 | tree | 112.51 | 0.32 | 0.03 | 0.021 | -0.54 | 0.069 | 0.09 |
| form_ad | tree | 111.30 | 0.31 | 0.03 | 0.021 | -0.54 | 0.069 | 0.09 |
| hpy2_src | tree | 107.69 | 0.29 | 0.02 | 0.023 | -2.63 | 0.066 | 0.08 |
| cf | pcfg | 220.81 | 0.35 | 0.05 | 0.048 | -5.23 | 0.092 | 0.11 |
| position | pcfg | 190.96 | 0.33 | 0.05 | 0.041 | -4.77 | 0.085 | 0.10 |
| position_backoff20 | pcfg | 189.61 | 0.33 | 0.05 | 0.041 | -4.77 | 0.084 | 0.10 |
| parent | pcfg | 205.08 | 0.34 | 0.04 | 0.042 | -5.38 | 0.083 | 0.10 |
| parent_backoff20 | pcfg | 204.30 | 0.34 | 0.04 | 0.042 | -5.38 | 0.083 | 0.10 |
| term | pcfg | 185.81 | 0.33 | 0.04 | 0.031 | -4.90 | 0.075 | 0.09 |
| term_backoff20 | pcfg | 182.52 | 0.33 | 0.04 | 0.031 | -4.96 | 0.075 | 0.09 |
| default_prior | pcfg | 315.92 | 0.47 | 0.02 | 0.033 | -6.21 | 0.074 | 0.09 |
| term_root | pcfg | 185.91 | 0.34 | 0.04 | 0.031 | -4.75 | 0.072 | 0.08 |
| term_root_backoff20 | pcfg | 183.19 | 0.34 | 0.04 | 0.031 | -4.79 | 0.072 | 0.08 |

### Renormalised prior mass on the truth within A_5, by stratum

| prior | holdout_seen | holdout_novel | mech_enzyme | mech_compartment | mech_temperature | temporal_novel | seen | novel |
|---|---|---|---|---|---|---|---|---|
| datasets | 120 | 120 | 72 | 96 | 36 | 144 | 300 | 288 |
| flat | 0.050 | 0.041 | 0.031 | 0.051 | 0.032 | 0.085 | 0.043 | 0.068 |
| sym0 | 0.213 | 0.019 | 0.110 | 0.333 | 0.246 | 0.112 | 0.248 | 0.086 |
| uniform symbols | 0.252 | 0.010 | 0.069 | 0.180 | 0.094 | 0.133 | 0.196 | 0.085 |
| fnprior_kn_tuned | 0.220 | 0.019 | 0.170 | 0.203 | 0.017 | 0.036 | 0.192 | 0.035 |
| fnprior_kn | 0.220 | 0.018 | 0.170 | 0.203 | 0.017 | 0.036 | 0.192 | 0.035 |
| hpy2 | 0.220 | 0.018 | 0.170 | 0.203 | 0.017 | 0.036 | 0.192 | 0.035 |
| hpy | 0.220 | 0.018 | 0.170 | 0.203 | 0.017 | 0.036 | 0.192 | 0.035 |
| hpy3_depth | 0.209 | 0.011 | 0.161 | 0.144 | 0.074 | 0.050 | 0.178 | 0.041 |
| form_ad3_depth | 0.210 | 0.000 | 0.193 | 0.169 | 0.042 | 0.047 | 0.185 | 0.040 |
| tree_ad3 | 0.210 | 0.000 | 0.193 | 0.169 | 0.042 | 0.047 | 0.185 | 0.040 |
| form_ad | 0.210 | 0.000 | 0.193 | 0.169 | 0.042 | 0.047 | 0.185 | 0.040 |
| hpy2_src | 0.190 | 0.024 | 0.212 | 0.115 | 0.002 | 0.049 | 0.162 | 0.041 |
| cf | 0.217 | 0.073 | 0.078 | 0.336 | 0.274 | 0.114 | 0.235 | 0.116 |
| position | 0.213 | 0.074 | 0.101 | 0.301 | 0.191 | 0.101 | 0.223 | 0.098 |
| position_backoff20 | 0.213 | 0.074 | 0.101 | 0.301 | 0.191 | 0.101 | 0.223 | 0.097 |
| parent | 0.201 | 0.075 | 0.053 | 0.319 | 0.231 | 0.097 | 0.217 | 0.098 |
| parent_backoff20 | 0.201 | 0.075 | 0.053 | 0.319 | 0.231 | 0.097 | 0.217 | 0.098 |
| term | 0.201 | 0.073 | 0.087 | 0.256 | 0.153 | 0.074 | 0.201 | 0.075 |
| term_backoff20 | 0.201 | 0.073 | 0.087 | 0.256 | 0.153 | 0.074 | 0.201 | 0.074 |
| default_prior | 0.190 | 0.067 | 0.050 | 0.197 | 0.151 | 0.131 | 0.171 | 0.105 |
| term_root | 0.210 | 0.070 | 0.130 | 0.247 | 0.145 | 0.064 | 0.209 | 0.068 |
| term_root_backoff20 | 0.210 | 0.070 | 0.130 | 0.247 | 0.145 | 0.064 | 0.209 | 0.068 |

### Mean rank of the truth within A_5, by stratum

| prior | holdout_seen | holdout_novel | mech_enzyme | mech_compartment | mech_temperature | temporal_novel | seen | novel |
|---|---|---|---|---|---|---|---|---|
| datasets | 120 | 120 | 72 | 96 | 36 | 144 | 300 | 288 |
| flat | 41.00 | 111.26 | 68.03 | 33.22 | 33.27 | 31.58 | 44.68 | 51.01 |
| sym0 | 16.46 | 70.30 | 34.34 | 10.61 | 7.82 | 18.23 | 17.40 | 30.46 |
| uniform symbols | 34.07 | 166.20 | 96.98 | 28.34 | 21.14 | 34.98 | 44.00 | 66.95 |
| fnprior_kn_tuned | 10.38 | 53.69 | 13.29 | 6.92 | 15.45 | 18.23 | 10.14 | 26.44 |
| fnprior_kn | 10.38 | 53.65 | 13.29 | 6.92 | 15.45 | 18.21 | 10.14 | 26.42 |
| hpy2 | 10.38 | 54.02 | 13.29 | 6.92 | 15.50 | 18.41 | 10.15 | 26.63 |
| hpy | 10.38 | 54.02 | 13.29 | 6.92 | 15.50 | 18.24 | 10.15 | 26.53 |
| hpy3_depth | 8.16 | 49.87 | 12.36 | 5.84 | 9.27 | 19.05 | 8.29 | 25.15 |
| form_ad3_depth | 8.74 | 63.17 | 10.40 | 5.34 | 17.14 | 20.50 | 8.10 | 30.66 |
| tree_ad3 | 8.74 | 66.91 | 10.40 | 5.37 | 16.95 | 20.39 | 8.11 | 31.47 |
| form_ad | 8.74 | 75.39 | 10.40 | 5.29 | 17.55 | 19.94 | 8.09 | 33.38 |
| hpy2_src | 11.04 | 51.50 | 11.50 | 10.55 | 23.73 | 16.82 | 11.75 | 25.95 |
| cf | 20.50 | 132.72 | 36.78 | 8.83 | 7.25 | 34.05 | 19.81 | 54.29 |
| position | 15.87 | 128.37 | 27.74 | 8.53 | 8.59 | 34.83 | 15.67 | 53.89 |
| position_backoff20 | 15.72 | 123.93 | 27.79 | 8.53 | 8.68 | 34.66 | 15.63 | 52.71 |
| parent | 17.73 | 122.19 | 36.26 | 8.13 | 8.68 | 35.25 | 18.30 | 52.64 |
| parent_backoff20 | 17.57 | 118.00 | 36.50 | 8.13 | 8.64 | 35.16 | 18.27 | 51.57 |
| term | 15.75 | 112.15 | 24.97 | 9.63 | 10.09 | 35.60 | 15.10 | 50.96 |
| term_backoff20 | 15.28 | 103.44 | 24.86 | 9.61 | 9.91 | 34.72 | 14.82 | 48.32 |
| default_prior | 32.46 | 161.76 | 91.79 | 22.72 | 12.32 | 42.05 | 40.48 | 68.32 |
| term_root | 14.58 | 118.44 | 21.69 | 9.41 | 8.82 | 36.48 | 13.92 | 52.59 |
| term_root_backoff20 | 14.22 | 108.70 | 21.79 | 9.41 | 9.00 | 35.55 | 13.81 | 49.67 |

### MAP accuracy (posterior mode = truth), by stratum

| prior | holdout_seen | holdout_novel | mech_enzyme | mech_compartment | mech_temperature | temporal_novel | seen | novel |
|---|---|---|---|---|---|---|---|---|
| datasets | 120 | 120 | 72 | 96 | 36 | 144 | 300 | 288 |
| flat | 0.07 | 0.03 | 0.06 | 0.07 | 0.00 | 0.11 | 0.06 | 0.07 |
| sym0 | 0.17 | 0.01 | 0.06 | 0.15 | 0.17 | 0.08 | 0.14 | 0.05 |
| uniform symbols | 0.16 | 0.01 | 0.03 | 0.08 | 0.08 | 0.09 | 0.10 | 0.05 |
| fnprior_kn_tuned | 0.18 | 0.01 | 0.10 | 0.14 | 0.06 | 0.01 | 0.14 | 0.02 |
| fnprior_kn | 0.18 | 0.01 | 0.10 | 0.14 | 0.06 | 0.01 | 0.14 | 0.02 |
| hpy2 | 0.18 | 0.01 | 0.10 | 0.14 | 0.06 | 0.01 | 0.14 | 0.02 |
| hpy | 0.18 | 0.01 | 0.10 | 0.14 | 0.06 | 0.01 | 0.14 | 0.02 |
| hpy3_depth | 0.18 | 0.01 | 0.14 | 0.17 | 0.08 | 0.03 | 0.16 | 0.03 |
| form_ad3_depth | 0.16 | 0.00 | 0.14 | 0.16 | 0.06 | 0.04 | 0.14 | 0.03 |
| tree_ad3 | 0.16 | 0.00 | 0.14 | 0.16 | 0.06 | 0.04 | 0.14 | 0.03 |
| form_ad | 0.16 | 0.00 | 0.14 | 0.16 | 0.06 | 0.04 | 0.14 | 0.03 |
| hpy2_src | 0.17 | 0.01 | 0.11 | 0.11 | 0.00 | 0.03 | 0.12 | 0.03 |
| cf | 0.17 | 0.02 | 0.07 | 0.16 | 0.14 | 0.10 | 0.14 | 0.08 |
| position | 0.17 | 0.02 | 0.07 | 0.15 | 0.14 | 0.10 | 0.13 | 0.08 |
| position_backoff20 | 0.17 | 0.02 | 0.07 | 0.15 | 0.14 | 0.10 | 0.13 | 0.08 |
| parent | 0.16 | 0.02 | 0.06 | 0.17 | 0.14 | 0.09 | 0.13 | 0.07 |
| parent_backoff20 | 0.17 | 0.02 | 0.06 | 0.17 | 0.14 | 0.09 | 0.13 | 0.07 |
| term | 0.13 | 0.02 | 0.07 | 0.12 | 0.14 | 0.08 | 0.11 | 0.06 |
| term_backoff20 | 0.14 | 0.02 | 0.07 | 0.12 | 0.14 | 0.08 | 0.12 | 0.06 |
| default_prior | 0.14 | 0.02 | 0.06 | 0.11 | 0.11 | 0.08 | 0.11 | 0.06 |
| term_root | 0.16 | 0.02 | 0.07 | 0.11 | 0.14 | 0.03 | 0.12 | 0.03 |
| term_root_backoff20 | 0.16 | 0.02 | 0.07 | 0.11 | 0.14 | 0.03 | 0.12 | 0.03 |

### Posterior probability of the truth, by stratum

| prior | holdout_seen | holdout_novel | mech_enzyme | mech_compartment | mech_temperature | temporal_novel | seen | novel |
|---|---|---|---|---|---|---|---|---|
| datasets | 120 | 120 | 72 | 96 | 36 | 144 | 300 | 288 |
| flat | 0.055 | 0.017 | 0.030 | 0.053 | 0.020 | 0.096 | 0.042 | 0.062 |
| sym0 | 0.143 | 0.009 | 0.051 | 0.138 | 0.151 | 0.078 | 0.123 | 0.052 |
| uniform symbols | 0.154 | 0.006 | 0.032 | 0.076 | 0.064 | 0.080 | 0.098 | 0.046 |
| fnprior_kn_tuned | 0.152 | 0.010 | 0.085 | 0.115 | 0.049 | 0.027 | 0.115 | 0.027 |
| fnprior_kn | 0.152 | 0.010 | 0.085 | 0.115 | 0.049 | 0.027 | 0.115 | 0.026 |
| hpy2 | 0.152 | 0.010 | 0.085 | 0.115 | 0.049 | 0.027 | 0.115 | 0.026 |
| hpy | 0.152 | 0.010 | 0.085 | 0.115 | 0.049 | 0.027 | 0.115 | 0.026 |
| hpy3_depth | 0.139 | 0.008 | 0.093 | 0.109 | 0.074 | 0.032 | 0.112 | 0.029 |
| form_ad3_depth | 0.130 | 0.000 | 0.098 | 0.117 | 0.051 | 0.035 | 0.107 | 0.029 |
| tree_ad3 | 0.130 | 0.000 | 0.098 | 0.117 | 0.051 | 0.035 | 0.107 | 0.029 |
| form_ad | 0.130 | 0.000 | 0.098 | 0.117 | 0.051 | 0.035 | 0.107 | 0.029 |
| hpy2_src | 0.140 | 0.011 | 0.098 | 0.084 | 0.015 | 0.033 | 0.102 | 0.028 |
| cf | 0.136 | 0.017 | 0.053 | 0.144 | 0.154 | 0.087 | 0.116 | 0.067 |
| position | 0.128 | 0.017 | 0.058 | 0.129 | 0.127 | 0.078 | 0.109 | 0.059 |
| position_backoff20 | 0.128 | 0.017 | 0.058 | 0.129 | 0.127 | 0.078 | 0.109 | 0.059 |
| parent | 0.121 | 0.017 | 0.045 | 0.139 | 0.138 | 0.072 | 0.107 | 0.057 |
| parent_backoff20 | 0.121 | 0.017 | 0.045 | 0.139 | 0.138 | 0.072 | 0.107 | 0.057 |
| term | 0.116 | 0.017 | 0.055 | 0.115 | 0.109 | 0.062 | 0.100 | 0.048 |
| term_backoff20 | 0.116 | 0.017 | 0.055 | 0.115 | 0.109 | 0.062 | 0.100 | 0.048 |
| default_prior | 0.120 | 0.021 | 0.042 | 0.093 | 0.089 | 0.080 | 0.091 | 0.056 |
| term_root | 0.124 | 0.017 | 0.067 | 0.111 | 0.110 | 0.042 | 0.104 | 0.039 |
| term_root_backoff20 | 0.124 | 0.017 | 0.067 | 0.111 | 0.110 | 0.042 | 0.104 | 0.039 |

### Renormalised prior mass on the truth within A_5, by (n, noise)

| prior | n=10, noise=0.02 | n=10, noise=0.1 | n=40, noise=0.02 | n=40, noise=0.1 |
|---|---|---|---|---|
| datasets | 147 | 147 | 147 | 147 |
| flat | 0.035 | 0.012 | 0.100 | 0.043 |
| sym0 | 0.155 | 0.071 | 0.258 | 0.158 |
| uniform symbols | 0.145 | 0.017 | 0.246 | 0.114 |
| fnprior_kn_tuned | 0.127 | 0.080 | 0.146 | 0.112 |
| fnprior_kn | 0.127 | 0.080 | 0.146 | 0.112 |
| hpy2 | 0.127 | 0.080 | 0.146 | 0.112 |
| hpy | 0.127 | 0.080 | 0.146 | 0.112 |
| hpy3_depth | 0.107 | 0.082 | 0.143 | 0.112 |
| form_ad3_depth | 0.112 | 0.088 | 0.128 | 0.137 |
| tree_ad3 | 0.112 | 0.088 | 0.128 | 0.137 |
| form_ad | 0.112 | 0.088 | 0.128 | 0.137 |
| hpy2_src | 0.129 | 0.071 | 0.127 | 0.092 |
| cf | 0.189 | 0.066 | 0.286 | 0.123 |
| position | 0.161 | 0.073 | 0.254 | 0.123 |
| position_backoff20 | 0.161 | 0.073 | 0.254 | 0.123 |
| parent | 0.162 | 0.061 | 0.257 | 0.115 |
| parent_backoff20 | 0.162 | 0.061 | 0.257 | 0.115 |
| term | 0.138 | 0.067 | 0.221 | 0.102 |
| term_backoff20 | 0.138 | 0.067 | 0.221 | 0.102 |
| default_prior | 0.159 | 0.026 | 0.233 | 0.097 |
| term_root | 0.143 | 0.070 | 0.215 | 0.111 |
| term_root_backoff20 | 0.143 | 0.070 | 0.215 | 0.111 |

### MAP accuracy, by (n, noise)

| prior | n=10, noise=0.02 | n=10, noise=0.1 | n=40, noise=0.02 | n=40, noise=0.1 |
|---|---|---|---|---|
| datasets | 147 | 147 | 147 | 147 |
| flat | 0.06 | 0.00 | 0.17 | 0.03 |
| sym0 | 0.07 | 0.02 | 0.21 | 0.08 |
| uniform symbols | 0.07 | 0.01 | 0.20 | 0.03 |
| fnprior_kn_tuned | 0.08 | 0.03 | 0.15 | 0.05 |
| fnprior_kn | 0.08 | 0.03 | 0.15 | 0.05 |
| hpy2 | 0.08 | 0.03 | 0.15 | 0.05 |
| hpy | 0.08 | 0.03 | 0.15 | 0.05 |
| hpy3_depth | 0.09 | 0.03 | 0.19 | 0.07 |
| form_ad3_depth | 0.07 | 0.03 | 0.16 | 0.09 |
| tree_ad3 | 0.07 | 0.03 | 0.16 | 0.09 |
| form_ad | 0.07 | 0.03 | 0.16 | 0.09 |
| hpy2_src | 0.08 | 0.02 | 0.15 | 0.05 |
| cf | 0.09 | 0.02 | 0.23 | 0.09 |
| position | 0.09 | 0.02 | 0.22 | 0.09 |
| position_backoff20 | 0.09 | 0.02 | 0.22 | 0.09 |
| parent | 0.09 | 0.03 | 0.20 | 0.09 |
| parent_backoff20 | 0.09 | 0.03 | 0.20 | 0.09 |
| term | 0.07 | 0.02 | 0.19 | 0.06 |
| term_backoff20 | 0.07 | 0.02 | 0.19 | 0.07 |
| default_prior | 0.08 | 0.01 | 0.20 | 0.05 |
| term_root | 0.07 | 0.02 | 0.16 | 0.07 |
| term_root_backoff20 | 0.07 | 0.02 | 0.16 | 0.07 |

### True forms used

| stratum | form | seen | constants | nodes |
|---|---|---|---|---|
| holdout_seen | `c0*x1**3` | yes | 1 | 5 |
| holdout_seen | `c0/(c1 + x1**c2)` | yes | 3 | 7 |
| holdout_seen | `c0*exp(c1*(c2 + x1)**2) + c3` | yes | 4 | 12 |
| holdout_seen | `c0*(c1 - exp(c2*x1))**c3 + c4` | yes | 5 | 12 |
| holdout_seen | `exp(c0*x1)` | yes | 1 | 4 |
| holdout_seen | `c0*(c1 - x1)*(c2 + x1)**c3` | yes | 4 | 11 |
| holdout_seen | `c0*exp(c2*x1)/(c1 + exp(c2*x1))` | yes | 3 | 14 |
| holdout_seen | `c0*log(c1*exp(c2*x1) + c3)` | yes | 4 | 11 |
| holdout_seen | `-c0*x1 + c0` | yes | 1 | 5 |
| holdout_seen | `c0*(c1 - x1)/(c2 + x1)` | yes | 3 | 10 |
| holdout_novel | `c0/(c1*log(x1)**3 + c2 + log(x1))` | no | 3 | 13 |
| holdout_novel | `c0 - (c1*x1**c2 + c3)**c4` | no | 5 | 11 |
| holdout_novel | `c0*exp(c1*x1**2 + c2*x1)` | no | 3 | 12 |
| holdout_novel | `c0 - (c1*x1 + c2)**c3` | no | 4 | 9 |
| holdout_novel | `c0*(c1 + x1)**c2/x1` | no | 3 | 10 |
| holdout_novel | `c0*x1**c1/(c2 + exp(c3*x1**c4))` | no | 5 | 14 |
| holdout_novel | `c0 - (c1 - exp(c2*x1))**c3` | no | 4 | 10 |
| holdout_novel | `c0*(c1 + x1)**c2*exp(c3*x1)` | no | 4 | 12 |
| holdout_novel | `(c0*log(x1) + c1)**2` | no | 2 | 8 |
| holdout_novel | `c0*exp(-c1*exp(c2*x1) + c1 + c3*x1)` | no | 4 | 15 |
| mech_enzyme | `c0*x1**2/(c1*x1 + c2 + x1**2)` | yes | 3 | 15 |
| mech_enzyme | `c0/(c1 + x1)` | yes | 2 | 5 |
| mech_enzyme | `c0*x1/(c1 + x1)` | yes | 2 | 7 |
| mech_enzyme | `c0*x1/(c1*x1 + c2 + x1**2)` | yes | 3 | 13 |
| mech_enzyme | `c0/(c1*x1 + c2 + x1**2)` | yes | 3 | 11 |
| mech_enzyme | `(c0 + c1*x1)/(c2 + x1)` | yes | 3 | 10 |
| mech_compartment | `c0 + (c1*x1 + c2)*exp(c3*x1)` | yes | 4 | 12 |
| mech_compartment | `c0*exp(c1*x1)` | yes | 2 | 6 |
| mech_compartment | `c0*exp(c1*x1) + c2*exp(c3*x1)` | yes | 4 | 13 |
| mech_compartment | `c0*x1**2*exp(c1*x1)` | no | 2 | 10 |
| mech_compartment | `c0*x1*exp(c1*x1)` | yes | 2 | 8 |
| mech_compartment | `c0*exp(c1*x1) + c2*exp(c3*x1) + c4` | yes | 5 | 15 |
| mech_compartment | `c0*x1 + c1*exp(c2*x1) + c3` | yes | 4 | 12 |
| mech_compartment | `c0*exp(c1*x1) + c2` | yes | 3 | 8 |
| mech_temperature | `c0*exp(c1/x1)` | yes | 2 | 6 |
| mech_temperature | `c0*x1*exp(c1/x1)` | no | 2 | 8 |
| mech_temperature | `c0*exp(c3/x1)/(c1 + exp(c2/x1))` | yes | 4 | 14 |
| temporal_novel | `c0 - x1**2 + x1` | no | 1 | 7 |
| temporal_novel | `c0*(c1 + x1)**3 + c2` | no | 3 | 9 |
| temporal_novel | `(c0 - x1)*(c1 + x1)` | no | 2 | 7 |
| temporal_novel | `c0*(c1 + x1**c2)**c3` | no | 4 | 9 |
| temporal_novel | `c0/(c1 + sin(c2*x1 + c3))` | no | 4 | 10 |
| temporal_novel | `c0/sqrt(x1) + c1*x1**c2` | no | 3 | 11 |
| temporal_novel | `c0 + (c1*x1 + c2)*exp(c3*x1)` | no | 4 | 12 |
| temporal_novel | `(c0 + c1*x1**8)/(c2 + x1**8)` | no | 3 | 14 |
| temporal_novel | `c0*(c1 - x1)/(c2 + exp(c3*x1)) + c4` | no | 5 | 15 |
| temporal_novel | `(c0/(c0 + x1))**c1` | no | 2 | 7 |
| temporal_novel | `x1**(7/2)/(c0 + x1**(7/2))` | no | 1 | 9 |
| temporal_novel | `c0*x1**c1/(c2 + x1) + c3` | no | 4 | 11 |

### Source weighting: equal vs pooled

P(true): mean posterior probability of the truth; log P: mean log P(true) over datasets whose true-form fit succeeded; mass: renormalised prior mass on the truth within A_5.

| prior | weighting | P(true) all | P(true) seen | P(true) novel | log P seen | log P novel | MAP seen | MAP novel | mass seen | mass novel |
|---|---|---|---|---|---|---|---|---|---|---|
| flat | - | 0.052 | 0.042 | 0.062 | -10.00 | -9.80 | 0.06 | 0.07 | 0.043 | 0.068 |
| sym0 | equal | 0.088 | 0.123 | 0.052 | -13.53 | -15.88 | 0.14 | 0.05 | 0.248 | 0.086 |
| sym0 | pooled | 0.090 | 0.127 | 0.052 | -13.42 | -16.81 | 0.13 | 0.06 | 0.257 | 0.090 |
| uniform symbols | equal | 0.072 | 0.098 | 0.046 | -19.79 | -20.48 | 0.10 | 0.05 | 0.196 | 0.085 |
| uniform symbols | pooled | 0.072 | 0.098 | 0.046 | -19.79 | -20.48 | 0.10 | 0.05 | 0.196 | 0.085 |
| fnprior_kn_tuned | equal | 0.072 | 0.115 | 0.027 | -10.14 | -13.63 | 0.14 | 0.02 | 0.192 | 0.035 |
| fnprior_kn_tuned | pooled | 0.069 | 0.112 | 0.025 | -10.56 | -13.72 | 0.13 | 0.02 | 0.198 | 0.039 |
| fnprior_kn | equal | 0.072 | 0.115 | 0.026 | -10.15 | -13.57 | 0.14 | 0.02 | 0.192 | 0.035 |
| fnprior_kn | pooled | 0.069 | 0.112 | 0.025 | -10.56 | -13.69 | 0.13 | 0.02 | 0.198 | 0.039 |
| hpy2 | equal | 0.072 | 0.115 | 0.026 | -10.14 | -13.51 | 0.14 | 0.02 | 0.192 | 0.035 |
| hpy2 | pooled | 0.069 | 0.112 | 0.024 | -10.56 | -13.71 | 0.13 | 0.02 | 0.197 | 0.039 |
| hpy | equal | 0.072 | 0.115 | 0.026 | -10.14 | -13.50 | 0.14 | 0.02 | 0.192 | 0.035 |
| hpy | pooled | 0.069 | 0.112 | 0.024 | -10.56 | -13.67 | 0.13 | 0.02 | 0.197 | 0.039 |
| hpy3_depth | equal | 0.071 | 0.112 | 0.029 | -9.03 | -15.16 | 0.16 | 0.03 | 0.178 | 0.041 |
| hpy3_depth | pooled | 0.067 | 0.110 | 0.022 | -9.70 | -15.03 | 0.13 | 0.02 | 0.199 | 0.037 |
| form_ad3_depth | equal | 0.069 | 0.107 | 0.029 | -8.59 | -17.69 | 0.14 | 0.03 | 0.185 | 0.040 |
| form_ad3_depth | pooled | 0.068 | 0.111 | 0.023 | -9.35 | -16.03 | 0.14 | 0.03 | 0.200 | 0.035 |
| tree_ad3 | equal | 0.069 | 0.107 | 0.029 | -8.59 | -17.62 | 0.14 | 0.03 | 0.185 | 0.040 |
| tree_ad3 | pooled | 0.068 | 0.111 | 0.022 | -9.35 | -16.23 | 0.14 | 0.03 | 0.200 | 0.035 |
| form_ad | equal | 0.069 | 0.107 | 0.029 | -8.59 | -17.62 | 0.14 | 0.03 | 0.185 | 0.040 |
| form_ad | pooled | 0.067 | 0.111 | 0.021 | -9.37 | -15.99 | 0.14 | 0.03 | 0.200 | 0.034 |
| hpy2_src | equal | 0.066 | 0.102 | 0.028 | -11.37 | -13.41 | 0.12 | 0.03 | 0.162 | 0.041 |
| hpy2_src | pooled | 0.073 | 0.117 | 0.028 | -11.00 | -12.60 | 0.14 | 0.02 | 0.183 | 0.035 |
| cf | equal | 0.092 | 0.116 | 0.067 | -13.87 | -19.06 | 0.14 | 0.08 | 0.235 | 0.116 |
| cf | pooled | 0.096 | 0.122 | 0.069 | -13.65 | -19.54 | 0.14 | 0.08 | 0.260 | 0.123 |
| position | equal | 0.085 | 0.109 | 0.059 | -12.96 | -18.72 | 0.13 | 0.08 | 0.223 | 0.098 |
| position | pooled | 0.091 | 0.116 | 0.064 | -12.99 | -18.99 | 0.13 | 0.08 | 0.243 | 0.106 |
| position_backoff20 | equal | 0.084 | 0.109 | 0.059 | -12.94 | -18.72 | 0.13 | 0.08 | 0.223 | 0.097 |
| position_backoff20 | pooled | 0.091 | 0.116 | 0.064 | -12.95 | -19.00 | 0.13 | 0.08 | 0.244 | 0.106 |
| parent | equal | 0.083 | 0.107 | 0.057 | -13.67 | -19.07 | 0.13 | 0.07 | 0.217 | 0.098 |
| parent | pooled | 0.089 | 0.114 | 0.062 | -13.71 | -19.41 | 0.14 | 0.07 | 0.237 | 0.107 |
| parent_backoff20 | equal | 0.083 | 0.107 | 0.057 | -13.67 | -19.08 | 0.13 | 0.07 | 0.217 | 0.098 |
| parent_backoff20 | pooled | 0.089 | 0.114 | 0.062 | -13.70 | -19.42 | 0.13 | 0.07 | 0.237 | 0.107 |
| term | equal | 0.075 | 0.100 | 0.048 | -12.91 | -18.38 | 0.11 | 0.06 | 0.201 | 0.075 |
| term | pooled | 0.084 | 0.111 | 0.056 | -12.84 | -18.60 | 0.13 | 0.07 | 0.224 | 0.085 |
| term_backoff20 | equal | 0.075 | 0.100 | 0.048 | -12.89 | -18.42 | 0.12 | 0.06 | 0.201 | 0.074 |
| term_backoff20 | pooled | 0.084 | 0.111 | 0.056 | -12.80 | -18.66 | 0.13 | 0.07 | 0.224 | 0.085 |
| default_prior | equal | 0.074 | 0.091 | 0.056 | -16.66 | -20.48 | 0.11 | 0.06 | 0.171 | 0.105 |
| default_prior | pooled | 0.074 | 0.091 | 0.056 | -16.66 | -20.48 | 0.11 | 0.06 | 0.171 | 0.105 |
| term_root | equal | 0.072 | 0.104 | 0.039 | -12.63 | -18.75 | 0.12 | 0.03 | 0.209 | 0.068 |
| term_root | pooled | 0.082 | 0.116 | 0.046 | -12.83 | -18.96 | 0.13 | 0.05 | 0.235 | 0.078 |
| term_root_backoff20 | equal | 0.072 | 0.104 | 0.039 | -12.61 | -18.84 | 0.12 | 0.03 | 0.209 | 0.068 |
| term_root_backoff20 | pooled | 0.081 | 0.116 | 0.045 | -12.79 | -19.07 | 0.13 | 0.05 | 0.236 | 0.078 |

## Design B: at most 7 constants and 25 nodes

Candidate set: the 5758 support forms of the mechanism hold-out run with at most 7 constants and 25 nodes (5707 of them in the temporal run's support, the candidate set for temporal true forms). 876 datasets: 73 true forms x 4 (n, noise) settings x 3 replicates. The true form's fit succeeded on 90.6% of datasets. Evidence: 8.0 CPU hours (GitHub Actions run 46439519095).

### True forms

| stratum | eligible distinct forms | chosen | seen | not simulable (skipped) |
|---|---|---|---|---|
| holdout_seen | 90 | 10 | 10 | 0 |
| holdout_novel | 32 | 10 | 0 | 0 |
| mech_enzyme | 15 | 15 | 8 | 0 |
| mech_compartment | 20 | 20 | 7 | 0 |
| mech_temperature | 6 | 6 | 2 | 0 |
| temporal_novel | 248 | 12 | 0 | 0 |

### How often is the truth a look-alike?

Fraction of datasets whose true form is in A_D, and the median size of A_D.

| group | datasets | truth in A_2 | median A_2 | truth in A_5 | median A_5 | truth in A_10 | median A_10 |
|---|---|---|---|---|---|---|---|
| all | 876 | 0.10 | 6 | 0.29 | 58 | 0.62 | 375 |
| holdout_seen | 120 | 0.17 | 6 | 0.43 | 74 | 0.81 | 421 |
| holdout_novel | 120 | 0.11 | 7 | 0.30 | 62 | 0.74 | 380 |
| mech_enzyme | 180 | 0.09 | 6 | 0.31 | 52 | 0.55 | 378 |
| mech_compartment | 240 | 0.08 | 6 | 0.22 | 56 | 0.66 | 347 |
| mech_temperature | 72 | 0.08 | 6 | 0.29 | 60 | 0.54 | 430 |
| temporal_novel | 144 | 0.08 | 6 | 0.24 | 52 | 0.44 | 367 |
| seen | 324 | 0.15 | 6 | 0.41 | 64 | 0.75 | 402 |
| novel | 552 | 0.07 | 6 | 0.22 | 54 | 0.55 | 362 |
| n=10, noise=0.02 | 219 | 0.08 | 7 | 0.28 | 60 | 0.63 | 402 |
| n=10, noise=0.1 | 219 | 0.04 | 8 | 0.16 | 112 | 0.52 | 748 |
| n=40, noise=0.02 | 219 | 0.22 | 5 | 0.46 | 39 | 0.73 | 207 |
| n=40, noise=0.1 | 219 | 0.06 | 6 | 0.24 | 60 | 0.62 | 388 |

### All datasets, D = 2

Truth in A_2 on 88 of 876 datasets.

| prior | family | mean rank | rank percentile | top | mass | gain | P(true) | MAP |
|---|---|---|---|---|---|---|---|---|
| flat | - | 4.60 | 0.45 | 0.09 | 0.268 | 0.00 | 0.025 | 0.04 |
| hpy3_depth | tree | 2.24 | 0.27 | 0.50 | 0.495 | 0.17 | 0.050 | 0.06 |
| sym0 | tree | 2.25 | 0.27 | 0.52 | 0.529 | 0.37 | 0.048 | 0.05 |
| fnprior_kn_tuned | tree | 2.07 | 0.23 | 0.57 | 0.520 | 0.03 | 0.047 | 0.05 |
| fnprior_kn | tree | 2.07 | 0.23 | 0.57 | 0.519 | 0.03 | 0.047 | 0.05 |
| hpy2 | tree | 2.07 | 0.23 | 0.57 | 0.519 | 0.03 | 0.047 | 0.05 |
| hpy | tree | 2.07 | 0.23 | 0.57 | 0.518 | 0.03 | 0.047 | 0.05 |
| form_ad3_depth | tree | 2.61 | 0.32 | 0.52 | 0.470 | 0.00 | 0.046 | 0.06 |
| tree_ad3 | tree | 2.61 | 0.32 | 0.52 | 0.468 | 0.00 | 0.046 | 0.06 |
| form_ad | tree | 2.64 | 0.32 | 0.52 | 0.469 | 0.00 | 0.046 | 0.06 |
| hpy2_src | tree | 2.34 | 0.27 | 0.52 | 0.508 | 0.00 | 0.044 | 0.05 |
| uniform symbols | tree | 3.08 | 0.34 | 0.34 | 0.408 | -0.12 | 0.031 | 0.03 |
| cf | pcfg | 2.29 | 0.24 | 0.49 | 0.518 | 0.05 | 0.044 | 0.05 |
| position | pcfg | 2.35 | 0.24 | 0.53 | 0.532 | 0.62 | 0.044 | 0.05 |
| position_backoff20 | pcfg | 2.32 | 0.24 | 0.53 | 0.532 | 0.62 | 0.044 | 0.05 |
| term_root | pcfg | 2.37 | 0.25 | 0.51 | 0.511 | 0.53 | 0.043 | 0.05 |
| term_root_backoff20 | pcfg | 2.35 | 0.25 | 0.52 | 0.509 | 0.53 | 0.043 | 0.05 |
| parent_backoff20 | pcfg | 2.36 | 0.25 | 0.48 | 0.509 | 0.03 | 0.042 | 0.04 |
| parent | pcfg | 2.38 | 0.25 | 0.48 | 0.509 | 0.03 | 0.042 | 0.04 |
| term | pcfg | 2.42 | 0.26 | 0.50 | 0.506 | 0.18 | 0.041 | 0.04 |
| term_backoff20 | pcfg | 2.39 | 0.26 | 0.51 | 0.505 | 0.18 | 0.041 | 0.04 |
| default_prior | pcfg | 2.54 | 0.27 | 0.45 | 0.465 | 0.00 | 0.037 | 0.04 |

### All datasets, D = 5

Truth in A_5 on 252 of 876 datasets.

| prior | family | mean rank | rank percentile | top | mass | gain | P(true) | MAP |
|---|---|---|---|---|---|---|---|---|
| flat | - | 55.99 | 0.50 | 0.00 | 0.038 | 0.00 | 0.025 | 0.04 |
| hpy3_depth | tree | 30.80 | 0.29 | 0.15 | 0.121 | -0.21 | 0.050 | 0.06 |
| sym0 | tree | 48.09 | 0.35 | 0.13 | 0.138 | -2.33 | 0.048 | 0.05 |
| fnprior_kn_tuned | tree | 31.53 | 0.29 | 0.14 | 0.108 | -1.64 | 0.047 | 0.05 |
| fnprior_kn | tree | 32.08 | 0.29 | 0.14 | 0.108 | -1.64 | 0.047 | 0.05 |
| hpy2 | tree | 32.38 | 0.29 | 0.14 | 0.108 | -1.64 | 0.047 | 0.05 |
| hpy | tree | 32.13 | 0.29 | 0.14 | 0.108 | -1.64 | 0.047 | 0.05 |
| form_ad3_depth | tree | 35.19 | 0.35 | 0.14 | 0.110 | -0.39 | 0.046 | 0.06 |
| tree_ad3 | tree | 34.99 | 0.36 | 0.14 | 0.110 | -0.39 | 0.046 | 0.06 |
| form_ad | tree | 36.89 | 0.36 | 0.14 | 0.110 | -0.39 | 0.046 | 0.06 |
| hpy2_src | tree | 33.90 | 0.31 | 0.10 | 0.098 | -2.63 | 0.044 | 0.05 |
| uniform symbols | tree | 65.60 | 0.47 | 0.06 | 0.089 | -5.70 | 0.031 | 0.03 |
| cf | pcfg | 44.45 | 0.33 | 0.10 | 0.112 | -2.44 | 0.044 | 0.05 |
| position | pcfg | 39.89 | 0.32 | 0.10 | 0.112 | -2.90 | 0.044 | 0.05 |
| position_backoff20 | pcfg | 39.31 | 0.32 | 0.10 | 0.112 | -3.01 | 0.044 | 0.05 |
| term_root | pcfg | 39.52 | 0.33 | 0.11 | 0.110 | -2.55 | 0.043 | 0.05 |
| term_root_backoff20 | pcfg | 38.72 | 0.33 | 0.11 | 0.109 | -2.89 | 0.043 | 0.05 |
| parent_backoff20 | pcfg | 42.99 | 0.33 | 0.10 | 0.106 | -2.87 | 0.042 | 0.04 |
| parent | pcfg | 43.12 | 0.33 | 0.10 | 0.106 | -2.87 | 0.042 | 0.04 |
| term | pcfg | 39.59 | 0.32 | 0.11 | 0.105 | -2.79 | 0.041 | 0.04 |
| term_backoff20 | pcfg | 38.77 | 0.32 | 0.11 | 0.104 | -3.08 | 0.041 | 0.04 |
| default_prior | pcfg | 57.62 | 0.40 | 0.07 | 0.092 | -2.95 | 0.037 | 0.04 |

### All datasets, D = 10

Truth in A_10 on 547 of 876 datasets.

| prior | family | mean rank | rank percentile | top | mass | gain | P(true) | MAP |
|---|---|---|---|---|---|---|---|---|
| flat | - | 276.25 | 0.50 | 0.00 | 0.006 | 0.00 | 0.025 | 0.04 |
| hpy3_depth | tree | 142.01 | 0.31 | 0.02 | 0.017 | -2.20 | 0.050 | 0.06 |
| sym0 | tree | 249.08 | 0.40 | 0.03 | 0.029 | -7.17 | 0.048 | 0.05 |
| fnprior_kn_tuned | tree | 145.69 | 0.30 | 0.02 | 0.018 | -3.03 | 0.047 | 0.05 |
| fnprior_kn | tree | 146.88 | 0.30 | 0.02 | 0.018 | -3.03 | 0.047 | 0.05 |
| hpy2 | tree | 147.36 | 0.30 | 0.02 | 0.018 | -3.03 | 0.047 | 0.05 |
| hpy | tree | 147.14 | 0.30 | 0.02 | 0.018 | -3.03 | 0.047 | 0.05 |
| form_ad3_depth | tree | 184.85 | 0.41 | 0.03 | 0.014 | -3.67 | 0.046 | 0.06 |
| tree_ad3 | tree | 179.79 | 0.40 | 0.03 | 0.014 | -3.68 | 0.046 | 0.06 |
| form_ad | tree | 195.93 | 0.42 | 0.03 | 0.014 | -3.68 | 0.046 | 0.06 |
| hpy2_src | tree | 166.89 | 0.34 | 0.02 | 0.014 | -3.64 | 0.044 | 0.05 |
| uniform symbols | tree | 341.94 | 0.52 | 0.01 | 0.024 | -14.23 | 0.031 | 0.03 |
| cf | pcfg | 240.22 | 0.38 | 0.02 | 0.023 | -6.50 | 0.044 | 0.05 |
| position | pcfg | 220.25 | 0.36 | 0.02 | 0.021 | -6.10 | 0.044 | 0.05 |
| position_backoff20 | pcfg | 216.33 | 0.36 | 0.02 | 0.021 | -6.10 | 0.044 | 0.05 |
| term_root | pcfg | 218.98 | 0.38 | 0.02 | 0.018 | -5.59 | 0.043 | 0.05 |
| term_root_backoff20 | pcfg | 213.01 | 0.37 | 0.02 | 0.018 | -5.59 | 0.043 | 0.05 |
| parent_backoff20 | pcfg | 228.45 | 0.37 | 0.02 | 0.020 | -6.44 | 0.042 | 0.04 |
| parent | pcfg | 230.22 | 0.37 | 0.02 | 0.020 | -6.44 | 0.042 | 0.04 |
| term | pcfg | 216.03 | 0.36 | 0.02 | 0.017 | -5.73 | 0.041 | 0.04 |
| term_backoff20 | pcfg | 210.03 | 0.36 | 0.02 | 0.017 | -5.73 | 0.041 | 0.04 |
| default_prior | pcfg | 307.29 | 0.47 | 0.02 | 0.023 | -9.00 | 0.037 | 0.04 |

### Renormalised prior mass on the truth within A_5, by stratum

| prior | holdout_seen | holdout_novel | mech_enzyme | mech_compartment | mech_temperature | temporal_novel | seen | novel |
|---|---|---|---|---|---|---|---|---|
| datasets | 120 | 120 | 180 | 240 | 72 | 144 | 324 | 552 |
| flat | 0.025 | 0.065 | 0.044 | 0.035 | 0.029 | 0.030 | 0.026 | 0.051 |
| hpy3_depth | 0.176 | 0.011 | 0.126 | 0.142 | 0.101 | 0.124 | 0.173 | 0.063 |
| sym0 | 0.188 | 0.020 | 0.089 | 0.229 | 0.241 | 0.059 | 0.235 | 0.030 |
| fnprior_kn_tuned | 0.164 | 0.014 | 0.127 | 0.144 | 0.018 | 0.087 | 0.166 | 0.043 |
| fnprior_kn | 0.164 | 0.014 | 0.127 | 0.144 | 0.018 | 0.087 | 0.166 | 0.043 |
| hpy2 | 0.164 | 0.014 | 0.127 | 0.144 | 0.018 | 0.087 | 0.166 | 0.043 |
| hpy | 0.164 | 0.014 | 0.127 | 0.144 | 0.018 | 0.087 | 0.166 | 0.043 |
| form_ad3_depth | 0.194 | 0.000 | 0.124 | 0.112 | 0.045 | 0.114 | 0.164 | 0.051 |
| tree_ad3 | 0.194 | 0.000 | 0.124 | 0.112 | 0.045 | 0.114 | 0.164 | 0.051 |
| form_ad | 0.194 | 0.000 | 0.124 | 0.112 | 0.045 | 0.114 | 0.164 | 0.051 |
| hpy2_src | 0.169 | 0.008 | 0.130 | 0.092 | 0.002 | 0.097 | 0.148 | 0.042 |
| uniform symbols | 0.227 | 0.041 | 0.042 | 0.069 | 0.092 | 0.036 | 0.145 | 0.027 |
| cf | 0.176 | 0.021 | 0.053 | 0.212 | 0.176 | 0.010 | 0.194 | 0.021 |
| position | 0.186 | 0.024 | 0.071 | 0.212 | 0.103 | 0.010 | 0.198 | 0.018 |
| position_backoff20 | 0.186 | 0.024 | 0.071 | 0.212 | 0.103 | 0.008 | 0.198 | 0.017 |
| term_root | 0.208 | 0.027 | 0.082 | 0.181 | 0.070 | 0.007 | 0.195 | 0.016 |
| term_root_backoff20 | 0.208 | 0.027 | 0.082 | 0.181 | 0.070 | 0.003 | 0.195 | 0.014 |
| parent_backoff20 | 0.167 | 0.026 | 0.046 | 0.215 | 0.140 | 0.008 | 0.188 | 0.017 |
| parent | 0.167 | 0.026 | 0.046 | 0.215 | 0.140 | 0.008 | 0.188 | 0.017 |
| term | 0.196 | 0.023 | 0.060 | 0.190 | 0.078 | 0.010 | 0.187 | 0.014 |
| term_backoff20 | 0.196 | 0.023 | 0.060 | 0.190 | 0.078 | 0.004 | 0.187 | 0.012 |
| default_prior | 0.213 | 0.059 | 0.030 | 0.106 | 0.102 | 0.020 | 0.149 | 0.031 |

### Mean rank of the truth within A_5, by stratum

| prior | holdout_seen | holdout_novel | mech_enzyme | mech_compartment | mech_temperature | temporal_novel | seen | novel |
|---|---|---|---|---|---|---|---|---|
| datasets | 120 | 120 | 180 | 240 | 72 | 144 | 324 | 552 |
| flat | 52.75 | 74.85 | 71.95 | 36.32 | 53.55 | 46.87 | 58.17 | 53.59 |
| hpy3_depth | 8.58 | 110.83 | 25.39 | 19.02 | 11.36 | 19.35 | 10.95 | 52.64 |
| sym0 | 18.80 | 117.94 | 90.00 | 19.11 | 8.21 | 19.71 | 30.85 | 67.06 |
| fnprior_kn_tuned | 12.44 | 105.06 | 27.54 | 17.72 | 15.55 | 20.85 | 13.81 | 51.02 |
| fnprior_kn | 12.44 | 108.75 | 27.54 | 17.74 | 15.55 | 20.97 | 13.81 | 52.17 |
| hpy2 | 12.44 | 110.83 | 27.59 | 17.74 | 15.55 | 20.94 | 13.81 | 52.81 |
| hpy | 12.44 | 108.97 | 27.59 | 17.75 | 15.55 | 21.00 | 13.81 | 52.27 |
| form_ad3_depth | 8.60 | 120.44 | 30.70 | 21.17 | 18.64 | 25.09 | 10.58 | 62.27 |
| tree_ad3 | 8.60 | 120.47 | 29.25 | 20.72 | 18.74 | 26.62 | 10.60 | 61.83 |
| form_ad | 8.60 | 125.75 | 35.05 | 20.42 | 19.74 | 25.38 | 10.58 | 65.83 |
| hpy2_src | 14.71 | 113.31 | 23.82 | 21.36 | 24.21 | 21.32 | 16.25 | 53.33 |
| uniform symbols | 34.74 | 133.15 | 109.24 | 30.93 | 32.62 | 43.76 | 50.94 | 81.72 |
| cf | 17.03 | 113.57 | 72.62 | 18.46 | 8.45 | 29.57 | 24.50 | 66.40 |
| position | 11.88 | 110.31 | 58.10 | 18.18 | 10.55 | 30.18 | 17.64 | 64.37 |
| position_backoff20 | 11.73 | 109.72 | 55.85 | 18.09 | 10.74 | 30.38 | 17.39 | 63.42 |
| term_root | 11.04 | 108.36 | 53.79 | 21.31 | 10.93 | 32.71 | 16.58 | 64.75 |
| term_root_backoff20 | 10.98 | 106.36 | 51.15 | 21.31 | 10.98 | 33.29 | 16.45 | 63.20 |
| parent_backoff20 | 13.37 | 111.53 | 69.23 | 17.57 | 9.79 | 32.62 | 21.78 | 66.32 |
| parent | 13.28 | 111.58 | 69.73 | 17.67 | 9.83 | 32.68 | 21.82 | 66.55 |
| term | 11.32 | 108.58 | 55.06 | 19.56 | 12.26 | 32.38 | 16.91 | 64.53 |
| term_backoff20 | 11.11 | 106.92 | 52.35 | 19.41 | 12.12 | 33.24 | 16.55 | 63.22 |
| default_prior | 27.69 | 123.22 | 102.13 | 26.51 | 15.76 | 34.94 | 43.81 | 72.80 |

### MAP accuracy (posterior mode = truth), by stratum

| prior | holdout_seen | holdout_novel | mech_enzyme | mech_compartment | mech_temperature | temporal_novel | seen | novel |
|---|---|---|---|---|---|---|---|---|
| datasets | 120 | 120 | 180 | 240 | 72 | 144 | 324 | 552 |
| flat | 0.06 | 0.03 | 0.04 | 0.03 | 0.01 | 0.04 | 0.04 | 0.03 |
| hpy3_depth | 0.14 | 0.00 | 0.04 | 0.07 | 0.04 | 0.05 | 0.13 | 0.02 |
| sym0 | 0.13 | 0.01 | 0.03 | 0.06 | 0.06 | 0.03 | 0.12 | 0.01 |
| fnprior_kn_tuned | 0.12 | 0.01 | 0.05 | 0.07 | 0.03 | 0.03 | 0.11 | 0.02 |
| fnprior_kn | 0.12 | 0.01 | 0.05 | 0.07 | 0.03 | 0.03 | 0.11 | 0.02 |
| hpy2 | 0.12 | 0.01 | 0.05 | 0.07 | 0.03 | 0.03 | 0.11 | 0.02 |
| hpy | 0.12 | 0.01 | 0.05 | 0.07 | 0.03 | 0.03 | 0.11 | 0.02 |
| form_ad3_depth | 0.15 | 0.00 | 0.05 | 0.07 | 0.03 | 0.05 | 0.13 | 0.02 |
| tree_ad3 | 0.15 | 0.00 | 0.05 | 0.07 | 0.03 | 0.05 | 0.13 | 0.02 |
| form_ad | 0.15 | 0.00 | 0.05 | 0.07 | 0.03 | 0.05 | 0.13 | 0.02 |
| hpy2_src | 0.14 | 0.01 | 0.04 | 0.06 | 0.00 | 0.05 | 0.11 | 0.02 |
| uniform symbols | 0.14 | 0.00 | 0.02 | 0.02 | 0.01 | 0.02 | 0.08 | 0.01 |
| cf | 0.12 | 0.01 | 0.02 | 0.07 | 0.04 | 0.02 | 0.11 | 0.01 |
| position | 0.12 | 0.01 | 0.02 | 0.07 | 0.03 | 0.01 | 0.10 | 0.01 |
| position_backoff20 | 0.12 | 0.01 | 0.02 | 0.07 | 0.03 | 0.01 | 0.10 | 0.01 |
| term_root | 0.13 | 0.01 | 0.04 | 0.07 | 0.03 | 0.00 | 0.12 | 0.01 |
| term_root_backoff20 | 0.13 | 0.01 | 0.04 | 0.07 | 0.03 | 0.00 | 0.12 | 0.01 |
| parent_backoff20 | 0.12 | 0.01 | 0.02 | 0.07 | 0.04 | 0.00 | 0.10 | 0.01 |
| parent | 0.12 | 0.01 | 0.02 | 0.07 | 0.04 | 0.00 | 0.10 | 0.01 |
| term | 0.12 | 0.01 | 0.02 | 0.07 | 0.03 | 0.00 | 0.10 | 0.01 |
| term_backoff20 | 0.12 | 0.01 | 0.02 | 0.07 | 0.03 | 0.00 | 0.10 | 0.01 |
| default_prior | 0.16 | 0.01 | 0.02 | 0.04 | 0.03 | 0.02 | 0.09 | 0.01 |

### Posterior probability of the truth, by stratum

| prior | holdout_seen | holdout_novel | mech_enzyme | mech_compartment | mech_temperature | temporal_novel | seen | novel |
|---|---|---|---|---|---|---|---|---|
| datasets | 120 | 120 | 180 | 240 | 72 | 144 | 324 | 552 |
| flat | 0.037 | 0.032 | 0.022 | 0.022 | 0.010 | 0.024 | 0.027 | 0.023 |
| hpy3_depth | 0.120 | 0.003 | 0.043 | 0.054 | 0.036 | 0.039 | 0.105 | 0.018 |
| sym0 | 0.122 | 0.005 | 0.027 | 0.059 | 0.054 | 0.027 | 0.109 | 0.012 |
| fnprior_kn_tuned | 0.116 | 0.005 | 0.043 | 0.055 | 0.022 | 0.028 | 0.102 | 0.014 |
| fnprior_kn | 0.116 | 0.005 | 0.043 | 0.055 | 0.022 | 0.028 | 0.102 | 0.014 |
| hpy2 | 0.116 | 0.005 | 0.043 | 0.055 | 0.022 | 0.028 | 0.102 | 0.014 |
| hpy | 0.116 | 0.005 | 0.043 | 0.055 | 0.022 | 0.028 | 0.102 | 0.014 |
| form_ad3_depth | 0.121 | 0.000 | 0.042 | 0.049 | 0.021 | 0.035 | 0.095 | 0.017 |
| tree_ad3 | 0.121 | 0.000 | 0.042 | 0.049 | 0.021 | 0.035 | 0.095 | 0.017 |
| form_ad | 0.121 | 0.000 | 0.042 | 0.049 | 0.021 | 0.035 | 0.096 | 0.017 |
| hpy2_src | 0.118 | 0.004 | 0.045 | 0.044 | 0.006 | 0.032 | 0.093 | 0.015 |
| uniform symbols | 0.128 | 0.009 | 0.013 | 0.019 | 0.016 | 0.015 | 0.069 | 0.008 |
| cf | 0.120 | 0.005 | 0.018 | 0.062 | 0.049 | 0.014 | 0.100 | 0.012 |
| position | 0.119 | 0.007 | 0.026 | 0.061 | 0.039 | 0.010 | 0.102 | 0.010 |
| position_backoff20 | 0.119 | 0.007 | 0.026 | 0.061 | 0.039 | 0.009 | 0.102 | 0.010 |
| term_root | 0.121 | 0.007 | 0.033 | 0.055 | 0.035 | 0.004 | 0.102 | 0.008 |
| term_root_backoff20 | 0.122 | 0.007 | 0.033 | 0.055 | 0.035 | 0.002 | 0.102 | 0.008 |
| parent_backoff20 | 0.116 | 0.008 | 0.015 | 0.063 | 0.045 | 0.004 | 0.098 | 0.009 |
| parent | 0.116 | 0.008 | 0.015 | 0.063 | 0.045 | 0.004 | 0.098 | 0.009 |
| term | 0.123 | 0.007 | 0.023 | 0.057 | 0.036 | 0.004 | 0.099 | 0.008 |
| term_backoff20 | 0.123 | 0.007 | 0.023 | 0.057 | 0.036 | 0.002 | 0.099 | 0.007 |
| default_prior | 0.133 | 0.015 | 0.015 | 0.033 | 0.028 | 0.016 | 0.080 | 0.012 |

### Renormalised prior mass on the truth within A_5, by (n, noise)

| prior | n=10, noise=0.02 | n=10, noise=0.1 | n=40, noise=0.02 | n=40, noise=0.1 |
|---|---|---|---|---|
| datasets | 219 | 219 | 219 | 219 |
| flat | 0.024 | 0.010 | 0.057 | 0.038 |
| hpy3_depth | 0.104 | 0.056 | 0.159 | 0.111 |
| sym0 | 0.126 | 0.043 | 0.194 | 0.107 |
| fnprior_kn_tuned | 0.090 | 0.048 | 0.148 | 0.093 |
| fnprior_kn | 0.090 | 0.048 | 0.148 | 0.093 |
| hpy2 | 0.090 | 0.048 | 0.148 | 0.093 |
| hpy | 0.090 | 0.048 | 0.148 | 0.093 |
| form_ad3_depth | 0.092 | 0.061 | 0.139 | 0.110 |
| tree_ad3 | 0.092 | 0.061 | 0.139 | 0.110 |
| form_ad | 0.092 | 0.061 | 0.139 | 0.110 |
| hpy2_src | 0.088 | 0.066 | 0.126 | 0.078 |
| uniform symbols | 0.062 | 0.050 | 0.130 | 0.069 |
| cf | 0.098 | 0.027 | 0.165 | 0.083 |
| position | 0.096 | 0.028 | 0.166 | 0.086 |
| position_backoff20 | 0.096 | 0.028 | 0.166 | 0.085 |
| term_root | 0.092 | 0.038 | 0.161 | 0.081 |
| term_root_backoff20 | 0.092 | 0.038 | 0.161 | 0.080 |
| parent_backoff20 | 0.093 | 0.020 | 0.159 | 0.081 |
| parent | 0.093 | 0.020 | 0.159 | 0.081 |
| term | 0.086 | 0.026 | 0.157 | 0.080 |
| term_backoff20 | 0.086 | 0.026 | 0.156 | 0.078 |
| default_prior | 0.067 | 0.050 | 0.138 | 0.065 |

### MAP accuracy, by (n, noise)

| prior | n=10, noise=0.02 | n=10, noise=0.1 | n=40, noise=0.02 | n=40, noise=0.1 |
|---|---|---|---|---|
| datasets | 219 | 219 | 219 | 219 |
| flat | 0.02 | 0.01 | 0.11 | 0.01 |
| hpy3_depth | 0.05 | 0.02 | 0.14 | 0.04 |
| sym0 | 0.05 | 0.01 | 0.12 | 0.03 |
| fnprior_kn_tuned | 0.04 | 0.02 | 0.12 | 0.04 |
| fnprior_kn | 0.04 | 0.02 | 0.12 | 0.04 |
| hpy2 | 0.04 | 0.02 | 0.12 | 0.04 |
| hpy | 0.04 | 0.02 | 0.12 | 0.04 |
| form_ad3_depth | 0.05 | 0.02 | 0.12 | 0.05 |
| tree_ad3 | 0.05 | 0.02 | 0.12 | 0.05 |
| form_ad | 0.05 | 0.02 | 0.12 | 0.05 |
| hpy2_src | 0.05 | 0.01 | 0.12 | 0.03 |
| uniform symbols | 0.02 | 0.01 | 0.08 | 0.02 |
| cf | 0.04 | 0.01 | 0.12 | 0.03 |
| position | 0.04 | 0.01 | 0.11 | 0.03 |
| position_backoff20 | 0.04 | 0.01 | 0.11 | 0.03 |
| term_root | 0.04 | 0.01 | 0.11 | 0.03 |
| term_root_backoff20 | 0.04 | 0.01 | 0.11 | 0.03 |
| parent_backoff20 | 0.03 | 0.01 | 0.11 | 0.03 |
| parent | 0.03 | 0.01 | 0.11 | 0.03 |
| term | 0.04 | 0.01 | 0.10 | 0.03 |
| term_backoff20 | 0.04 | 0.01 | 0.10 | 0.03 |
| default_prior | 0.03 | 0.01 | 0.11 | 0.02 |

### True forms used

| stratum | form | seen | constants | nodes |
|---|---|---|---|---|
| holdout_seen | `c0*x1/(c1 + x1)` | yes | 2 | 7 |
| holdout_seen | `c0*x1**c1/(c2 + x1**c1) + c3` | yes | 4 | 13 |
| holdout_seen | `c0*exp(c1*x1**c2) + c3` | yes | 4 | 10 |
| holdout_seen | `c0 - x1` | yes | 1 | 3 |
| holdout_seen | `x1**c0*(c1*x1 + c2)` | yes | 3 | 9 |
| holdout_seen | `-c0*exp(c1*x1) + c0` | yes | 2 | 8 |
| holdout_seen | `c0*(c1 - exp(c2*x1))**c3 + c4` | yes | 5 | 12 |
| holdout_seen | `c0*(c1 + x1)**c2` | yes | 3 | 7 |
| holdout_seen | `c0*log(x1) + c1` | yes | 2 | 6 |
| holdout_seen | `c0*exp(c2*x1)/(c1 + exp(c2*x1)) + c3` | yes | 4 | 16 |
| holdout_novel | `-c0*sin(c1*x1 + c2) + c0` | no | 3 | 10 |
| holdout_novel | `(c0 + c1*x1)*(c2 + x1)**c3` | no | 4 | 11 |
| holdout_novel | `c0*exp(c0*c2 - c0*x1)/(c1 + exp(exp(c0*c2 - c0*x1)))` | no | 3 | 23 |
| holdout_novel | `c0*(c1 + x1)**c2/x1` | no | 3 | 10 |
| holdout_novel | `c0*x1 + c1*exp(c2*x1**c3)` | no | 4 | 12 |
| holdout_novel | `c0*x1 + c1*exp(c2*x1)` | no | 3 | 10 |
| holdout_novel | `c0 + exp(c2*x1)/(c1 + exp(c2*x1))` | no | 3 | 14 |
| holdout_novel | `c0*x1**c1/(c2 + exp(c3*x1**c4))` | no | 5 | 14 |
| holdout_novel | `c0 - (c1*x1**c2 + c3)**c4` | no | 5 | 11 |
| holdout_novel | `(c0 + exp(c1*x1))/(c2*exp(c1*x1) + c3 + exp(-c1*x1))` | no | 4 | 23 |
| mech_enzyme | `(c0*x1**3 + c1)/(c2*x1**2 + c3*x1 + c4 + x1**3)` | no | 5 | 24 |
| mech_enzyme | `c0*x1**3/(c1*x1**2 + c2*x1 + c3 + x1**3)` | no | 4 | 21 |
| mech_enzyme | `c0*x1**2/(c1*x1**2 + c2*x1 + c3 + x1**3)` | no | 4 | 21 |
| mech_enzyme | `(c0*x1**2 + c1)/(c2*x1 + c3 + x1**2)` | yes | 4 | 18 |
| mech_enzyme | `c0*x1**2/(c1*x1 + c2 + x1**2)` | yes | 3 | 15 |
| mech_enzyme | `c0*x1/(c1 + x1)` | yes | 2 | 7 |
| mech_enzyme | `(c0*x1 + c1)/(c2*x1 + c3 + x1**2)` | yes | 4 | 16 |
| mech_enzyme | `c0*x1/(c1*x1**2 + c2*x1 + c3 + x1**3)` | no | 4 | 19 |
| mech_enzyme | `(c0*x1 + c1)/(c2*x1**2 + c3*x1 + c4 + x1**3)` | no | 5 | 22 |
| mech_enzyme | `c0/(c1 + x1)` | yes | 2 | 5 |
| mech_enzyme | `(c0*x1**2 + c1)/(c2*x1**2 + c3*x1 + c4 + x1**3)` | no | 5 | 24 |
| mech_enzyme | `c0*x1/(c1*x1 + c2 + x1**2)` | yes | 3 | 13 |
| mech_enzyme | `c0/(c1*x1**2 + c2*x1 + c3 + x1**3)` | no | 4 | 17 |
| mech_enzyme | `c0/(c1*x1 + c2 + x1**2)` | yes | 3 | 11 |
| mech_enzyme | `(c0 + c1*x1)/(c2 + x1)` | yes | 3 | 10 |
| mech_compartment | `c0 + c1*exp(c2*x1) + c3*exp(c4*x1) + c5*exp(c6*x1)` | no | 7 | 22 |
| mech_compartment | `c0*exp(c1*x1) + c5*exp(c6*x1) + (c2 + c3*x1)*exp(c4*x1)` | no | 7 | 24 |
| mech_compartment | `c0 + c1*x1 + (c2 + c3*x1 + c4*x1**2)*exp(c5*x1)` | no | 6 | 22 |
| mech_compartment | `c0 + (c1*x1 + c2)*exp(c3*x1)` | yes | 4 | 12 |
| mech_compartment | `c0*exp(c1*x1) + c2*exp(c3*x1) + c4*exp(c5*x1)` | no | 6 | 20 |
| mech_compartment | `c0*x1 + c1 + (c2*x1 + c3)*exp(c4*x1)` | no | 5 | 16 |
| mech_compartment | `c0*exp(c1*x1) + c2` | yes | 3 | 8 |
| mech_compartment | `c0*x1 + c1*exp(c2*x1) + c3` | yes | 4 | 12 |
| mech_compartment | `c0*exp(c1*x1)` | yes | 2 | 6 |
| mech_compartment | `c0*x1*exp(c1*x1)` | yes | 2 | 8 |
| mech_compartment | `c0*x1**2*exp(c1*x1)` | no | 2 | 10 |
| mech_compartment | `c0*exp(c1*x1) + c2*exp(c3*x1)` | yes | 4 | 13 |
| mech_compartment | `c0 + (c1*x1**2 + c2*x1 + c3)*exp(c4*x1)` | no | 5 | 18 |
| mech_compartment | `c0*exp(c1*x1) + (c2*x1 + c3)*exp(c4*x1)` | no | 5 | 17 |
| mech_compartment | `c0*exp(c1*x1) + c2*exp(c3*x1) + c4` | yes | 5 | 15 |
| mech_compartment | `c0*exp(c1*x1) + (c2 + c3*x1 + c4*x1**2)*exp(c5*x1)` | no | 6 | 23 |
| mech_compartment | `c3*exp(c4*x1) + c5*exp(c6*x1) + (c0 + c1*x1)*exp(c2*x1)` | no | 7 | 24 |
| mech_compartment | `c0 + c1*x1 + c2*exp(c3*x1) + c4*exp(c5*x1)` | no | 6 | 19 |
| mech_compartment | `c0 + c4*exp(c5*x1) + (c1 + c2*x1)*exp(c3*x1)` | no | 6 | 19 |
| mech_compartment | `c0 + c1*exp(c2*x1) + (c3 + c4*x1)*exp(c5*x1)` | no | 6 | 19 |
| mech_temperature | `c2*x1*exp(c0/x1)/(c1*exp(c5/x1) + c3 + exp(c4/x1))` | no | 6 | 23 |
| mech_temperature | `c0*exp(c1/x1)` | yes | 2 | 6 |
| mech_temperature | `c0*exp(c3/x1)/(c1 + exp(c2/x1))` | yes | 4 | 14 |
| mech_temperature | `c2*exp(c0/x1)/(c1*exp(c5/x1) + c3 + exp(c4/x1))` | no | 6 | 21 |
| mech_temperature | `c0*x1*exp(c1/x1)` | no | 2 | 8 |
| mech_temperature | `c0*x1*exp(c3/x1)/(c1 + exp(c2/x1))` | no | 4 | 16 |
| temporal_novel | `c0*(c1 + x1)/(c2 + exp(c5*x1)) + c3*exp(c4*x1)` | no | 6 | 20 |
| temporal_novel | `c4*(c1 + 1/(c5 + exp(c0*x1)))*(exp(c2*(c3 + x1)) + exp(-c2*x1))` | no | 6 | 25 |
| temporal_novel | `(c0 + c1*exp(c2*x1))/(c3 - x1)` | no | 4 | 13 |
| temporal_novel | `(c0/(c0 + x1))**c1` | no | 2 | 7 |
| temporal_novel | `c0*exp(c2/(c1 + x1))/(c1 + x1)**(3/2)` | no | 3 | 14 |
| temporal_novel | `c0*exp(c1*(c2 + x1)**c3)` | no | 4 | 10 |
| temporal_novel | `c0*exp(c3*x1)/(c1 + exp(c2*x1))**4` | no | 4 | 15 |
| temporal_novel | `c0*exp(c1*log(c2*x1 + c3)**2) + c4` | no | 5 | 15 |
| temporal_novel | `c0*(c4 + c5*exp(c6*x1))/(c0 + c1*exp(c2*x1) + exp(c3*x1))` | no | 7 | 25 |
| temporal_novel | `c0*x1/(c5 + exp(c1*x1)) + c2*x1/(c6 + exp(c3*x1)) + c4` | no | 7 | 23 |
| temporal_novel | `(c0 + c1*x1)*(c2 + x1)/(c3*(c2 + x1) + x1)` | no | 4 | 18 |
| temporal_novel | `c0/sqrt(x1) + c1` | no | 2 | 7 |

### Source weighting: equal vs pooled

P(true): mean posterior probability of the truth; log P: mean log P(true) over datasets whose true-form fit succeeded; mass: renormalised prior mass on the truth within A_5.

| prior | weighting | P(true) all | P(true) seen | P(true) novel | log P seen | log P novel | MAP seen | MAP novel | mass seen | mass novel |
|---|---|---|---|---|---|---|---|---|---|---|
| flat | - | 0.025 | 0.027 | 0.023 | -11.11 | -19.59 | 0.04 | 0.03 | 0.026 | 0.051 |
| hpy3_depth | equal | 0.050 | 0.105 | 0.018 | -9.96 | -27.36 | 0.13 | 0.02 | 0.173 | 0.063 |
| hpy3_depth | pooled | 0.047 | 0.102 | 0.014 | -10.64 | -27.49 | 0.12 | 0.02 | 0.191 | 0.047 |
| sym0 | equal | 0.048 | 0.109 | 0.012 | -14.50 | -34.19 | 0.12 | 0.01 | 0.235 | 0.030 |
| sym0 | pooled | 0.049 | 0.114 | 0.011 | -14.63 | -34.24 | 0.12 | 0.01 | 0.254 | 0.029 |
| fnprior_kn_tuned | equal | 0.047 | 0.102 | 0.014 | -10.84 | -27.04 | 0.11 | 0.02 | 0.166 | 0.043 |
| fnprior_kn_tuned | pooled | 0.045 | 0.103 | 0.011 | -11.06 | -27.12 | 0.11 | 0.01 | 0.188 | 0.034 |
| fnprior_kn | equal | 0.047 | 0.102 | 0.014 | -10.85 | -27.00 | 0.11 | 0.02 | 0.166 | 0.043 |
| fnprior_kn | pooled | 0.045 | 0.103 | 0.011 | -11.06 | -27.09 | 0.11 | 0.01 | 0.188 | 0.034 |
| hpy2 | equal | 0.047 | 0.102 | 0.014 | -10.85 | -27.09 | 0.11 | 0.02 | 0.166 | 0.043 |
| hpy2 | pooled | 0.045 | 0.103 | 0.011 | -11.06 | -27.12 | 0.11 | 0.01 | 0.188 | 0.034 |
| hpy | equal | 0.047 | 0.102 | 0.014 | -10.84 | -27.01 | 0.11 | 0.02 | 0.166 | 0.043 |
| hpy | pooled | 0.045 | 0.103 | 0.011 | -11.05 | -27.13 | 0.12 | 0.01 | 0.188 | 0.034 |
| form_ad3_depth | equal | 0.046 | 0.095 | 0.017 | -9.80 | -30.72 | 0.13 | 0.02 | 0.164 | 0.051 |
| form_ad3_depth | pooled | 0.043 | 0.095 | 0.013 | -10.58 | -28.61 | 0.11 | 0.02 | 0.171 | 0.047 |
| tree_ad3 | equal | 0.046 | 0.095 | 0.017 | -9.80 | -29.73 | 0.13 | 0.02 | 0.164 | 0.051 |
| tree_ad3 | pooled | 0.043 | 0.095 | 0.013 | -10.56 | -27.79 | 0.11 | 0.02 | 0.171 | 0.047 |
| form_ad | equal | 0.046 | 0.096 | 0.017 | -9.80 | -31.89 | 0.13 | 0.02 | 0.164 | 0.051 |
| form_ad | pooled | 0.043 | 0.095 | 0.013 | -10.59 | -29.86 | 0.11 | 0.02 | 0.171 | 0.044 |
| hpy2_src | equal | 0.044 | 0.093 | 0.015 | -11.82 | -28.42 | 0.11 | 0.02 | 0.148 | 0.042 |
| hpy2_src | pooled | 0.047 | 0.104 | 0.014 | -11.55 | -27.96 | 0.12 | 0.02 | 0.177 | 0.037 |
| uniform symbols | equal | 0.031 | 0.069 | 0.008 | -20.75 | -46.03 | 0.08 | 0.01 | 0.145 | 0.027 |
| uniform symbols | pooled | 0.031 | 0.069 | 0.008 | -20.75 | -46.03 | 0.08 | 0.01 | 0.145 | 0.027 |
| cf | equal | 0.044 | 0.100 | 0.012 | -13.97 | -35.21 | 0.11 | 0.01 | 0.194 | 0.021 |
| cf | pooled | 0.047 | 0.107 | 0.013 | -13.87 | -34.92 | 0.11 | 0.01 | 0.221 | 0.026 |
| position | equal | 0.044 | 0.102 | 0.010 | -12.94 | -33.67 | 0.10 | 0.01 | 0.198 | 0.018 |
| position | pooled | 0.048 | 0.111 | 0.011 | -12.98 | -33.49 | 0.12 | 0.01 | 0.230 | 0.024 |
| position_backoff20 | equal | 0.044 | 0.102 | 0.010 | -12.93 | -33.68 | 0.10 | 0.01 | 0.198 | 0.017 |
| position_backoff20 | pooled | 0.048 | 0.111 | 0.011 | -12.97 | -33.49 | 0.12 | 0.01 | 0.230 | 0.023 |
| term_root | equal | 0.043 | 0.102 | 0.008 | -12.66 | -33.89 | 0.12 | 0.01 | 0.195 | 0.016 |
| term_root | pooled | 0.046 | 0.106 | 0.010 | -12.95 | -33.87 | 0.13 | 0.01 | 0.218 | 0.023 |
| term_root_backoff20 | equal | 0.043 | 0.102 | 0.008 | -12.65 | -33.89 | 0.12 | 0.01 | 0.195 | 0.014 |
| term_root_backoff20 | pooled | 0.045 | 0.106 | 0.009 | -12.92 | -33.90 | 0.12 | 0.01 | 0.219 | 0.020 |
| parent_backoff20 | equal | 0.042 | 0.098 | 0.009 | -13.63 | -34.55 | 0.10 | 0.01 | 0.188 | 0.017 |
| parent_backoff20 | pooled | 0.045 | 0.105 | 0.009 | -13.69 | -34.44 | 0.10 | 0.01 | 0.215 | 0.021 |
| parent | equal | 0.042 | 0.098 | 0.009 | -13.63 | -34.56 | 0.10 | 0.01 | 0.188 | 0.017 |
| parent | pooled | 0.045 | 0.105 | 0.009 | -13.69 | -34.45 | 0.10 | 0.01 | 0.216 | 0.021 |
| term | equal | 0.041 | 0.099 | 0.008 | -12.81 | -33.59 | 0.10 | 0.01 | 0.187 | 0.014 |
| term | pooled | 0.045 | 0.105 | 0.010 | -12.80 | -33.33 | 0.11 | 0.01 | 0.214 | 0.026 |
| term_backoff20 | equal | 0.041 | 0.099 | 0.007 | -12.81 | -33.62 | 0.10 | 0.01 | 0.187 | 0.012 |
| term_backoff20 | pooled | 0.045 | 0.106 | 0.009 | -12.78 | -33.37 | 0.11 | 0.01 | 0.214 | 0.022 |
| default_prior | equal | 0.037 | 0.080 | 0.012 | -16.72 | -40.37 | 0.09 | 0.01 | 0.149 | 0.031 |
| default_prior | pooled | 0.037 | 0.080 | 0.012 | -16.72 | -40.37 | 0.09 | 0.01 | 0.149 | 0.031 |

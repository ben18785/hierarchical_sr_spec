# Prior wash-out: how quickly do data overrule the learned prior?

A reviewer may worry that a prior trained on published forms encodes publication convention. This test measures the cost of that convention in observations. True forms are real corpus forms chosen by their tree_ad3 log P (low, middle and high bands among the 687 eligible real forms); for each, constants are drawn and one long dataset is simulated per noise level and replicate, and the first n points are the data at size n. Every candidate of the look-alike candidate set (design A) is scored by its Laplace log evidence at each n, and the posterior over the candidate set is computed under each learned prior, the symbol baseline sym0 and the flat prior (hsr.washout; .github/workflows/washout.yml). All priors are renormalised over the candidate set, so they are proper; tempering P^tau / Z (tau = 0 flat, 1 the prior) is the user's dial on prior influence.

n_half: the sample size from which the truth's posterior probability stays above 0.5 (interpolated in log n between grid sizes; '>500' never by n = 500). n_MAP: the grid size from which the truth stays the posterior mode. Evidence rival: the evidence-only posterior mode at the largest n where it is not the truth (the form the truth overtakes last). Prior log-odds against the truth: log P(rival) - log P(truth) under the prior (positive: the prior prefers the rival). Ratios and differences of n count a '>500' as 1000 and are medians over trajectories, paired on the same data.

## Design

Candidates: 5134 (look-alike design A, at most 5 constants). True forms: 40; noise levels 0.02, 0.1, 0.3 (sd = noise x range of the curve); 3 replicates (fresh constants and noise); 360 trajectories; sizes n = 5, 10, 20, 50, 100, 200, 500. Priors: tree_ad3, form_ad3_depth, hpy3_depth, hpy2, fnprior_kn, sym0 (run mechholdout_equal, trained on all training sources). Evidence: 4.5 CPU h at n <= 50 (every candidate) + 11.5 CPU h at n >= 100 (screened candidates); GitHub Actions run 46654198519.

| stratum | tree_ad3 quantile band | log P range | eligible (novel) | chosen | novel chosen | not simulable |
|---|---|---|---|---|---|---|
| low | 0-0.2 | -26.7 to -12.5 | 138 (24) | 18 | 9 | 2 |
| mid | 0.4-0.6 | -11.3 to -8.5 | 137 (0) | 8 | 0 | 0 |
| high | 0.8-1 | -6.8 to -3.7 | 138 (0) | 14 | 0 | 1 |

Screen for n >= 100: candidates with log posterior >= -30 at n = 50 on some trajectory of the form under some prior (flat; each prior at tau = 1 and 1.5); kept per true form: median 1000, max 1001; 40 forms capped at 1000; largest excluded log posterior at n = 50: -7.1. True-form fit succeeded on 94.9% of (trajectory, n) pairs (by n: 95%, 95%, 95%, 95%, 95%, 94%, 94%).

## Main result: the truth against its conventional look-alike

Conventional look-alike of a trajectory: among the candidates whose log evidence at n = 10 is within 2 nats of the truth's or better (forms the data cannot yet tell from the truth), the one tree_ad3 likes best. The prior log-odds against the truth is log P(look-alike) - log P(truth) under each prior; positive when the prior prefers the look-alike (the reviewer's case: convention against the truth). n_pair: the n from which the truth's posterior odds against the look-alike stay above 1, i.e. the evidence gap d(n) = log evidence(truth) - log evidence(look-alike) exceeds the prior log-odds (interpolated in log n; '>500' not by n = 500; '5' already at n = 5). This is unaffected by the size of the candidate set and by the screen. Trajectories used: 270 of 360 (19 without a look-alike or with a failed true-form fit, 71 whose look-alike has no evidence at some n, mostly screened out at n >= 100). The look-alike has no more constants than the truth on 96% of them.

| stratum | prior | trajectories | log-odds against truth | share prior prefers look-alike | n_pair | reversed by 500 | at n = 5 | log2 n vs flat | log2 n vs sym0 | extra n vs sym0 | slower / faster than sym0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| low | flat | 128 |  |  | 13 | 0.95 | 0.18 |  | -1.61 | -23 |  |
| low | sym0 | 128 | 11.5 | 0.97 | 53 | 0.87 | 0.04 | 1.61 |  |  |  |
| low | tree_ad3 | 128 | 10.7 | 1.00 | 58 | 0.84 | 0.00 | 1.92 | 0.11 | 3 | 0.55 / 0.20 |
| low | form_ad3_depth | 128 | 10.4 | 1.00 | 58 | 0.84 | 0.00 | 1.91 | 0.10 | 2 | 0.53 / 0.19 |
| low | hpy3_depth | 128 | 10.5 | 1.00 | 49 | 0.86 | 0.00 | 1.59 | 0.00 | 0 | 0.38 / 0.41 |
| low | hpy2 | 128 | 8.6 | 1.00 | 47 | 0.86 | 0.00 | 1.53 | -0.07 | -1 | 0.23 / 0.49 |
| low | fnprior_kn | 128 | 8.6 | 1.00 | 47 | 0.86 | 0.00 | 1.53 | -0.04 | -1 | 0.23 / 0.48 |
| mid | flat | 38 |  |  | 16 | 0.89 | 0.16 |  | -1.61 | -46 |  |
| mid | sym0 | 38 | 10.6 | 0.95 | 68 | 0.84 | 0.05 | 1.61 |  |  |  |
| mid | tree_ad3 | 38 | 5.3 | 1.00 | 55 | 0.84 | 0.00 | 1.12 | -0.34 | -8 | 0.11 / 0.61 |
| mid | form_ad3_depth | 38 | 5.3 | 1.00 | 55 | 0.84 | 0.00 | 1.12 | -0.34 | -8 | 0.11 / 0.63 |
| mid | hpy3_depth | 38 | 7.2 | 1.00 | 69 | 0.84 | 0.00 | 1.38 | -0.13 | -3 | 0.26 / 0.53 |
| mid | hpy2 | 38 | 7.0 | 1.00 | 56 | 0.84 | 0.00 | 1.44 | -0.19 | -7 | 0.26 / 0.58 |
| mid | fnprior_kn | 38 | 7.0 | 1.00 | 56 | 0.84 | 0.00 | 1.44 | -0.19 | -7 | 0.26 / 0.58 |
| high | flat | 104 |  |  | 12 | 0.92 | 0.22 |  | -1.05 | -12 |  |
| high | sym0 | 104 | 5.3 | 0.80 | 31 | 0.87 | 0.10 | 1.05 |  |  |  |
| high | tree_ad3 | 104 | 1.4 | 0.81 | 19 | 0.89 | 0.10 | 0.30 | -0.35 | -6 | 0.06 / 0.65 |
| high | form_ad3_depth | 104 | 1.4 | 0.81 | 19 | 0.89 | 0.10 | 0.30 | -0.35 | -6 | 0.06 / 0.65 |
| high | hpy3_depth | 104 | 1.9 | 0.81 | 21 | 0.89 | 0.10 | 0.39 | -0.35 | -6 | 0.06 / 0.62 |
| high | hpy2 | 104 | 2.8 | 0.79 | 23 | 0.88 | 0.10 | 0.53 | -0.24 | -4 | 0.04 / 0.58 |
| high | fnprior_kn | 104 | 2.8 | 0.79 | 23 | 0.88 | 0.10 | 0.53 | -0.24 | -4 | 0.04 / 0.58 |
| seen | flat | 203 |  |  | 13 | 0.92 | 0.20 |  | -1.33 | -16 |  |
| seen | sym0 | 203 | 8.4 | 0.87 | 52 | 0.86 | 0.08 | 1.33 |  |  |  |
| seen | tree_ad3 | 203 | 2.9 | 0.90 | 29 | 0.86 | 0.05 | 0.75 | -0.19 | -3 | 0.18 / 0.56 |
| seen | form_ad3_depth | 203 | 2.9 | 0.90 | 30 | 0.86 | 0.05 | 0.75 | -0.19 | -3 | 0.18 / 0.56 |
| seen | hpy3_depth | 203 | 3.7 | 0.90 | 28 | 0.87 | 0.05 | 0.77 | -0.16 | -3 | 0.18 / 0.57 |
| seen | hpy2 | 203 | 5.0 | 0.89 | 33 | 0.86 | 0.05 | 0.95 | -0.15 | -3 | 0.17 / 0.56 |
| seen | fnprior_kn | 203 | 5.0 | 0.89 | 33 | 0.86 | 0.05 | 0.95 | -0.15 | -3 | 0.17 / 0.56 |
| novel | flat | 67 |  |  | 14 | 0.97 | 0.16 |  | -1.64 | -33 |  |
| novel | sym0 | 67 | 11.5 | 1.00 | 53 | 0.87 | 0.00 | 1.64 |  |  |  |
| novel | tree_ad3 | 67 | 14.8 | 1.00 | 59 | 0.87 | 0.00 | 2.01 | 0.16 | 4 | 0.64 / 0.04 |
| novel | form_ad3_depth | 67 | 15.5 | 1.00 | 59 | 0.87 | 0.00 | 1.98 | 0.14 | 3 | 0.61 / 0.03 |
| novel | hpy3_depth | 67 | 11.4 | 1.00 | 51 | 0.88 | 0.00 | 1.74 | 0.00 | 0 | 0.40 / 0.31 |
| novel | hpy2 | 67 | 10.6 | 1.00 | 48 | 0.88 | 0.00 | 1.54 | -0.06 | -1 | 0.12 / 0.48 |
| novel | fnprior_kn | 67 | 10.6 | 1.00 | 48 | 0.88 | 0.00 | 1.54 | -0.04 | -1 | 0.12 / 0.45 |
| all | flat | 270 |  |  | 13 | 0.93 | 0.19 |  | -1.45 | -19 |  |
| all | sym0 | 270 | 9.7 | 0.90 | 52 | 0.86 | 0.06 | 1.45 |  |  |  |
| all | tree_ad3 | 270 | 6.9 | 0.93 | 38 | 0.86 | 0.04 | 1.09 | 0.00 | 0 | 0.30 / 0.43 |
| all | form_ad3_depth | 270 | 6.9 | 0.93 | 38 | 0.86 | 0.04 | 1.09 | 0.00 | 0 | 0.29 / 0.43 |
| all | hpy3_depth | 270 | 4.9 | 0.93 | 32 | 0.87 | 0.04 | 1.10 | -0.09 | -2 | 0.24 / 0.51 |
| all | hpy2 | 270 | 5.7 | 0.92 | 35 | 0.86 | 0.04 | 1.14 | -0.12 | -2 | 0.16 / 0.54 |
| all | fnprior_kn | 270 | 5.7 | 0.92 | 35 | 0.86 | 0.04 | 1.14 | -0.12 | -2 | 0.16 / 0.53 |

### Exchange rate: median evidence gap d(n) (nats) between the truth and its look-alike

A prior log-odds of k nats against the truth is overruled at the n where d(n) passes k.

| group | n=5 | n=10 | n=20 | n=50 | n=100 | n=200 | n=500 |
|---|---|---|---|---|---|---|---|
| low | -0.6 | -0.2 | 1.6 | 10.4 | 21.0 | 47.6 | 121.6 |
| mid | -1.6 | -0.7 | 1.0 | 4.5 | 17.6 | 36.0 | 94.4 |
| high | -0.5 | 0.2 | 1.6 | 10.5 | 19.7 | 39.5 | 99.3 |
| all | -0.6 | -0.0 | 1.5 | 9.2 | 20.2 | 45.0 | 110.2 |

### Cost against the prior log-odds

Each (trajectory, prior) binned by the prior's log-odds against the truth; n_pair under the prior against the flat prior on the same pair and data.

| prior | log-odds bin | trajectories | n_pair (prior) | n_pair (flat) | log2 ratio | extra n | not reversed by 500 (prior / flat) |
|---|---|---|---|---|---|---|---|
| sym0 | < -5 | 11 | 5.0 | 6.9 | -0.47 | -2 | 0.00 / 0.18 |
| sym0 | -5 to -2 | 1 | 5.0 | 27 | -2.44 | -22 | 0.00 / 0.00 |
| sym0 | -2 to 2 | 28 | 14 | 11 | 0.00 | 0 | 0.04 / 0.00 |
| sym0 | 2 to 5 | 30 | 23 | 12 | 0.99 | 9 | 0.17 / 0.13 |
| sym0 | 5 to 10 | 68 | 34 | 9.4 | 1.62 | 19 | 0.07 / 0.03 |
| sym0 | > 10 | 132 | 71 | 16 | 1.70 | 43 | 0.20 / 0.08 |
| tree_ad3 | < -5 | 3 | 5.0 | 5.0 | 0.00 | 0 | 0.00 / 0.00 |
| tree_ad3 | -2 to 2 | 78 | 18 | 13 | 0.22 | 2 | 0.09 / 0.05 |
| tree_ad3 | 2 to 5 | 37 | 26 | 9.4 | 0.83 | 6 | 0.14 / 0.14 |
| tree_ad3 | 5 to 10 | 74 | 58 | 16 | 1.46 | 25 | 0.19 / 0.09 |
| tree_ad3 | > 10 | 78 | 59 | 13 | 2.03 | 37 | 0.14 / 0.04 |
| learned (pooled) | < -5 | 15 | 5.0 | 5.0 | 0.00 | 0 | 0.00 / 0.00 |
| learned (pooled) | -5 to -2 | 5 | 5.0 | 22 | -2.14 | -17 | 0.00 / 0.00 |
| learned (pooled) | -2 to 2 | 286 | 16 | 13 | 0.19 | 2 | 0.09 / 0.05 |
| learned (pooled) | 2 to 5 | 270 | 24 | 9.5 | 0.86 | 9 | 0.11 / 0.09 |
| learned (pooled) | 5 to 10 | 414 | 56 | 15 | 1.41 | 21 | 0.18 / 0.10 |
| learned (pooled) | > 10 | 360 | 56 | 14 | 1.81 | 33 | 0.15 / 0.04 |

Against sym0: binned by the extra log-odds the learned prior puts against the truth beyond sym0's.

| prior | extra log-odds bin | trajectories | n_pair (prior) | n_pair (sym0) | log2 ratio | extra n | not reversed by 500 (prior / sym0) |
|---|---|---|---|---|---|---|---|
| tree_ad3 | < -5 | 86 | 28 | 75 | -0.79 | -22 | 0.13 / 0.19 |
| tree_ad3 | -5 to -2 | 36 | 38 | 60 | -0.30 | -5 | 0.17 / 0.17 |
| tree_ad3 | -2 to 2 | 80 | 46 | 43 | 0.00 | 0 | 0.15 / 0.15 |
| tree_ad3 | 2 to 5 | 22 | 33 | 28 | 0.27 | 6 | 0.09 / 0.05 |
| tree_ad3 | 5 to 10 | 39 | 47 | 25 | 0.65 | 15 | 0.10 / 0.05 |
| tree_ad3 | > 10 | 7 | 72 | 5.0 | 2.47 | 59 | 0.29 / 0.00 |
| learned (pooled) | < -5 | 456 | 34 | 76 | -0.66 | -17 | 0.16 / 0.20 |
| learned (pooled) | -5 to -2 | 245 | 42 | 67 | -0.30 | -7 | 0.13 / 0.14 |
| learned (pooled) | -2 to 2 | 408 | 31 | 33 | 0.00 | 0 | 0.11 / 0.11 |
| learned (pooled) | 2 to 5 | 97 | 34 | 27 | 0.25 | 6 | 0.06 / 0.04 |
| learned (pooled) | 5 to 10 | 114 | 41 | 21 | 0.70 | 15 | 0.16 / 0.06 |
| learned (pooled) | > 10 | 30 | 41 | 5.0 | 1.95 | 22 | 0.20 / 0.00 |

Slope (Theil-Sen) of log2(n_pair prior / n_pair flat) on the log-odds, over pairs where both cross after n = 5 and by n = 500:

| prior | pairs | log2 ratio per nat | Spearman |
|---|---|---|---|
| tree_ad3 | 180 | 0.106 | 0.65 |
| form_ad3_depth | 180 | 0.106 | 0.65 |
| hpy3_depth | 180 | 0.094 | 0.55 |
| hpy2 | 178 | 0.095 | 0.46 |
| fnprior_kn | 178 | 0.095 | 0.47 |
| sym0 | 173 | 0.073 | 0.45 |

### Tempering the pairwise contest

P^tau / Z multiplies every prior log-odds by tau. n_pair medians by stratum; share reversed by 500; median log2 ratio against the flat prior.

| prior | tau | n_pair low | n_pair mid | n_pair high | reversed by 500 low | reversed by 500 high | log2 n vs flat low | log2 n vs flat high |
|---|---|---|---|---|---|---|---|---|
| tree_ad3 | 0 | 13 | 16 | 12 | 0.95 | 0.92 | 0.00 | 0.00 |
| tree_ad3 | 0.25 | 23 | 24 | 14 | 0.90 | 0.91 | 0.77 | 0.03 |
| tree_ad3 | 0.5 | 34 | 34 | 15 | 0.88 | 0.89 | 1.31 | 0.12 |
| tree_ad3 | 0.75 | 51 | 45 | 17 | 0.88 | 0.89 | 1.66 | 0.22 |
| tree_ad3 | 1 | 58 | 55 | 19 | 0.84 | 0.89 | 1.92 | 0.30 |
| tree_ad3 | 1.5 | 77 | 65 | 21 | 0.81 | 0.89 | 2.41 | 0.43 |
| form_ad3_depth | 0 | 13 | 16 | 12 | 0.95 | 0.92 | 0.00 | 0.00 |
| form_ad3_depth | 0.25 | 24 | 24 | 14 | 0.90 | 0.91 | 0.78 | 0.03 |
| form_ad3_depth | 0.5 | 35 | 34 | 15 | 0.88 | 0.89 | 1.26 | 0.12 |
| form_ad3_depth | 0.75 | 51 | 45 | 17 | 0.88 | 0.89 | 1.66 | 0.22 |
| form_ad3_depth | 1 | 58 | 55 | 19 | 0.84 | 0.89 | 1.91 | 0.30 |
| form_ad3_depth | 1.5 | 78 | 65 | 21 | 0.81 | 0.89 | 2.43 | 0.43 |
| hpy3_depth | 0 | 13 | 16 | 12 | 0.95 | 0.92 | 0.00 | 0.00 |
| hpy3_depth | 0.25 | 23 | 28 | 14 | 0.92 | 0.90 | 0.57 | 0.05 |
| hpy3_depth | 0.5 | 29 | 42 | 15 | 0.89 | 0.89 | 1.10 | 0.19 |
| hpy3_depth | 0.75 | 37 | 56 | 19 | 0.87 | 0.89 | 1.33 | 0.32 |
| hpy3_depth | 1 | 49 | 69 | 21 | 0.86 | 0.89 | 1.59 | 0.39 |
| hpy3_depth | 1.5 | 61 | 95 | 23 | 0.84 | 0.88 | 1.94 | 0.56 |
| hpy2 | 0 | 13 | 16 | 12 | 0.95 | 0.92 | 0.00 | 0.00 |
| hpy2 | 0.25 | 22 | 30 | 14 | 0.92 | 0.89 | 0.52 | 0.10 |
| hpy2 | 0.5 | 26 | 42 | 19 | 0.89 | 0.89 | 0.99 | 0.28 |
| hpy2 | 0.75 | 36 | 51 | 21 | 0.88 | 0.88 | 1.30 | 0.38 |
| hpy2 | 1 | 47 | 56 | 23 | 0.86 | 0.88 | 1.53 | 0.53 |
| hpy2 | 1.5 | 61 | 68 | 25 | 0.84 | 0.88 | 1.90 | 0.70 |
| fnprior_kn | 0 | 13 | 16 | 12 | 0.95 | 0.92 | 0.00 | 0.00 |
| fnprior_kn | 0.25 | 22 | 30 | 14 | 0.92 | 0.89 | 0.52 | 0.10 |
| fnprior_kn | 0.5 | 27 | 42 | 19 | 0.89 | 0.89 | 0.99 | 0.28 |
| fnprior_kn | 0.75 | 36 | 51 | 21 | 0.88 | 0.88 | 1.30 | 0.38 |
| fnprior_kn | 1 | 47 | 56 | 23 | 0.86 | 0.88 | 1.53 | 0.53 |
| fnprior_kn | 1.5 | 62 | 68 | 25 | 0.84 | 0.88 | 1.90 | 0.70 |
| sym0 | 0 | 13 | 16 | 12 | 0.95 | 0.92 | 0.00 | 0.00 |
| sym0 | 0.25 | 22 | 32 | 20 | 0.91 | 0.88 | 0.53 | 0.28 |
| sym0 | 0.5 | 28 | 50 | 24 | 0.89 | 0.88 | 1.04 | 0.55 |
| sym0 | 0.75 | 42 | 58 | 27 | 0.88 | 0.87 | 1.32 | 0.79 |
| sym0 | 1 | 53 | 68 | 31 | 0.87 | 0.87 | 1.61 | 1.05 |
| sym0 | 1.5 | 69 | 103 | 39 | 0.84 | 0.86 | 1.92 | 1.41 |

## Over the whole candidate set

Here the truth must beat all 5134 candidates at once. Even the flat prior rarely gives it P > 0.5 by n = 500, because many candidates (often the truth with extra constants) fit as well and lose only an Occam factor that grows like log n. Most n_half values are therefore censored; the posterior probabilities below show the trend. Caveat: at n >= 100 the candidate set is cut to the 1000 best per form at n = 50 (the cap bound for every form), so P(true) there is an upper bound.

### Wash-out sample size by stratum (tau = 1)

Medians over trajectories. log-odds: median prior log-odds against the truth (rival vs truth); x vs flat / x vs sym0: median paired log2 ratio of n_half (positive: the prior needs more data); slower / faster: fraction of trajectories with n_half more than 5% above / below sym0's.

| stratum | prior | n_half | n_MAP | P>0.5 by 500 | log-odds | log2 x vs flat | log2 x vs sym0 | extra n vs sym0 | slower / faster than sym0 |
|---|---|---|---|---|---|---|---|---|---|
| low | flat | >500 | >500 | 0.10 |  |  | 0.00 | 0 |  |
| low | sym0 | >500 | >500 | 0.08 | 1.3 | 0.00 |  |  |  |
| low | tree_ad3 | >500 | >500 | 0.02 | 2.1 | 0.00 | 0.00 | 0 | 0.07 / 0.00 |
| low | form_ad3_depth | >500 | >500 | 0.02 | 1.8 | 0.00 | 0.00 | 0 | 0.07 / 0.00 |
| low | hpy3_depth | >500 | >500 | 0.04 | -0.9 | 0.00 | 0.00 | 0 | 0.06 / 0.01 |
| low | hpy2 | >500 | >500 | 0.06 | -0.4 | 0.00 | 0.00 | 0 | 0.05 / 0.02 |
| low | fnprior_kn | >500 | >500 | 0.06 | -0.4 | 0.00 | 0.00 | 0 | 0.05 / 0.02 |
| mid | flat | >500 | >500 | 0.12 |  |  | 0.00 | 0 |  |
| mid | sym0 | >500 | >500 | 0.14 | -1.5 | 0.00 |  |  |  |
| mid | tree_ad3 | >500 | >500 | 0.11 | -1.8 | 0.00 | 0.00 | 0 | 0.10 / 0.06 |
| mid | form_ad3_depth | >500 | >500 | 0.11 | -1.8 | 0.00 | 0.00 | 0 | 0.10 / 0.06 |
| mid | hpy3_depth | >500 | >500 | 0.10 | -1.1 | 0.00 | 0.00 | 0 | 0.10 / 0.06 |
| mid | hpy2 | >500 | >500 | 0.07 | 0.0 | 0.00 | 0.00 | 0 | 0.10 / 0.06 |
| mid | fnprior_kn | >500 | >500 | 0.07 | 0.0 | 0.00 | 0.00 | 0 | 0.10 / 0.06 |
| high | flat | >500 | >500 | 0.21 |  |  | 0.00 | 0 |  |
| high | sym0 | >500 | >500 | 0.29 | -2.0 | 0.00 |  |  |  |
| high | tree_ad3 | >500 | >500 | 0.46 | -13.0 | 0.00 | 0.00 | 0 | 0.07 / 0.37 |
| high | form_ad3_depth | >500 | >500 | 0.46 | -12.1 | 0.00 | 0.00 | 0 | 0.07 / 0.37 |
| high | hpy3_depth | >500 | >500 | 0.37 | -10.3 | 0.00 | 0.00 | 0 | 0.07 / 0.29 |
| high | hpy2 | >500 | >500 | 0.36 | -8.8 | 0.00 | 0.00 | 0 | 0.08 / 0.29 |
| high | fnprior_kn | >500 | >500 | 0.36 | -8.8 | 0.00 | 0.00 | 0 | 0.08 / 0.29 |
| seen | flat | >500 | >500 | 0.16 |  |  | 0.00 | 0 |  |
| seen | sym0 | >500 | >500 | 0.20 | -1.7 | 0.00 |  |  |  |
| seen | tree_ad3 | >500 | >500 | 0.25 | -5.7 | 0.00 | 0.00 | 0 | 0.08 / 0.18 |
| seen | form_ad3_depth | >500 | >500 | 0.25 | -6.3 | 0.00 | 0.00 | 0 | 0.08 / 0.18 |
| seen | hpy3_depth | >500 | >500 | 0.21 | -5.6 | 0.00 | 0.00 | 0 | 0.08 / 0.15 |
| seen | hpy2 | >500 | >500 | 0.20 | -4.5 | 0.00 | 0.00 | 0 | 0.08 / 0.15 |
| seen | fnprior_kn | >500 | >500 | 0.20 | -4.5 | 0.00 | 0.00 | 0 | 0.08 / 0.15 |
| novel | flat | >500 | >500 | 0.10 |  |  | 0.00 | 0 |  |
| novel | sym0 | >500 | >500 | 0.05 | 3.0 | 0.00 |  |  |  |
| novel | tree_ad3 | >500 | >500 | 0.01 | 6.0 | 0.00 | 0.00 | 0 | 0.05 / 0.00 |
| novel | form_ad3_depth | >500 | >500 | 0.01 | 7.1 | 0.00 | 0.00 | 0 | 0.05 / 0.00 |
| novel | hpy3_depth | >500 | >500 | 0.04 | 3.5 | 0.00 | 0.00 | 0 | 0.04 / 0.00 |
| novel | hpy2 | >500 | >500 | 0.04 | 1.5 | 0.00 | 0.00 | 0 | 0.04 / 0.00 |
| novel | fnprior_kn | >500 | >500 | 0.04 | 2.2 | 0.00 | 0.00 | 0 | 0.04 / 0.00 |
| all | flat | >500 | >500 | 0.15 |  |  | 0.00 | 0 |  |
| all | sym0 | >500 | >500 | 0.17 | -0.5 | 0.00 |  |  |  |
| all | tree_ad3 | >500 | >500 | 0.19 | -2.3 | 0.00 | 0.00 | 0 | 0.07 / 0.14 |
| all | form_ad3_depth | >500 | >500 | 0.19 | -2.4 | 0.00 | 0.00 | 0 | 0.07 / 0.14 |
| all | hpy3_depth | >500 | >500 | 0.17 | -3.4 | 0.00 | 0.00 | 0 | 0.07 / 0.12 |
| all | hpy2 | >500 | >500 | 0.16 | -2.7 | 0.00 | 0.00 | 0 | 0.07 / 0.12 |
| all | fnprior_kn | >500 | >500 | 0.16 | -2.6 | 0.00 | 0.00 | 0 | 0.07 / 0.12 |

### By noise level (n_half median; P>0.5 by 500 in brackets)

| stratum, noise | flat | sym0 | tree_ad3 | form_ad3_depth | hpy3_depth | hpy2 | fnprior_kn |
|---|---|---|---|---|---|---|---|
| low noise=0.02 | >500 (0.15) | >500 (0.15) | >500 (0.00) | >500 (0.00) | >500 (0.06) | >500 (0.06) | >500 (0.06) |
| mid noise=0.02 | >500 (0.21) | >500 (0.17) | >500 (0.21) | >500 (0.21) | >500 (0.17) | >500 (0.12) | >500 (0.12) |
| high noise=0.02 | >500 (0.48) | 326 (0.55) | 68 (0.76) | 68 (0.76) | 183 (0.62) | 211 (0.60) | 211 (0.60) |
| low noise=0.1 | >500 (0.11) | >500 (0.07) | >500 (0.06) | >500 (0.06) | >500 (0.06) | >500 (0.09) | >500 (0.09) |
| mid noise=0.1 | >500 (0.17) | >500 (0.17) | >500 (0.12) | >500 (0.12) | >500 (0.12) | >500 (0.08) | >500 (0.08) |
| high noise=0.1 | >500 (0.14) | >500 (0.24) | >500 (0.40) | >500 (0.40) | >500 (0.31) | >500 (0.31) | >500 (0.31) |
| low noise=0.3 | >500 (0.06) | >500 (0.02) | >500 (0.02) | >500 (0.02) | >500 (0.02) | >500 (0.02) | >500 (0.02) |
| mid noise=0.3 | >500 (0.00) | >500 (0.08) | >500 (0.00) | >500 (0.00) | >500 (0.00) | >500 (0.00) | >500 (0.00) |
| high noise=0.3 | >500 (0.02) | >500 (0.10) | >500 (0.21) | >500 (0.21) | >500 (0.19) | >500 (0.17) | >500 (0.17) |

### Cost of convention against the prior log-odds

Each trajectory under each prior, binned by that prior's log-odds against the truth (log P(rival) - log P(truth)). n_half under the prior against the flat prior on the same data.

| prior | log-odds bin | trajectories | n_half (prior) | n_half (flat) | log2 ratio | extra n | never by 500 |
|---|---|---|---|---|---|---|---|
| sym0 | < -5 | 114 | >500 | >500 | 0.00 | 0 | 0.68 |
| sym0 | -5 to -2 | 49 | >500 | >500 | 0.00 | 0 | 0.84 |
| sym0 | -2 to 2 | 64 | >500 | >500 | 0.00 | 0 | 0.81 |
| sym0 | 2 to 5 | 47 | >500 | >500 | 0.00 | 0 | 0.98 |
| sym0 | 5 to 10 | 62 | >500 | >500 | 0.00 | 0 | 0.97 |
| sym0 | > 10 | 24 | >500 | >500 | 0.00 | 0 | 1.00 |
| tree_ad3 | < -5 | 155 | >500 | >500 | 0.00 | 0 | 0.67 |
| tree_ad3 | -5 to -2 | 28 | >500 | >500 | 0.00 | 0 | 0.82 |
| tree_ad3 | -2 to 2 | 77 | >500 | >500 | 0.00 | 0 | 0.84 |
| tree_ad3 | 2 to 5 | 34 | >500 | >500 | 0.00 | 0 | 0.97 |
| tree_ad3 | 5 to 10 | 35 | >500 | >500 | 0.00 | 0 | 1.00 |
| tree_ad3 | > 10 | 31 | >500 | >500 | 0.00 | 0 | 0.97 |
| learned (pooled) | < -5 | 784 | >500 | >500 | 0.00 | 0 | 0.71 |
| learned (pooled) | -5 to -2 | 155 | >500 | >500 | 0.00 | 0 | 0.83 |
| learned (pooled) | -2 to 2 | 408 | >500 | >500 | 0.00 | 0 | 0.87 |
| learned (pooled) | 2 to 5 | 200 | >500 | >500 | 0.00 | 0 | 0.95 |
| learned (pooled) | 5 to 10 | 159 | >500 | >500 | 0.00 | 0 | 0.99 |
| learned (pooled) | > 10 | 94 | >500 | >500 | 0.00 | 0 | 0.99 |

Against sym0: binned by the extra log-odds the learned prior puts against the truth beyond sym0's (lo_prior - lo_sym0).

| prior | extra log-odds bin | trajectories | n_half (prior) | n_half (sym0) | log2 ratio | extra n | never by 500 |
|---|---|---|---|---|---|---|---|
| tree_ad3 | < -5 | 155 | >500 | >500 | 0.00 | 0 | 0.69 |
| tree_ad3 | -5 to -2 | 41 | >500 | >500 | 0.00 | 0 | 0.88 |
| tree_ad3 | -2 to 2 | 73 | >500 | >500 | 0.00 | 0 | 0.88 |
| tree_ad3 | 2 to 5 | 34 | >500 | >500 | 0.00 | 0 | 0.82 |
| tree_ad3 | 5 to 10 | 37 | >500 | >500 | 0.00 | 0 | 0.95 |
| tree_ad3 | > 10 | 20 | >500 | >500 | 0.00 | 0 | 1.00 |
| learned (pooled) | < -5 | 816 | >500 | >500 | 0.00 | 0 | 0.75 |
| learned (pooled) | -5 to -2 | 242 | >500 | >500 | 0.00 | 0 | 0.90 |
| learned (pooled) | -2 to 2 | 382 | >500 | >500 | 0.00 | 0 | 0.87 |
| learned (pooled) | 2 to 5 | 147 | >500 | >500 | 0.00 | 0 | 0.84 |
| learned (pooled) | 5 to 10 | 139 | >500 | >500 | 0.00 | 0 | 0.91 |
| learned (pooled) | > 10 | 74 | >500 | >500 | 0.00 | 0 | 1.00 |

Slope (Theil-Sen) of log2(n_half prior / n_half flat) on the prior log-odds, over trajectories where both cross after n = 5:

| prior | trajectories | log2 ratio per nat | Spearman |
|---|---|---|---|
| tree_ad3 | 38 | 0.038 | 0.33 |
| form_ad3_depth | 38 | 0.034 | 0.32 |
| hpy3_depth | 38 | 0.031 | 0.39 |
| hpy2 | 38 | 0.024 | 0.26 |
| fnprior_kn | 38 | 0.025 | 0.28 |
| sym0 | 37 | 0.136 | 0.68 |

### Tempering: the user's dial

P_tau = P^tau / Z over the candidate set (tau = 0: flat; 1: the prior; > 1 sharper). Tempering multiplies every prior log-odds by tau. n_half medians by stratum; x vs flat: median log2 ratio of n_half against the flat prior (low: cost; high: negative = saving).

| prior | tau | n_half low | n_half mid | n_half high | P>0.5 by 500 low | P>0.5 by 500 high | log2 x vs flat low | log2 x vs flat high | mean P(true) n=20 low | mean P(true) n=20 high |
|---|---|---|---|---|---|---|---|---|---|---|
| tree_ad3 | 0 | >500 | >500 | >500 | 0.10 | 0.21 | 0.00 | 0.00 | 0.027 | 0.059 |
| tree_ad3 | 0.25 | >500 | >500 | >500 | 0.07 | 0.33 | 0.00 | 0.00 | 0.017 | 0.097 |
| tree_ad3 | 0.5 | >500 | >500 | >500 | 0.04 | 0.38 | 0.00 | 0.00 | 0.008 | 0.117 |
| tree_ad3 | 0.75 | >500 | >500 | >500 | 0.03 | 0.44 | 0.00 | 0.00 | 0.004 | 0.128 |
| tree_ad3 | 1 | >500 | >500 | >500 | 0.02 | 0.46 | 0.00 | 0.00 | 0.002 | 0.134 |
| tree_ad3 | 1.5 | >500 | >500 | >500 | 0.01 | 0.46 | 0.00 | 0.00 | 0.000 | 0.140 |
| form_ad3_depth | 0 | >500 | >500 | >500 | 0.10 | 0.21 | 0.00 | 0.00 | 0.027 | 0.059 |
| form_ad3_depth | 0.25 | >500 | >500 | >500 | 0.07 | 0.33 | 0.00 | 0.00 | 0.018 | 0.098 |
| form_ad3_depth | 0.5 | >500 | >500 | >500 | 0.04 | 0.38 | 0.00 | 0.00 | 0.008 | 0.117 |
| form_ad3_depth | 0.75 | >500 | >500 | >500 | 0.03 | 0.44 | 0.00 | 0.00 | 0.004 | 0.128 |
| form_ad3_depth | 1 | >500 | >500 | >500 | 0.02 | 0.46 | 0.00 | 0.00 | 0.002 | 0.134 |
| form_ad3_depth | 1.5 | >500 | >500 | >500 | 0.02 | 0.46 | 0.00 | 0.00 | 0.000 | 0.140 |
| hpy3_depth | 0 | >500 | >500 | >500 | 0.10 | 0.21 | 0.00 | 0.00 | 0.027 | 0.059 |
| hpy3_depth | 0.25 | >500 | >500 | >500 | 0.09 | 0.31 | 0.00 | 0.00 | 0.024 | 0.094 |
| hpy3_depth | 0.5 | >500 | >500 | >500 | 0.07 | 0.35 | 0.00 | 0.00 | 0.017 | 0.109 |
| hpy3_depth | 0.75 | >500 | >500 | >500 | 0.05 | 0.36 | 0.00 | 0.00 | 0.012 | 0.116 |
| hpy3_depth | 1 | >500 | >500 | >500 | 0.04 | 0.37 | 0.00 | 0.00 | 0.010 | 0.119 |
| hpy3_depth | 1.5 | >500 | >500 | >500 | 0.04 | 0.39 | 0.00 | 0.00 | 0.008 | 0.119 |
| hpy2 | 0 | >500 | >500 | >500 | 0.10 | 0.21 | 0.00 | 0.00 | 0.027 | 0.059 |
| hpy2 | 0.25 | >500 | >500 | >500 | 0.10 | 0.30 | 0.00 | 0.00 | 0.026 | 0.090 |
| hpy2 | 0.5 | >500 | >500 | >500 | 0.07 | 0.33 | 0.00 | 0.00 | 0.019 | 0.103 |
| hpy2 | 0.75 | >500 | >500 | >500 | 0.06 | 0.35 | 0.00 | 0.00 | 0.013 | 0.109 |
| hpy2 | 1 | >500 | >500 | >500 | 0.06 | 0.36 | 0.00 | 0.00 | 0.010 | 0.112 |
| hpy2 | 1.5 | >500 | >500 | >500 | 0.04 | 0.35 | 0.00 | 0.00 | 0.008 | 0.113 |
| fnprior_kn | 0 | >500 | >500 | >500 | 0.10 | 0.21 | 0.00 | 0.00 | 0.027 | 0.059 |
| fnprior_kn | 0.25 | >500 | >500 | >500 | 0.10 | 0.29 | 0.00 | 0.00 | 0.026 | 0.090 |
| fnprior_kn | 0.5 | >500 | >500 | >500 | 0.07 | 0.33 | 0.00 | 0.00 | 0.019 | 0.104 |
| fnprior_kn | 0.75 | >500 | >500 | >500 | 0.06 | 0.35 | 0.00 | 0.00 | 0.013 | 0.110 |
| fnprior_kn | 1 | >500 | >500 | >500 | 0.06 | 0.36 | 0.00 | 0.00 | 0.010 | 0.112 |
| fnprior_kn | 1.5 | >500 | >500 | >500 | 0.04 | 0.35 | 0.00 | 0.00 | 0.008 | 0.113 |
| sym0 | 0 | >500 | >500 | >500 | 0.10 | 0.21 | 0.00 | 0.00 | 0.027 | 0.059 |
| sym0 | 0.25 | >500 | >500 | >500 | 0.12 | 0.28 | 0.00 | 0.00 | 0.031 | 0.077 |
| sym0 | 0.5 | >500 | >500 | >500 | 0.10 | 0.29 | 0.00 | 0.00 | 0.030 | 0.086 |
| sym0 | 0.75 | >500 | >500 | >500 | 0.09 | 0.29 | 0.00 | 0.00 | 0.027 | 0.086 |
| sym0 | 1 | >500 | >500 | >500 | 0.08 | 0.29 | 0.00 | 0.00 | 0.025 | 0.078 |
| sym0 | 1.5 | >500 | >500 | >500 | 0.07 | 0.29 | 0.00 | 0.00 | 0.021 | 0.068 |

### Posterior probability of the truth against n (mean over trajectories, tau = 1)

| stratum | prior | n=5 | n=10 | n=20 | n=50 | n=100 | n=200 | n=500 |
|---|---|---|---|---|---|---|---|---|
| low | flat | 0.002 | 0.013 | 0.027 | 0.044 | 0.060 | 0.085 | 0.128 |
| low | sym0 | 0.001 | 0.015 | 0.025 | 0.032 | 0.037 | 0.057 | 0.094 |
| low | tree_ad3 | 0.000 | 0.000 | 0.002 | 0.007 | 0.001 | 0.009 | 0.027 |
| low | form_ad3_depth | 0.000 | 0.000 | 0.002 | 0.007 | 0.002 | 0.012 | 0.029 |
| low | hpy3_depth | 0.000 | 0.007 | 0.010 | 0.019 | 0.020 | 0.037 | 0.053 |
| low | hpy2 | 0.000 | 0.008 | 0.010 | 0.019 | 0.023 | 0.041 | 0.064 |
| low | fnprior_kn | 0.000 | 0.008 | 0.010 | 0.019 | 0.023 | 0.041 | 0.064 |
| mid | flat | 0.002 | 0.009 | 0.019 | 0.055 | 0.090 | 0.102 | 0.156 |
| mid | sym0 | 0.000 | 0.003 | 0.008 | 0.033 | 0.075 | 0.082 | 0.131 |
| mid | tree_ad3 | 0.000 | 0.001 | 0.008 | 0.035 | 0.059 | 0.082 | 0.123 |
| mid | form_ad3_depth | 0.000 | 0.001 | 0.009 | 0.035 | 0.059 | 0.082 | 0.123 |
| mid | hpy3_depth | 0.000 | 0.000 | 0.002 | 0.015 | 0.034 | 0.041 | 0.079 |
| mid | hpy2 | 0.001 | 0.001 | 0.004 | 0.024 | 0.047 | 0.056 | 0.090 |
| mid | fnprior_kn | 0.001 | 0.001 | 0.004 | 0.024 | 0.047 | 0.056 | 0.090 |
| high | flat | 0.002 | 0.017 | 0.059 | 0.104 | 0.132 | 0.170 | 0.247 |
| high | sym0 | 0.004 | 0.021 | 0.078 | 0.140 | 0.183 | 0.228 | 0.298 |
| high | tree_ad3 | 0.025 | 0.072 | 0.134 | 0.213 | 0.276 | 0.348 | 0.443 |
| high | form_ad3_depth | 0.025 | 0.072 | 0.134 | 0.213 | 0.276 | 0.348 | 0.443 |
| high | hpy3_depth | 0.021 | 0.062 | 0.119 | 0.195 | 0.240 | 0.313 | 0.392 |
| high | hpy2 | 0.014 | 0.055 | 0.112 | 0.175 | 0.223 | 0.284 | 0.362 |
| high | fnprior_kn | 0.014 | 0.055 | 0.112 | 0.175 | 0.223 | 0.284 | 0.362 |

## Sensitivity: functionally equivalent forms

Candidates with as many constants as the truth whose log evidence is within 0.5 nats of the truth's at every n >= 100 on every trajectory of the form are counted as the truth (reparametrisations the canonicaliser does not merge). 2 of 40 true forms have such equivalents (3 in all). n_half medians (P>0.5 by 500):

| group | flat | sym0 | tree_ad3 | form_ad3_depth | hpy3_depth | hpy2 | fnprior_kn |
|---|---|---|---|---|---|---|---|
| low | >500 (0.10) | >500 (0.08) | >500 (0.02) | >500 (0.02) | >500 (0.04) | >500 (0.06) | >500 (0.06) |
| mid | >500 (0.12) | >500 (0.14) | >500 (0.11) | >500 (0.11) | >500 (0.10) | >500 (0.07) | >500 (0.07) |
| high | >500 (0.22) | >500 (0.29) | >500 (0.46) | >500 (0.46) | >500 (0.37) | >500 (0.36) | >500 (0.36) |
| all | >500 (0.15) | >500 (0.17) | >500 (0.19) | >500 (0.19) | >500 (0.17) | >500 (0.16) | >500 (0.16) |

## True forms

| stratum | form | seen | constants | log P tree_ad3 | log P sym0 | quantile | equivalents | n_half flat / sym0 / ref (median over trajectories) |
|---|---|---|---|---|---|---|---|---|
| low | `c0*x1 + c1*exp(c2*x1)` | no | 3 | -14.6 | -12.5 | 0.03 | 0 | >500 / >500 / >500 |
| low | `c0 - (c1*x1 + c2)**c3` | no | 4 | -18.3 | -14.7 | 0.02 | 0 | >500 / >500 / >500 |
| low | `c0*exp(c1*x1**2 + c2*x1)` | no | 3 | -18.5 | -17.9 | 0.02 | 0 | >500 / >500 / >500 |
| low | `(c0*log(x1) + c1)**2` | no | 2 | -20.5 | -17.1 | 0.01 | 0 | 314 / >500 / >500 |
| low | `log(c0*exp(c1*x1) + c2*exp(c3*x1))` | no | 4 | -25.0 | -23.7 | 0.00 | 0 | >500 / >500 / >500 |
| low | `c0*x1**c1 + c2*x1*x1**c1 + c3` | no | 4 | -18.0 | -25.4 | 0.02 | 0 | >500 / >500 / >500 |
| low | `exp(c0*x1**2 + c1*x1)` | no | 2 | -18.7 | -20.0 | 0.02 | 0 | >500 / >500 / >500 |
| low | `c0*exp(-c1*exp(c2*x1) + c1 + c3*x1)` | no | 4 | -26.1 | -22.4 | 0.00 | 0 | >500 / >500 / >500 |
| low | `c0 + exp(c2*x1)/(c1 + exp(c2*x1))` | no | 3 | -21.7 | -21.2 | 0.01 | 0 | >500 / >500 / >500 |
| low | `c0*x1/(c1*x1**2 + c2 + x1) + c3` | yes | 4 | -13.3 | -24.9 | 0.14 | 0 | >500 / >500 / >500 |
| low | `c0*(c1 + x1)*(c2 + x1)` | yes | 3 | -13.7 | -10.6 | 0.12 | 2 | >500 / >500 / >500 |
| low | `c0/(c1 + exp(c2/(c3 + x1)))` | yes | 4 | -13.3 | -15.8 | 0.16 | 0 | >500 / >500 / >500 |
| low | `c0/(c0 + exp(c1/(c2 + x1)))` | yes | 3 | -13.3 | -15.8 | 0.16 | 0 | >500 / >500 / >500 |
| low | `(c0 - x1)*(c1 + x1)` | yes | 2 | -14.0 | -10.4 | 0.10 | 0 | >500 / >500 / >500 |
| low | `c0*exp(c2/(c1 + x1))/(c1 + x1)**(3/2)` | yes | 3 | -12.8 | -23.1 | 0.18 | 0 | >500 / >500 / >500 |
| low | `c0*exp(c1/x1) + c2` | yes | 3 | -13.2 | -11.7 | 0.17 | 0 | >500 / >500 / >500 |
| low | `c0*exp(c2/(c1 + x1))/(c1 + x1)` | yes | 3 | -14.1 | -20.8 | 0.09 | 0 | >500 / >500 / >500 |
| low | `1/(c0*x1**2 + c1*x1 + x1**3)` | yes | 2 | -14.2 | -27.1 | 0.06 | 0 | >500 / >500 / >500 |
| mid | `x1**2/(c0 + x1)**2` | yes | 1 | -10.8 | -16.7 | 0.45 | 0 | >500 / >500 / >500 |
| mid | `c0*x1**2/(c1*x1 + c2 + x1**2)` | yes | 3 | -9.2 | -28.4 | 0.54 | 0 | >500 / >500 / >500 |
| mid | `c0/(c1*x1**3 + (c2 + x1)**3)` | yes | 3 | -10.8 | -23.9 | 0.45 | 0 | >500 / >500 / >500 |
| mid | `c0/(c1 + x1) + c2*x1 + c3` | yes | 4 | -9.1 | -15.2 | 0.55 | 0 | >500 / >500 / >500 |
| mid | `c0/(c1 + x1**c2) + c3*x1 + c4` | yes | 5 | -11.1 | -20.5 | 0.42 | 0 | >500 / >500 / >500 |
| mid | `c0*x1**(c1/x1 + c2)` | yes | 3 | -8.5 | -12.8 | 0.60 | 0 | >500 / 367 / >500 |
| mid | `c0/(c1 + x1) + c2/(c3 + x1) + c4` | yes | 5 | -9.2 | -18.8 | 0.54 | 0 | >500 / >500 / >500 |
| mid | `c0/(c1 + x1) + c2*x1` | yes | 3 | -10.0 | -12.6 | 0.50 | 0 | >500 / >500 / >500 |
| high | `c0*x1**2/(c1 + x1**2)` | yes | 2 | -5.1 | -21.1 | 0.96 | 0 | >500 / >500 / >500 |
| high | `c0*x1**c1 + c2` | yes | 3 | -5.5 | -10.5 | 0.93 | 0 | >500 / >500 / >500 |
| high | `c0*x1**c1/(c2 + x1**c1) + c3` | yes | 4 | -6.3 | -24.2 | 0.85 | 0 | >500 / >500 / >500 |
| high | `c0*x1**3/(c1 + x1**2)` | yes | 2 | -5.1 | -21.1 | 0.96 | 0 | >500 / >500 / 226 |
| high | `(c0 + c1*x1**3)/(c2 + x1**3)` | yes | 3 | -6.8 | -24.9 | 0.81 | 0 | >500 / >500 / >500 |
| high | `c0*exp(c1*x1**3) + c2` | yes | 3 | -6.1 | -15.0 | 0.87 | 0 | >500 / >500 / 67 |
| high | `c0*x1**30/(c1 + x1**30)` | yes | 2 | -5.1 | -21.1 | 0.96 | 0 | 189 / >500 / 183 |
| high | `c0*x1*exp(c1*x1)` | yes | 2 | -6.6 | -10.7 | 0.83 | 0 | >500 / 282 / 486 |
| high | `c0/x1**2 + c1` | yes | 2 | -5.5 | -10.5 | 0.93 | 1 | >500 / >500 / 486 |
| high | `c0 - 1/(c1 + exp(c2*x1))` | yes | 3 | -5.8 | -13.3 | 0.89 | 0 | >500 / >500 / >500 |
| high | `c0*exp(-x1**2) + c1` | yes | 2 | -6.1 | -15.0 | 0.87 | 0 | 340 / 220 / 98 |
| high | `c0*x1**c1/(c2 + x1**c1)` | yes | 3 | -5.1 | -21.1 | 0.96 | 0 | >500 / >500 / >500 |
| high | `c0*x1**3` | yes | 1 | -4.1 | -7.3 | 0.99 | 0 | >500 / 64 / 52 |
| high | `c0*x1**3 + c1` | yes | 2 | -5.5 | -10.5 | 0.93 | 0 | >500 / >500 / >500 |

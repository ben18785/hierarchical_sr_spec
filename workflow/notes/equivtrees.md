### Findings

The intermediate files (fits, samples, canon maps, class enumerations) come from GitHub Actions run
46439680842 (`.github/workflows/equivtrees.yml`); this report is built from them by `snakemake equivtrees`.
Leave-one-source-out has not been run: add `loso_<source>_equal` runs to `equivtrees.runs` to do so.

- **How much mass leaks.** Of the forward-sample mass on trees that have a form, the share on trees that are
  not their form's canonical tree is about 7% for `tree_ad3`, 16-18% for `hpy3_depth`, 25-26% for `hpy2` and
  `fnprior_kn`, and 59% for `sym0`. On top of this, `sym0` puts 57% of its mass on trees with no variable. In the
  samples we inspected, most of the leaked mass is on *redundant constants*: a*(a*x), a/(a + a*x), a*x + a*x, (a + x)*a, and a - x
  where a + x is the code. Argument order matters less, because the learned priors have learned sympy's
  ordering.
- **What it costs a test form whose code is canonical.** log P(class) - log P(code) is 0.04-0.6 nats for seen
  forms and 0.6-1.5 nats for novel forms (learned priors; `sym0` 3.7-4.6). It grows with size: from below 0.1 nats at up to 5 nodes to several
  nats at 20 or more nodes. These are lower bounds, because the enumerated class is capped (about 2,500 trees)
  for most forms of more than 10 nodes. Rearrangements (commutativity, associativity, / and inv) make up most
  of the enumerated mass. The sampled remainder adds little except for the small, frequent forms.
- **Most of the large differences are test codes that are not canonical.** 18% of the distinct hold-out codes
  and 38% of the temporal codes are not their own form's canonical tree. These cover 12 of the 42 novel
  hold-out pairs and 477 of the 1,017 novel temporal pairs. Two causes:
  - The key shares a constant between terms (-c0*exp(c1*x1 - c1) + c0, c3*(...)/(c3*(...) + c4)). The tree
    coding has a fresh constant at every leaf `a`, so it cannot express the sharing. The code then denotes a
    more general form, whose canonical tree is much smaller.
  - The key is not fully reduced: exp(c2*log(x1)) for x1**c2, c2*x1*x1**c1 for c2*x1**c3, nested scale
    constants.

  For these pairs log P(class) - log P(code) is 1-11 nats for the learned priors, mostly 4-10. On the
  hold-outs, and for seen temporal pairs, most of it is log P(R*(code)) - log P(code): the prior gives the
  form's smaller canonical tree far more mass than the bloated code. For novel temporal pairs it comes from
  the rearrangements instead. This is the
  canonicaliser problem that the `canon` branch addresses (keys as fixed points, redundant constants removed).
  It is not a property of the priors.
- **Fixes and headline scores** (mean log P per pair, all / novel):
  - (i), the form-level prior, raises every prior. On the hold-out sources the gains are +0.3 to +1.0 nats
    for the learned priors and +5.6 for `sym0`; on novel pairs they are +3.0 to +3.8. On the temporal split
    the gains are +0.5 to +1.7 overall and +4.2 to +4.7 on novel pairs (learned priors).
    - The seen/novel gap shrinks by 2.6-3.5 nats on the hold-outs and by 3.2-4.0 nats on the temporal split.
    - The gain over `sym0` shrinks, because `sym0` wastes the most.
  - (ii) conditions on canonical trees and scores R*(code). It is cheap: one canonicalisation per test form and
    a per-prior constant log P(canonical). It recovers most of (i)'s gain on the hold-outs. On the temporal
    split it helps the context priors (+0.9 to +1.2) and `tree_ad3` by only +0.15 nats (before the canon
    change it cost `tree_ad3` 0.2 nats). There `tree_ad3`
    memorised the non-canonical training codes, and (ii) scores the canonical tree instead. The temporal
    seen/novel gap narrows by 2.2-2.3 nats for the context priors under (ii) (before the canon change it
    widened by 0.9-2.5).
  - (iii), local constraints in the coding, is proper (P(finite) = 1, every node's choice sums to one). It is
    not useful:
    - The 147-150 forbidden configurations carry almost none of the learned priors' leaked mass, which sits
      on globally redundant structures that are locally legal.
    - It gives zero probability to 1 hold-out and 10 temporal test codes.
    - It mainly helps `sym0`, by removing constant-only trees.
- **Rankings do not change.** On all pairs the order is `tree_ad3` > `hpy3_depth` > `hpy2` ~ `fnprior_kn` >
  `sym0` under the current scores, (i) and (ii). On novel pairs the context priors still beat the adaptor on
  the hold-outs, and `tree_ad3` is still best on the temporal split.
- **Checks.**
  - Every enumerated rearrangement is the same sympy expression as its seed.
  - The full pipeline puts 99% (hold-outs) and 97% (temporal) of randomly drawn rearrangements in the code's
    class. The rest is the canonicaliser not being invariant to argument order and constant naming, which is
    again the `canon` branch's subject.
  - The fnprior tree table reproduces fnprior's own scores to 3e-13.
  - The current scores reproduce holdout.md and temporal.md exactly.

**Recommendation.**
- First, make every scored and every training code a canonical tree: adopt the `canon` fixes, then map each
  key through R* (fix (ii)) before training and scoring.
- Then report (ii) as the headline, with (i) as an upper-end sensitivity check, since (i) is a certified lower
  bound on the exact form-level probability.
- Drop (iii).

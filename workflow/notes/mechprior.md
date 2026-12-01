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

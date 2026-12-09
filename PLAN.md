# Does a jet foundation model know QCD, and does it know something we don't?

Research plan, started 2026-10-27. Literature status was checked on INSPIRE
and arXiv on that date; re-check before writing the introduction.

## 1. Question

Large pretrained transformers now dominate jet tagging, but what they compute
is opaque. Sparse autoencoders (SAEs) decompose a model's internal
activations into a dictionary of sparsely active, often human-interpretable
features; they are the main mechanistic-interpretability tool for language
models. We apply them to a public pretrained jet transformer and ask:

1. **Atlas.** Which learned features correspond to known jet physics, and how
   much of the representation does the known physics explain?
2. **IRC structure.** Which features are infrared and collinear (IRC) safe,
   i.e. calculable in perturbative QCD, and how much does the classifier rely
   on IRC-unsafe information?
3. **Beyond the basis.** Are there frequently used features that no known
   observable explains? If one is IRC safe, it is a candidate new observable to
   construct explicitly, compute in QCD and measure.
4. **Simulation dependence.** Which features change between parton-shower and
   hadronisation models (Pythia vs Herwig)? Those encode generator-specific
   information, a direct handle on the modelling systematics of ML taggers.

Either outcome of (3) is publishable: a new observable, or a quantitative
statement that the representation is spanned by known IRC-safe and IRC-unsafe
physics plus simulation-specific features.

## 2. Why this is new (as of 2026-10-27)

- SAE interpretability in particle physics: only an IceCube neutrino
  foundation model, arXiv:2608.26090 (Aug 2026), which calls itself the first
  application. No collider-jet SAE study found.
- Closest jet work: attention-map analysis of ParT, arXiv:2412.03673; mapping
  a single classifier onto EFPs, Faucett, Thaler, Whiteson, arXiv:2010.11998;
  LRP-style explainability of taggers, arXiv:2011.13466. None decomposes a
  pretrained model's representation with SAEs or tests IRC safety per feature.
- Review framing the field: Gambhir, Lucie-Smith, Thaler, arXiv:2606.26228.
- Risk: the idea is in the air (strong groups could do it); move fast.

## 3. Ingredients (all public)

| Item | Source | Notes |
|---|---|---|
| Model | ParT, arXiv:2202.03772; weights `ParT_{kin,kinpid,full}.pt`, MIT licence | 2.14 M params; 8 particle blocks + 2 class blocks, width 128 |
| Data | JetClass, Zenodo 10.5281/zenodo.6619768, CC-BY-4.0 | 10 classes, MadGraph + Pythia + Delphes; 100 M train / 5 M val / 20 M test |
| IRC-safe basis | EFPs, Komiske, Metodiev, Thaler, JHEP 04 (2018) 013 | complete linear basis; d <= 5 gives 101 non-trivial graphs |
| SAE | top-k SAE, Gao et al., arXiv:2406.04093 | sparsity set by k, no L1 shrinkage |

## 4. What is built and verified (this repo)

- `jetsae.inputs`: ParT preprocessing rebuilt from the public configs, so
  inputs can be recomputed after perturbing particles. Real-particle slots
  agree with weaver's own functions (test).
- `jetsae.model`: loads the checkpoints, hooks every residual-stream point.
  The model is invariant to padding content and particle order (test).
- **Finding:** the 2022 checkpoints load into the current weaver-core 0.5.3
  without any error but give wrong outputs (accuracy 0.27 vs 0.79 on the same
  jets, max logit difference 25). weaver-core 0.4.17 reproduces the expected
  behaviour, so the repo pins it. Worth one sentence in the paper: anyone
  reusing these weights with the current release gets silently wrong results.
- Accuracy check, ParT full, 3000 jets per class (30k jets), validation
  split: 0.8595 +- 0.0020, vs 0.861 quoted on the test split
  (arXiv:2202.03772, Table 1). Per-class numbers in `README.md`.
- `jetsae.irc`: exact collinear splitting, near-collinear splitting and soft
  emission. EFPs are unchanged under exact splitting and their soft response
  vanishes as the energy goes to zero (tests), so the machinery is sound.
- `jetsae.sae`: top-k SAE; recovers a planted sparse dictionary (test).
- `jetsae.match`: per-latent best observable (Spearman), cross-validated
  ridge R^2 on the EFP basis, and on EFPs plus IRC-unsafe observables.
- **Finding (2026-10-28):** the final LayerNorm `norm` (the jet embedding
  fed to the classifier head) is effectively low-dimensional in the trained
  checkpoints. Only 22 of 128 channels of ParT_kin have |gain| > 1e-2 (19 for
  ParT_full); the others are constant across jets to ~1e-6. On 1 M kin
  validation jets, 17 principal components hold 99.99% of its variance
  (15 for full), against 106 for `cls_blocks.1`, the residual stream that
  feeds it, and 108 for `norm` of a randomly initialised ParT. A top-k SAE
  with k = 32 on `norm` therefore learns a dense linear code (32 latents on
  for >= 50% of jets, held-out FVU 0.0000, 93% of 4096 latents dead).
  Consequence: the main SAEs are trained on `cls_blocks.1`; `norm` is
  studied only on its live channels with k below its rank.
- **WP2 first sweep (2026-10-28), `cls_blocks.1`, 50 epochs, 3 seeds, fixed
  200k held-out jets:** held-out FVU 0.003 (k32) to 0.033 (k8), but 31-82%
  of latents never fire on held-out jets, and only 0.7-13% of live latents
  reappear across seeds at decoder cosine > 0.9. The random-init control
  reaches similar or lower FVU and similar replication (0.0-7.3%), so in this
  state cross-seed replication does not separate learned from architectural
  features. Auxiliary-k loss, resampling and lower learning rates did not
  stop latents dying during training (DECISIONS.md). Open item before WP3.
- **Learned-feature criterion (pre-registered 2026-10-28, agreed with
  Neeraj, written before any per-particle SAE was trained).** FVU and seed
  replication alone cannot support a claim: random-init controls match them,
  here (WP2 first sweep) and in language models (arXiv:2501.17727). A latent
  of an SAE on ParT_kin activations counts as *learned* only if it passes all
  three tests below. Controls: (i) the same SAE config on the randomly
  initialised ParT (seed 0) on the same jets; (ii) the same config on the kin
  activations with each dimension permuted independently across tokens
  (permutation seed 0, applied separately within the training and the
  held-out rows). Evaluation uses held-out jets only (split by jet, split seed
  0, 20%), the seed-0 SAE of each config, and latents active on at least 1e-4
  of held-out tokens (rarer latents count as not learned).
  - (a) **Causal.** On up to 256 held-out jets where the latent fires on at
    least one particle (fixed order), subtract its decoded contribution
    (scale x z_i x d_i) from every token where it fires, at the hooked block's
    output, and run the rest of ParT_kin. Report the mean over jets of the mean
    over the 10 classes of |Delta logit|, and the change in accuracy on those
    jets. Null: 19 random unit directions ablated with the same per-token
    coefficients on the same jets. Pass if the latent's mean |Delta logit|
    exceeds all 19 (one-sided p = 0.05).
  - (b) **Physics alignment.** Two scores per latent on held-out data: best
    |Spearman| (tie-averaged ranks) of the token-level activation with the
    per-particle observables, or of its per-jet sum with the jet observables;
    and the cross-validated ridge R^2 of the per-jet sum on the log EFP basis
    (d <= 5). Matched control latents: the 50 live latents of the same config
    in each control's seed-0 SAE nearest in log10 held-out activation
    frequency. Pass if either score exceeds the 95th percentile of the same
    score over the matched latents, for both controls. The random-init control
    is scored on its own activations of the same jets; the shuffled control is
    scored on the real kin activations (its dictionary only knows the
    per-dimension marginals, so this is the single-neuron baseline).
  - (c) **Replication.** The latent has a live partner at decoder |cos| > 0.9
    in seed 1 or seed 2 of the same config, and that config's seed
    replication rate (as in `summarise_saes.py`) is above both controls'.
  (a) is computed for latents that pass (b) and (c), plus a fixed random
  sample of 100 other live latents per SAE for reference; the conjunction is
  the same as computing all three everywhere.
- **Gao et al. recipe on pooled `cls_blocks.1` (2026-10-28, one-off test,
  kin, 27 SAEs, 0.36 GPU-h):** held-out dead latents fall in 7 of 9 configs
  (e.g. L512 k8 32 -> 9%, L4096 k8 81 -> 40%, L4096 k16 73 -> 36%), but stay at
  36-63% for k >= 16; the aux loss gets no gradient there (aux NMSE 1.000).
  FVU about unchanged (worse at L4096 k16/k32: 0.0102 -> 0.0136,
  0.0029 -> 0.0039); seed replication 0.2-10%, not better. Pooled SAEs are
  not pursued further; the pooled results stay a secondary finding.
- **Per-particle SAEs (2026-10-28):** 200k jets (20k per class), 7.87 M
  tokens, blocks.3 and blocks.7; 108 SAEs (kin, kin_random, kin_shuffled x
  L {1024, 4096} x k {8, 16, 32} x 3 seeds, Gao recipe, 10 epochs).
  Held-out FVU kin 0.006-0.065, dead latents 2-41%, seed replication 1-9%.
  Controls: random-init FVU 0.006-0.037, replication 0.1-4.8%; shuffled FVU
  0.02-0.16, replication 0.3-32% (axis-aligned codes replicate easily at
  L1024 k >= 16). `runs/sae_tokens/summary.csv`.
- **Pre-registered criterion, first application (2026-10-28):** the
  config-level replication gate passes for 5 of 12 configs (blocks.7: L1024
  k8, L4096 k16, L4096 k32; blocks.3: L1024 k8, L4096 k16); in the others a
  control replicates as often as kin or more. Latents passing (a), (b) and
  (c): blocks.7 13 + 9 + 2, blocks.3 17 + 17, i.e. 58 latent-config pairs,
  54 distinct decoder directions (|cos| > 0.9 across configs). Best
  observables: jet mass / soft-drop mass (20), muon identity of the particle
  (18; ParT_kin sees no PID, so this is a kinematic proxy, not yet
  understood), pT dispersion, N-subjettiness, width, multiplicity. Effects
  are small: mean |Delta logit| 0.007-0.87, accuracy change on the 256
  ablated jets -0.059 to +0.016. Calibration caveat: (a) is a weak filter, as
  9-28% (blocks.7) and 41-63% (blocks.3) of randomly chosen live latents also
  beat their 19 random directions. Per-latent tables in `runs/criteria/`.
  These are counts under the pre-registered test, not claims yet.
- **Amended criterion (post hoc, 2026-10-29, decided by Neeraj; DECISIONS.md
  has the definition, logged before it was run).** (a) against the stricter
  of two nulls (covariance-shaped random directions with the latent's
  coefficients; frequency-matched shuffled-control latents), p-values for (a)
  and (b), Benjamini-Hochberg at q = 0.05 over all eligible latents of each
  hook (`scripts/criteria_fdr.py`, `runs/criteria_fdr/`). Calibration on
  1,200 sampled control latents per hook x control: fraction with p_a <= 0.05
  is 0.1-1.1% (null (i) alone 0.8-9.5%, null (ii) alone 1.3-6.7%), 0 BH
  discoveries, so accepted. (b) calibration: shuffled-control latents beat the
  random-init control in 26% (blocks.7) / 41% (blocks.3), random-init latents
  beat the shuffled control in 0.1% / 0.0%; the shuffled control is the
  binding (b) null. **Result: 0 latents pass all three after BH at either
  hook (Benjamini-Yekutieli: 0).** Nominally (p <= 0.05, uncorrected) there is
  an excess over the null: (a) 944 of 12,211 latents at blocks.7 and 631 of
  7,615 at blocks.3 (611 and 381 expected); (b) 2,141 at blocks.7, but 363 at
  blocks.3, i.e. no excess there. The BH result is resolution-limited: the
  smallest attainable p is 0.002 for (a) (499 null draws, 499 pool latents)
  and 0.004 for (b) (two scores, Bonferroni), and BH over families of 7.6k-12k
  latents rejects nothing unless hundreds of latents sit at that floor (needed
  305 / 489 for (a), 610 / 977 for (b); present 54 / 74 and 87 / 468). Of the
  58 pre-registered "learned" pairs, 28 still have p_a <= 0.05 and p_b <= 0.05
  nominally, 11 at the (a) floor. So the amended test, as specified, can
  certify no individual feature; it neither confirms nor refutes the 58.
- **Resolution amendment, blocks.7 (2026-10-30, decided by Neeraj; Monte Carlo
  resolution only, logged before running).** 4,999 null (i) draws, M = 4,999
  frequency-matched pool latents from control seeds 1-8; floors 2e-4 (a) and
  4e-4 (b). Calibration on the full control families: p_a <= 0.05 for 0.4% of
  9,564 shuffled-control and 0.3% of 8,193 random-init latents, 0 BH
  discoveries in either; accepted before the real output was opened. **Result:
  still 0 latents pass BH(a), BH(b) and (c) at blocks.7, and BH rejects nothing
  for (a) or (b) alone.** 21 latents sit at the (a) floor (49 needed for BH)
  and 93 at the (b) floor (98 needed). The result is now bounded rather than
  resolution-limited: with every floor p-value set to 0 (infinite resolution,
  best case) BH(a) would reject 21, BH(b) 93, and 1 latent would pass all
  three (L4096 k16 latent 3945, a muon-specific latent, one of the 24
  pre-registered blocks.7 pairs; at 499 draws the same bound was 2). Of the 24
  pre-registered blocks.7 pairs, 16 pass (a), (b), (c) nominally. blocks.3 not
  rerun (cost estimate above the remaining budget; at 499 draws its best-case
  bound is 3). Cost 6.4 GPU-h. `runs/criteria_fdr_hr/`.
- **Population-level result (primary, 2026-10-30).** Fraction of seed-0
  eligible latents passing nominally, kin vs the full control families (Fisher
  exact two-sided p, Newcombe 95% CI on the difference; latents of one SAE are
  not independent, so the pooled p overstates the evidence). blocks.7, 4,999
  draws: (a) kin 7.5% (917/12,211) vs shuffled 0.37% (difference 7.1 points,
  CI 6.7-7.6, p 1e-185) and random-init 0.27% (7.2, 6.8-7.7); kin exceeds both
  controls in 5 of 6 configs, not in L1024 k32 (1.1% vs 0.4%, CI includes 0).
  (b), the kin rule applied to every variant (beat the other control and the
  variant's own seeds): kin 14.8% vs shuffled 4.1% (10.7, 10.0-11.5) and
  random-init 0.05%; not above shuffled in L1024 k8 and k32. (c) per-latent
  replication: kin 4.5% vs shuffled 3.8% (0.7, 0.2-1.3) and random-init 3.0%
  (1.5, 1.0-2.0), inconsistent across configs (shuffled replicates far more at
  L1024 k32, 74%). blocks.3, 499 draws, controls 1,200 sampled latents: (a)
  8.3% vs 1.1% (7.2, 6.2-8.0) and 0.08%; (b) 4.8% vs 2.4% (2.3, 1.2-3.2) and
  0%, so the "no excess at blocks.3" above was against the 5% nominal rate,
  not against the controls under the same rule; (c) 6.0% vs shuffled 21.9%
  (kin replicates less) and random-init 3.6%. `runs/population/`,
  `runs/population_499/`.
- **Binding constraint, blocks.7 (2026-10-30).** After BH the 2x2x2 table is
  degenerate (nothing passes (a) or (b)); nominally, among kin latents passing
  the other two, (c) removes 86% (222/259; 94% with the config gate), (b) 72%
  (97/134), (a) 56% (48/85): replication binds. Kin latents passing (a) and
  (b) replicate more than kin latents overall (14.3% vs 4.5% with a partner
  at |cos| > 0.9). `runs/binding/`.
- **Follow-up against (c): blocks.7 SAEs on 1M jets (2026-10-31; within the
  10 GPU-h budget, 9.4 used; all criteria fixed).** 800k extra training-only
  jets (960k training jets, same 40,043 held-out jets), 2 epochs (same number
  of optimiser steps as 10 epochs on 200k), control pools from seeds 1-7
  (S = 7 fixed from measured costs). **Stage 1, replication barely moves:**
  config-level kin replication 0.087 -> 0.099, 0.063 -> 0.077, 0.056 -> 0.052,
  0.029 -> 0.031, 0.015 -> 0.016, 0.011 -> 0.016 (L1024 k8/16/32, L4096
  k8/16/32); the (c) gate passes in the same three configs; seed-0 kin latents
  with a partner 554 -> 644; pre-registered (isotropic-null) "learned" 24 ->
  26. **Stage 2, amended test:** calibration accepted (shuffled full family
  10,650 latents: p_a <= 0.05 for 0.3%, BH(a) 0). Real kin: BH(a) 0, **BH(b)
  98** (0 at 200k), learned 0 (BY 0); 32 latents at the (a) floor, best case
  with floors set to 0: 1 latent passes all three (as at 200k). After FDR the
  98 BH(b) latents all fail (a) (9 of them replicate, 2 with the gate), so
  with more data the binding constraint after FDR becomes (a); nominally (c)
  still removes 86% (237/276). (a)&(b) latents replicate as before (14.1% vs
  14.3% at 200k). Population, kin vs shuffled (kin_random not tested at 1M,
  as logged): (a) 8.2% vs 0.26% (7.9 points, CI 7.4-8.4); (b) 14.9% vs 3.9%
  (11.0, 10.3-11.7); (c) 5.4% vs 3.7% (1.7, 1.2-2.3; 0.7 at 200k), again
  inconsistent across configs (shuffled 61% at L1024 k32). Conclusion: 5x
  more jets does not lift per-latent replication enough to produce
  certified features; the per-feature null result holds.
  `runs/criteria_1m/`, `runs/criteria_fdr_1m/`, `runs/population_1m/`,
  `runs/binding_1m/`.
- **The kin model is not PID-blind (2026-10-29).** The JetClass 4-vectors carry
  the generator-level particle mass: in the inputs, charged hadrons have the
  pion (81.8%), kaon (12.1%) or proton (6.2%) mass, muons 0.1057 GeV, and ~0
  for electrons, photons and neutral hadrons. ParT_kin sees log E, log pT, the
  angles and pairwise masses, so muons are identifiable to it. Of the
  per-particle latents whose best observable is muon identity, 51 of 64
  (blocks.3) and 94 of 112 (blocks.7) are muon-specific: with every particle
  type reweighted to the muons' pT rank x isolation distribution they fire on
  muons up to ~60% of the time and almost never on electrons, hadrons or
  photons; 17 are lepton-like, 14 other. Of the 18 pre-registered "learned"
  muon pairs, 17 are muon-specific. Consequence for the paper and WP3: "kin"
  means "no explicit PID flags", not "no PID information"; IRC perturbations
  must also assign a mass hypothesis to new particles. Tables in
  `runs/lepton/`.
- **WP3 readout weight, pooled `cls_blocks.1` (2026-10-29).** For all 14,128
  live latents of the 27 kin SAEs (WP2 main sweep), the linearised readout
  gain through `norm` + `fc` relative to a random unit direction is >= 0.118
  (median 1.97, 1st percentile 0.27), so none is flagged negligible (< 0.1).
  Decoder directions are enriched in the 22 live LayerNorm channels (median
  35% of |d|^2 there vs 17% for an isotropic direction; 61-64% for k = 8).
  Exact ablation through the head gives median mean |Delta logit| 0.013-0.24
  per SAE, rank-correlated with the gain (Spearman 0.66-0.96 per unit
  activation). The pooled SAEs live in the readout subspace rather than
  outside it. `runs/readout/`.
- **WP3b concept erasure, full run (2026-11-18; job 9234, commit e3b6ea5,
  1.93 GPU-h; rules as pre-registered in section 5, applied by
  `scripts/erasure_rules.py`).** ParT_kin, 200k fit / 50k held-out jets, 999
  nulls, base accuracy 0.7461 (macro AUC 0.9657). Accuracy loss vs mean null
  loss, p floor 0.001. **`cls_blocks.1` passes calibration** (jet_eta p 0.945,
  jet_phi p 0.122; label erasure leaves accuracy 0.0937). BH rejects all nine
  physics concepts (all p = 0.001). **Claimed (complete erasure and BH):**
  known_all 0.3333 vs 0.0468, efp 0.2521 vs 0.0282, tau21 0.1705 vs 0.0536,
  n_constituents 0.1442 vs 0.0532, tau32 0.1234 vs 0.0535. **Not claimed,
  erasure incomplete (rule 2):** mass 0.2680 (probe after 0.099, limit 0.072),
  sdmass 0.2426 (0.100, 0.072), width 0.2130 (0.079, 0.072), ptd 0.1229 (0.077,
  0.072). **Rule 4:** erasing known_all leaves accuracy 0.4128 (macro AUC
  0.8342), vs 0.7461 without erasure, 0.6993 for the mean matched null and 0.1
  for chance; the 0.3128 above chance is an upper bound on what the model uses
  beyond the known observables. Per-class known_all losses (exploratory,
  uncorrected): Tbqq 0.831, Hqql 0.579, H4q 0.563, Tbl 0.503, QCD 0.458, Hgg
  0.365 (each p 0.001); Hbb 0.033, Hcc -0.078, Zqq 0.011, Wqq 0.068 (p >= 0.19).
  **`blocks.7` fails calibration, so nothing is claimed there:** jet_eta p
  0.928, but jet_phi loss 0.0698 exceeds all 999 nulls (mean 0.0346, max 0.0655,
  p 0.001) although a probe finds no azimuth information (0.053 vs majority
  0.052). Reported only, and lower bounds on reliance in any case: label 0.1973,
  mass 0.1626, sdmass 0.1505, known_all 0.1455, width 0.1372, efp 0.1039, tau21
  0.0988, tau32 0.0722, n_constituents 0.0673, ptd 0.0489 (p 0.139); all nine
  erasures pass rule 2. `runs/erasure/`.
- **WP3c group ablation of SAE latents, run and registered rules applied (job
  9314, commit ee4a523; design in section 5).** `blocks.7`, seed-0 SAEs, 50k
  held-out jets, 999 energy-matched nulls, base accuracy 0.7461. All three
  configs pass rule 1 (ablating every latent leaves accuracy 0.1871 / 0.1971 /
  0.1769 for L1024 k8 / L4096 k16 / L4096 k32) and rule 2 (jet_phi p 0.449 /
  0.257 / 0.404, jet_eta p 0.808 / 0.934 / 0.980). **Claimed (accuracy loss vs
  mean of the matched null):** L1024 k8: mass 0.0808 vs 0.0131, width 0.0262 vs
  0.0024, tau3 0.0088 vs 0.0016, tau2 0.0079 vs 0.0034, sdmass 0.0078 vs 0.0013,
  tau21 0.0036 vs 0.0011. L4096 k16: mass 0.0466 vs 0.0081, ptd 0.0261 vs 0.0023,
  tau2 0.0036 vs 0.0004. L4096 k32: mass 0.0644 vs 0.0135, ptd 0.0595 vs 0.0039,
  tau2 0.0096 vs 0.0010. mass and tau2 are claimed in all three configs, ptd in
  two (L1024 k8: p 0.085), and width, tau3, sdmass and tau21 only in L1024 k8;
  this agreement is descriptive. **Not claimed, poorly matched (rule 3):** tau1
  in L4096 k16 is rejected by BH (loss 0.0362, p 0.001) but carries 2.01 times
  the energy of its nulls; n_constituents (L1024 k8 2.62, L4096 k32 2.06) and
  tau4 (L1024 k8 1.84) are flagged and not rejected. **Reading:** each claim says
  that this group of latents matters more than random latents of equal decoded
  energy in this SAE, not that the model computes the observable. The losses are
  lower bounds on reliance: the ablation acts at the last particle block and the
  SAE error term stays in. **Exploratory, uncorrected and outside the rules:**
  against nulls drawn only from aligned latents of other observables, 11 of the
  12 claims have p <= 0.006 (energy ratios 0.83-1.07); tau21 in L1024 k8 does not
  separate (p 0.127, ratio 1.11). `runs/group_ablation/`.
- **WP3d IRC response, run and registered rules applied (job 9657, commit
  6435d53, 13 min 46 s, 0.23 GPU-h; smoke job 9656, 46 s; design in section 5,
  implementation choices in DECISIONS.md, no amendment).** 49,999 evaluation
  jets (1 of 50,000 excluded at the 128-particle limit), probes fitted on
  200,000 jets, base accuracy 0.7461. Probe R^2 on the evaluation jets: mass
  0.921, sdmass 0.806, width 0.868, tau21 0.792, tau32 0.551, n_constituents
  0.934, ptd 0.920, EFPs median 0.873. R_ref (n_constituents) = 0.0657, so the
  unsafe threshold is 0.00657 and the floor 6.57e-4 for every logit, probe and
  reference (their permutation R is at most 4.4e-7; logits 1.6e-7). Latents'
  permutation R has median ~5e-8 and maximum 1.4e-4 (top-k selection flips on
  float differences), so a few latent floors rise to 1.4e-3. R below is at the test
  point (exact split / f = 1e-5), keep / massless modes. **Rule 1 passes**
  (primary modes): log EFPs (median R 4.8e-6 collinear, 3.2e-4 soft with slope
  0.95), m_J (1.4e-4; 1.7e-4, slope 1.00) and m_SD (2.2e-4; 3.0e-5, slope 1.11)
  are safe-like under both, n_constituents unsafe-like under both, p_T D
  unsafe-like collinear (0.421) and safe-like soft (2.6e-5, slope 1.00). w,
  tau2, tau3 are safe-like under both; tau21 and tau32 (Sudakov safe, reported
  separately) also come out safe-like under both. Every one of the 101 EFPs is
  safe-like under both primary perturbations. In the secondary modes rule 1
  fails, because of the soft pion: a "soft" particle with |p| = 1e-5 E_J still
  carries E ~ m_pi, so m_J becomes unsafe-like (R 0.029, slope -0.09) and m_SD,
  w, tau2, tau3, tau21, tau32 undetermined; under the exact `scale` split every
  IRC-safe reference is unchanged to 1e-16. **Claimed (rule 2): the logits and
  every cls_blocks.1 probe are unsafe-like under both perturbations**, in both
  mass modes (none mass-sensitive). Collinear R (keep): logits 0.123, mass
  0.066, sdmass 0.073, width 0.090, tau21 0.116, tau32 0.159, n_constituents
  0.093, ptd 0.276, EFPs mean 0.096 (all 101 EFP probes unsafe-like). Soft R at
  f = 1e-5: logits 0.194, mass 0.255, sdmass 0.170, width 0.167, tau21 0.194,
  tau32 0.276, n_constituents 0.122, ptd 0.156, EFPs mean 0.192, with slopes
  -0.18 to -0.48: the response grows as the emission gets softer. **Probe vs own
  observable:** the class matches for n_constituents (unsafe/unsafe under both)
  and for ptd under the collinear split; it does not match for mass, sdmass,
  width, tau21, tau32 and the EFPs (probes unsafe-like, observables safe-like,
  both perturbations) nor for ptd under soft emission (probe unsafe-like,
  observable safe-like). So the model's linear readouts of IRC-safe observables
  are not IRC-safe-like; the readout of multiplicity is collinear- and
  infrared-unsafe like multiplicity itself. **Rule 3 (population):** 97-100% of
  eligible latents are unsafe-like in every SAE, trained and control (corrected
  2026-11-25 from '98-100%': kin_random soft_massless is 97.3% in L4096 k16) (kin /
  random-init / shuffled, collinear keep: L1024 k8 953/956, 952/953, 626/626;
  L4096 k16 3322/3333, 2237/2275, 2916/2916; L4096 k32 3601/3608, 2120/2141,
  2770/2770; soft massless: 956/956, 942/953, 626/626; 3332/3333, 2213/2275,
  2916/2916; 3608/3608, 2086/2141, 2769/2770). No eligible latent of any SAE is
  safe-like in a primary mode. Fisher p vs random-init / vs shuffled: L1024 k8
  0.625 / 0.282 (collinear), 4.7e-4 / 1 (soft); L4096 k16 1.8e-7 / 0.0012,
  1.2e-23 / 1; L4096 k32 8.9e-5 / 0.021, 1.6e-24 / 0.434. BH over the six
  larger p-values rejects only L4096 k16 collinear, so that is **claimed under
  the rule, but the difference runs in opposite directions** (trained 99.67%
  unsafe-like vs random-init 98.33% and shuffled 100%), at the ceiling; it does
  not show that trained latents are more or less IRC-unsafe than the controls.
  Not claimed: the other five. **Rule 4 (alignment): not claimed, no power.**
  Among aligned latents (382 / 624 / 1210) at most one per config is not
  unsafe-like under the collinear split and none under soft emission, so the
  tables are degenerate (p = 1 for all six). **Reading:** at detector level ParT
  responds to an exact collinear split and to one arbitrarily soft particle at
  the scale of adding one particle to the multiplicity, and so do its linear
  readouts of IRC-safe observables and essentially all of its SAE latents,
  trained or not. The IRC-safe observables it encodes linearly are not encoded
  in an IRC-safe way, and the SAE latents carry no IRC distinction that this
  test can see. ParT is not IRC safe by construction, so the unsafe-like logits
  are expected. **Exploratory, outside the rules:** prediction flips / accuracy
  change: exact split keep 7.3% / -0.022 (scale 8.2% / -0.023), near-collinear
  angle 1e-3 12.4% / -0.051, 1e-1 17.9% / -0.077; soft massless f = 1e-5 11.3% /
  -0.025, 1e-4 2.7% / -0.003, 1e-3 1.7% / -0.001, 1e-2 3.3% / -0.004; soft pion
  1e-5 2.8% / -0.002; permutation 0 / 0. The logit response is larger at angle
  1e-3 (R 0.163) than at angle 0 (0.123): no continuity in the collinear limit
  (at Delta R = 0 weaver clamps ln Delta at ln 1e-8). The massless soft
  response is smallest near f = 1e-3 and rises below it (logits R 0.037 at
  1e-3, 0.194 at 1e-5). Random-constituent splits: logits R 0.040 (keep);
  m_J and m_SD become undetermined under `keep` (R 1.6e-3, 1.3e-3, the
  O(m^2/p^2) mass shift is larger for soft constituents) and stay exactly
  unchanged under `scale`. z = 0.1 splits: logits R 0.123 (keep), 0.095
  (scale). Population of those splits: 98.8-100% unsafe-like in every SAE.
  Tables in `runs/irc/` (rules.json, quantities.csv, rule1/2.csv,
  population.csv, alignment.csv, alignment_groups.csv, flips.csv,
  latents_kin.csv); per-set arrays in `runs/irc/raw/` on the DGX only (1.9 GB).
- **WP3e group ablation across SAE seeds, run and registered rules applied
  (labels job 9725, smoke 9726, full job 9727, commit a4daebf, 14 h 10 min;
  14.4 GPU-h in all; design in section 5, implementation choices in
  DECISIONS.md, no amendment).** Seeds 1 and 2 of L1024 k8, L4096 k16, L4096
  k32 at `blocks.7`, WP3c design unchanged (same 50k held-out and 50k matching
  jets, 999 energy-matched nulls, same controls and rules); seed 0 is the WP3c
  run. Seed-0 labels recomputed through the criterion (b) code path reproduce
  `runs/criteria` exactly. Physics groups tested (seeds 0 / 1 / 2): 10 / 10 / 10,
  11 / 10 / 11 (seed 1 has no is_muon group of 10), 11 / 11 / 11. **Rules 1 and 2
  pass in every seed and config** (ablating every latent leaves accuracy 0.1939 /
  0.1927 for L1024 k8 seeds 1 / 2, 0.1956 / 0.1608 for L4096 k16, 0.1191 / 0.1588
  for L4096 k32; jet_phi / jet_eta control p >= 0.386 in seeds 1 and 2). **Claimed,
  accuracy loss vs mean of the matched null.** L1024 k8 seed 1: mass 0.0899 vs
  0.0154, sdmass 0.0071 vs 0.0015, tau3 0.0051 vs 0.0007; seed 2: mass 0.0809 vs
  0.0172, width 0.0369 vs 0.0029. L4096 k16 seed 1: mass 0.0394 vs 0.0054, tau3
  0.0058 vs 0.0007; seed 2: mass 0.0410 vs 0.0067, tau2 0.0043 vs 0.0007. L4096
  k32 seed 1: mass 0.0910 vs 0.0085, tau2 0.0244 vs 0.0037; seed 2: mass 0.0571
  vs 0.0169 (p 0.013), tau2 0.0063 vs 0.0007, tau3 0.0038 vs 0.0004. **Rejected
  by BH but poorly matched (rule 3, not claimed):** ptd in L1024 k8 seed 2 (loss
  0.0436, energy ratio 0.73) and L4096 k32 seed 2 (0.0836, 0.79). Other groups
  outside 0.8-1.25 in seeds 1 and 2 (none rejected): n_constituents in every seed except L4096 k16
  seed 0 (seeds 1, 2: 1.71-3.56); tau4 (L1024 k8 s1 0.79, L4096 k16 s2 0.67, L4096 k32 s2
  1.44); ptd (L4096 k16 s1 0.73 and s2 0.71, L4096 k32 s1 1.49);
  width (L4096 k16 s1 0.70); tau3 (L1024 k8 s2 0.71); tau1 (L4096 k32 s1 0.77).
  **Cross-seed rule (claimed in >= 2 of 3 seeds):** L1024 k8: mass (3 of 3),
  sdmass (seeds 0, 1), tau3 (0, 1), width (0, 2) replicated; tau2 and tau21
  claimed in seed 0 only (seed 1 p 0.035 / 0.204, seed 2 p 0.026 / 0.070, not
  rejected by BH). L4096 k16: mass (3 of 3), tau2 (0, 2) replicated; ptd (seed 0
  only; poorly matched in 1 and 2) and tau3 (seed 1 only). L4096 k32: mass and tau2
  (3 of 3) replicated; ptd (seed 0 only; poorly matched in 1 and 2) and tau3 (seed
  2 only). Of the 12 WP3c claims, 8 replicate and 4 do not (L1024 k8 tau2, tau21;
  L4096 k16 and k32 ptd). So mass replicates in every config and tau2 in both L4096 configs; the
  WP3c ptd claims (L4096 k16, k32) do not replicate under the rule, because in
  seeds 1 and 2 the ptd group's decoded energy is outside the matching window
  (and in seed 2 of L4096 k32 it is rejected by BH as well). **Reading:** for these
  groups, removing the latents aligned with the observable matters more than
  removing energy-matched random latents for most SAE initialisations; it does
  not make individual latents identifiable and does not test other models, jets
  or generators. **Exploratory, outside the rules.** (i) Group sizes vary by up
  to ~30% across seeds (e.g. L4096 k32 mass 371 / 313 / 329, tau2 106 / 89 / 97);
  decoded-energy fractions of the eligible latents: mass 2-8%, tau2 0.4-2%,
  n_constituents 18-63%. (ii) Subspace overlap (mean cos^2 of principal angles vs
  999 random eligible group pairs of the same sizes): for the replicated groups
  smaller than the 128-dim residual stream it exceeds every or nearly every
  random pair, p 0.001-0.002 (L1024 k8 sdmass 0.53-0.58 vs null 0.40, tau3
  0.60-0.61 vs 0.46-0.47, width 0.53-0.62 vs 0.42-0.46; L4096 k16 tau2 0.64-0.68
  vs 0.57-0.60; L4096 k32 tau2 0.81-0.88 vs 0.80-0.86), so the excess is small
  where groups are large. L1024 k8 mass (114-119 latents) is not above random
  (0.93-0.94 vs 0.93-0.94; p 0.015, 0.641, 0.834); mass in L4096 k16 and k32
  (180-371 latents) spans all 128 dimensions, so its overlap is 1 by construction
  and says nothing. The null is not energy matched, so part of the excess may come
  from aligned latents sharing the high-variance directions of the activations.
  (iii) Partner fractions at decoder |cos| > 0.9 between seeds' groups are low:
  0-15% (mass 0-7%, tau2 1-2%, sdmass 0%). The groups that replicate do so as
  partly shared subspaces, not as matching latents. Also: in L4096 k32 seed 1,
  ablating the n_constituents group (215 latents, energy ratio 3.22) costs 0.270
  in accuracy (null 0.141); poorly matched, not claimed. Tables in
  `runs/group_ablation_seeds/` (configs.csv, per_seed_groups.csv, cross_seed.csv,
  cross_seed.json, group_sizes_energies.csv, subspace_overlap.csv, the per-seed
  result and decision JSONs, and the seed labels in `labels/`).
- **WP3g generator masses removed, ParT_kin (job 9818, commit 8e5713f, 2 min
  11 s, 0.04 GPU-h; smoke 9817; design in section 5, no amendment).** 50,000
  evaluation jets, inputs rebuilt with the constituent-sum jet axis; the
  unmodified rebuild gives accuracy 0.7461 [0.7424, 0.7499] and macro AUC 0.9657.
  Only energies change (3-momenta kept). Changes vs the unmodified jets, paired
  bootstrap (1,000 resamples), 95% CI: **(a) all massless:** accuracy -0.1059
  [-0.1101, -0.1022] (to 0.6402), macro AUC -0.0230 [-0.0237, -0.0224], 27.3% of
  predictions flip. **(b) muons massless:** -0.0163 [-0.0178, -0.0149], AUC
  -0.0041, flips 3.6%. **(c) charged hadrons at the pion mass:** -0.0221 [-0.0245,
  -0.0195], AUC -0.0055, flips 10.2%. **Control, masses permuted within each jet:**
  -0.1150 [-0.1189, -0.1114], AUC -0.0377, flips 25.1%. Per-class recall changes
  claimed (BH q 0.05 over 10 classes; p from the paired bootstrap, minimum 0.002):
  (a) 9 of 10 (not Hbb +0.002): Hgg -0.433, Wqq -0.196, QCD -0.169, Hcc -0.113, Zqq
  -0.112, Hqql -0.053, Tbl -0.022, and increases H4q +0.028, Tbqq +0.009; (b) 9 of
  10 (not H4q): Hbb -0.099, Hqql -0.037, Tbl -0.017, Hcc -0.012, Zqq -0.011, Tbqq
  -0.010, and small increases QCD, Hgg, Wqq (+0.003 to +0.010); (c) all 10: Hbb
  -0.104, Hgg -0.056, Hcc -0.042, Zqq -0.039, Tbl -0.022, Tbqq -0.013, QCD -0.007,
  increases Wqq +0.029, H4q +0.024, Hqql +0.008; control all 10, all drops (Hqql
  -0.273, Hcc -0.218, Tbl -0.185, Wqq -0.154, Hbb -0.141, ...). **The registered
  semileptonic expectation did not hold:** the two largest drops are Hgg and Wqq
  for (a) and Hbb and Hqql for (b) (Tbl is 5th in (b), -0.017), although jets with
  a muon are most common in Tbl (58.5%) and Hqql (52.3%), then Hbb (31.8%). Under
  (a), lost Hgg jets go mostly to Hbb and H4q and lost Wqq jets to Zqq. **Reading:**
  ParT_kin uses the generator masses: setting them to zero costs 0.106 in
  accuracy, the muon mass alone 0.016 (largest in Hbb, where muons come from
  semileptonic b decays) and kaon/proton masses 0.022. The permuted-mass control
  is not a null: scrambling which particle carries which mass is at least as
  damaging as removing the masses (0.115), so it shows that the mass-identity
  assignment matters, not that the change of inputs is harmless; there is no
  unaffected control in this design. Tables in `runs/mass_removal/`
  (results.json, per_class.csv).
- **WP3f classifiers on the known observables alone (job 9820, commit 233dc4f,
  CPU only, 24 min 30 s, 0 GPU-h; smoke 9819; design in section 5,
  implementation choices in DECISIONS.md, no amendment).** Features: the WP3b
  known_all set (101 log EFPs + m_J, m_SD, tau21, tau32, n_const, p_T D, w),
  computed by the WP3b code path (identical to `concept_erasure`'s columns, max
  |diff| 0); fit jets 200k, evaluation jets 50k; 95% CIs from 1,000 bootstrap
  resamples. At 200k fit jets: **MLP accuracy 0.5996 [0.5953, 0.6038], macro AUC
  0.9225 [0.9212, 0.9239]; gradient-boosted trees 0.5784 [0.5737, 0.5828], AUC
  0.9133; logistic regression 0.5374 [0.5328, 0.5416], AUC 0.8860.** ParT_kin on
  the same jets: 0.7461 [0.7424, 0.7499], AUC 0.9657. Learning curve (50k / 100k
  / 200k): MLP 0.5878 / 0.5928 / 0.5996, HGB 0.5656 / 0.5715 / 0.5784, logistic
  0.5281 / 0.5329 / 0.5374. **L = 0.5996 (MLP); 0.7461 - L = 0.146** (paired CI vs
  ParT_kin's logits [0.142, 0.150]). The curve is **not flat**: the MLP's 100k ->
  200k gain is +0.0068 [+0.0043, +0.0094], so by the registered reading 0.146 is
  an **upper estimate only** of what ParT_kin uses beyond these observables (a
  better classifier or more jets could close part of it). Per-class recall of the
  MLP (ParT_kin in brackets): QCD 0.664 (0.729), Hbb 0.331 (0.628), Hcc 0.373
  (0.593), Hgg 0.604 (0.721), H4q 0.626 (0.781), Hqql 0.700 (0.873), Zqq 0.451
  (0.575), Wqq 0.623 (0.706), Tbqq 0.879 (0.904), Tbl 0.745 (0.950); the largest
  shortfalls are Hbb (-0.30), Hcc (-0.22) and Tbl (-0.21), where flavour and the
  lepton carry information these observables lack. Exploratory, adding tau1-tau4:
  MLP 0.6020, HGB 0.5814, logistic 0.5399 (+0.002 to +0.003). **Reading:** with
  WP3b (linear erasure of known_all at `cls_blocks.1` leaves 0.413 of 0.746),
  ParT_kin's use of information beyond the known observables is bracketed, not
  measured: a flexible classifier on them reaches 0.600 and the curve is still
  rising. Tables in `runs/known_classifiers/` (results.json, summary.csv).
- **WP3i per-particle IRC test of SAE latents at `blocks.7` (job 9825, commit
  4aba4e8, code as in e53ffce, 59 s, 0.02 GPU-h; smoke 9823; design in section 5,
  implementation choices in DECISIONS.md, no amendment).** Exact collinear split
  of the hardest constituent (keep mode) on 49,999 evaluation jets (1 at the
  128-particle limit). The daughters' inputs equal the parent's except log pT and
  log E lower by log 2 (exactly for pT, to 4e-5 for E). Classified latents (firing
  at the parent on >= 200 jets), kin / kin_random / kin_shuffled: L1024 k8 159 /
  331 / 124, L4096 k16 504 / 671 / 415, L4096 k32 730 / 855 / 1096. **Additive: 0
  in every SAE, trained and controls. Copying: 0 in the trained and shuffled SAEs;
  3 / 8 / 28 in the random-init controls. Everything else is "neither".** Median
  residuals of the trained SAEs: A 1.55-1.63, C 0.82-0.89, S 0.23-0.31 (random-init
  A 1.05-1.15, C 0.21-0.24, S 0.13-0.16). No trained latent comes near the additive
  threshold even ignoring S (smallest A 0.53 / 0.30 / 0.32; 10th percentile
  0.76-0.85); 11 / 22 / 28 have S <= 0.1. Jets where a trained latent fires on a
  daughter but not on the parent are common (median n_J / n_parent 1.37 for L4096
  k16, random-init 1.09): splitting the hardest particle changes which latents fire,
  rather than splitting their activation. **Rule 1:** not claimed in any config
  (0 vs 0 additive, Fisher p = 1 against both controls). **Rule 2:** not claimed
  (no additive latent; aligned classified latents 73 / 124 / 251, of which 51 / 84
  / 155 have an IRC-safe best observable; p = 1). No additive examples exist.
  **Reading:** at the level of single particle tokens, no blocks.7 latent treats
  an exact collinear split as additive, so none behaves like a per-particle term
  of an IRC-safe sum; this agrees with the WP3d population result (97-100% [corrected 2026-11-29 from '98-100%', see WP3d above]
  unsafe-like). The random-init model, which has no learned pT dependence, keeps a
  few latents nearly unchanged on the halves (copying). Tables in
  `runs/irc_tokens/` (rules.json, population.csv, latents_kin.csv, meta.json).
- **WP3h the WP3b, WP3d and WP3g tests on ParT_full (job 9826, commit
  4aba4e8, code as in e53ffce, 42 min 58 s, 0.72 GPU-h; smoke 9824; design in
  section 5, implementation choices in DECISIONS.md, no amendment).** Accuracy
  through `jetsae.inputs` on the 30k validation jets: 0.8595 with the file's jet
  variables, 0.8597 with the constituent-sum axis (validated 0.8595 +- 0.0020).
  **(i) LEACE at `cls_blocks.1`, exactly as WP3b** (200k fit, 50k evaluation jets,
  999 rank-matched nulls; base accuracy 0.8596): calibration passes (jet_eta p
  0.874, jet_phi p 0.157); the label control costs 0.7835. **Claimed: efp, known_all,
  n_constituents, tau21, tau32, the same five concepts as for ParT_kin**; mass,
  sdmass, ptd and width are rejected by BH but fail rule 2 (the probe stays above
  its limit after erasure), as for ParT_kin's mass, sdmass, ptd, width. Losses
  (ParT_kin in brackets): known_all 0.3006 (0.3333), mass 0.2264 (0.2680), sdmass
  0.2279 (0.2426), width 0.2136 (0.2130), efp 0.2055 (0.2521), tau21 0.1679
  (0.1705), tau32 0.1133 (0.1234), n_constituents 0.1091 (0.1442), ptd 0.0864
  (0.1229); null means 0.026-0.049. Erasing known_all leaves 0.5590 (ParT_kin
  0.4128), 0.459 above chance (upper bound). **(ii) IRC response, exactly as WP3d**
  (49,999 jets): rule 1 passes in the primary modes (fails in the secondary modes,
  as for ParT_kin: m_J unsafe-like and m_SD undetermined under the charged-pion soft
  particle). **Logits and all eight probes are unsafe-like under the exact
  collinear split (keep and scale) and the massless soft emission, as for
  ParT_kin**; probe classes match their observable's only for n_constituents (both)
  and ptd (collinear), as for ParT_kin. Under the charged-pion soft particle
  (secondary) the logits and the tau32 probe are undetermined (ParT_kin:
  unsafe-like), so the logits are mass-sensitive in the soft mode. Magnitudes are
  smaller: logits R 0.065 (ParT_kin 0.123) for the keep split, 0.012 (0.194) for a
  massless particle at f = 1e-5 with slope +0.18 (ParT_kin -0.36); predictions
  flipped 2.6% (7.3%) for the split and 0.4% (11.3%) at f = 1e-5. **(iii) Mass
  removal:** all massless -0.0175 [-0.0194, -0.0155] in accuracy (ParT_kin -0.1059),
  macro AUC -0.0029, flips 6.1%; BH-claimed recall drops in 6 classes (Hgg -0.060,
  Zqq -0.053, Hcc -0.030, QCD -0.018, Hbb -0.006, Tbl -0.004); permuted control
  -0.0258 [-0.0281, -0.0236] (ParT_kin -0.1150), 8 classes. **Registered
  expectations: both held.** Mass removal costs ParT_full about one sixth of what it
  costs ParT_kin (0.018 vs 0.106), consistent with explicit PID taking over from
  the generator masses; the IRC classes of the logits and readouts are the same as
  for ParT_kin in the primary modes (only the secondary pion mode differs), so the
  unsafe-like behaviour is not specific to the kinematics-only checkpoint, although
  ParT_full responds several times less. Tables in `runs/part_full/` (check.json;
  erasure/ cls_blocks.1.json, decision.json; irc/ rules.json, response_meta.json,
  quantities.csv, rule1.csv, rule2.csv, flips.csv; mass_removal/ results.json,
  per_class.csv).
- **WP4 supervisor-requested controls (WP4_CONTROLS.md; full specification
  run as GPU job 11125, commit bef3832, 17 min 48 s, 0.30 GPU-h; designs, amendment and run
  records in DECISIONS.md 2026-12-09; tables in runs/wp4_gpu/, numbers in
  runs/wp4/SUMMARY.md).** While small-b200 looked blocked, the same code also ran on the
  login-node CPU, on a reduced sample (50k fit / 5k eval jets) for P1b, P1c and P3b-d
  (runs/wp4/, runs/wp4/reduced/). All pre-set readings have the same outcome in both; the
  numbers below are the full specification. P4 (fine-tuning without masses) ran last, as job 11154
  (below); it is not in Zenodo v1.1.0 and is in v1.2.0 and the submitted paper.
  **P1a:** EFN eval accuracy 0.3563, PFN 0.5386 (20-epoch cap); readout R^2 EFN/PFN: mass
  0.780/0.817, width 0.999/0.994, n_const 0.223/0.999, EFP median 0.824/0.823. Rule 1
  passes for both. **EFN: logits, all 8 readouts and all 101 EFP readouts safe-like** in
  collinear keep/scale and soft massless/pion (mass readout R 1.3e-6 collinear, 9.9e-5 soft,
  slope 1.00; floor 6.6e-4; flips 0.0000 / 0.0002). **PFN: all unsafe-like** (mass 0.056 /
  0.068, slope -0.00; logits 0.172 / 0.057; flips 13.7% / 4.7%). Pre-set readings held: the
  method detects safety (EFN) and unsafety (PFN). **P2:** EFN 108 of 108 classified terms
  additive (A = 0); PFN 1 of 94 additive (A 0.093), 93 neither (A median 0.50). Pre-set reading
  held. **P1b (ParT_kin cls_blocks.1, accuracy 0.7461):** erasing n_const (rank 19) or n_const
  + ptd (rank 38) lowers readout R^2 (mass 0.921 -> 0.560 / 0.447, EFP median 0.873 -> 0.532
  / 0.462; n_const -> 0.000); every refitted readout and all 101 EFP readouts stay
  unsafe-like, with larger R (mass, keep split: 0.066 -> 0.132 / 0.179; soft f = 1e-5:
  0.255 -> 0.441 / 0.382). Pre-set reading: the mass/EFP response is not carried by the
  linear multiplicity direction. **P1c:** covariance-null median R 0.125 (keep split), 0.161
  (soft f = 1e-5); original mass, sdmass, width, tau21, n_const and EFP-mean readouts sit at
  percentiles 0-35 in all three collinear sets (at or below the null median: they move like
  a generic direction there); ptd 98-100, tau32 44-93; under soft f = 1e-5 mass 95, tau32 98,
  n_const 4. Refitted mass readout after erasing n_const+ptd: percentiles 90-100.
  **P1d:** mass readout residual sd 0.281 of sd(y); R / residual sd 0.235 (keep split), 0.905
  (soft f = 1e-5); signed shifts mass +0.004 / +0.242, ptd -0.273 / -0.096. **P1e:** weaver
  clamps Delta, kT, z and m^2 at eps = 1e-8; exact-split daughters sit at lnDelta = lnkT =
  -18.42 in 100% of jets (lnm2 at the clamp in 29%); none of the 43.6M real pairs of the
  unperturbed jets is at the clamp; smallest Delta R per jet: median 3.5e-3, min 7.2e-6, below
  1e-4 in 0.12% and below 1e-3 in 6.7% of jets. **P1f:** histograms in runs/wp4/irc_hist.npz.
  **P3a (200k fit jets):** Spearman mass-sdmass 0.83, mass-width 0.80, n_const-ptd -0.79,
  tau2-n_const 0.76, mass-tau21 -0.05, mass-tau32 -0.23, EFP PC1-mass 0.86; ridge R^2 of each
  scalar from the 101 log EFPs: tau21 0.945, width 0.906, tau2 0.896, n_const 0.747, mass
  0.732, sdmass 0.707, tau32 0.667, ptd 0.648 (20-bin argmax accuracy 0.14-0.23, chance 0.05).
  **P3b:** increments over erasing {mass, n_const}: tau21 +0.091 (null 0.048, p 0.001,
  claimed), tau32 +0.076 (null 0.048, p 0.001, claimed), efp +0.081 (null 0.025, p 0.001,
  claimed); n_const given mass +0.112 (p 0.001, claimed); mass given n_const +0.236 (p 0.001,
  BH-rejected but incomplete: mass-bin probe 0.088 > limit 0.072, not claimed). Residualised
  tau21 alone: loss 0.161, null 0.053, p 0.001, complete. (Reduced CPU run: tau32 p 0.126.)
  **P3c:** known_all_binned erases rank 111 of 128 (near-total; informative only relative to
  its null): accuracy 0.135, loss 0.611 vs null 0.534 [q95 0.560], p 0.001, probes complete.
  known_all_massbinned: rank 53, accuracy 0.268 (continuous known_all: 0.413), loss 0.478 vs
  null 0.196, p 0.001; EFP and continuous scalars complete, mass/sdmass bin probes 0.079 /
  0.081 incomplete. **P3d (base 0.7461):** massless -0.1059 [-0.1101, -0.1022], permuted
  -0.1150, muons massless -0.0163, pion mass -0.0221, muons at the pion mass -0.0370 [-0.0389,
  -0.0350] (Hqql -0.143, Tbl -0.118, Hbb -0.097), matched-momentum null -0.0013 [-0.0019,
  -0.0007] (flips 0.7%; 3 classes at -0.003). Pre-set reading held: the matched-momentum
  null costs much less than massless. Input shifts: massless moves ln m^2 by 0.186 and e_log by
  4.8e-4; the matched null moves ln m^2 by 0.001 and e_log by 4.7e-4. Muons (11,613): the
  ln E - ln pT shift between muon and pion mass has median 6e-7, 99% 2.1e-3; above 1e-5 for 25%
  and above the float32 spacing of the standardised input for 59%.
  **P4 (job 11154, commit c479066, 20 min, 0.34 GPU-h):** one epoch of fine-tuning on 1M new
  jets (25,000-44,999), AdamW lr 1e-4 cosine, batch 512. Accuracy on 50k eval jets
  (unmodified / massless inputs): pretrained 0.7461 / 0.6402; fine-tuned massless 0.6545 /
  0.6844; fine-tuned unmodified 0.7326 / 0.6447. Information content of the masses, acc(ii,
  unmodified) - acc(i, massless) = +0.0482 [+0.0453, +0.0513]: fine-tuning without masses
  recovers 0.044 of the 0.106 massless drop. The unmodified control loses 0.0135 [0.0113,
  0.0156] against the pretrained checkpoint.
  Reading: of the 0.106 drop of the pretrained model, 0.044 (about 40%) is adaptation, the
  cost of evaluating a model trained with masses on inputs without them, which one epoch of
  massless fine-tuning recovers. The rest is not recovered: 0.062 below the pretrained
  checkpoint, or 0.048 [0.045, 0.051] against the like-for-like control (same steps, with
  masses). The 0.048 is the information content of the masses for a tagger allowed to adapt.
  Masses remain a real source of information, at about half the size of the fixed-model
  drop; the 0.106 measures ParT_kin's dependence on them, as the paper states.
- End-to-end smoke run on 10k jets works (CPU). Numbers from it are not
  physics: too few jets, five classes, 48% dead latents.

## 5. Work plan (GPU cluster)

**WP1. Scale up extraction (1 to 2 weeks).** All 5 M validation jets (or a
balanced 2 M subset) for `kin` and `full`, all hook points. Store particle
tokens for a subset too: per-token SAEs are the standard in language-model
work and may give cleaner features than pooled vectors.

**WP2. SAE training and validation protocol (3 to 4 weeks).**
- Sweep latents (512 to 8192) and k (8 to 64) per hook point; report held-out
  FVU vs L0 curves.
- Handle dead latents (auxiliary-k loss or resampling).
- Replication: train 3 to 5 seeds; keep only features that reappear across
  seeds (decoder cosine > 0.9). Follow the strict protocol of arXiv:2608.26090.
- **Null controls:** SAEs on a randomly initialised ParT and on shuffled
  activations. Features that survive these are architecture artifacts, not
  learned physics.

**WP3. Atlas and IRC study (4 to 6 weeks).**
- Layer by layer: fraction of activation variance explained by EFPs,
  IRC-unsafe observables, PID / track information (full model only).
- Per-latent IRC response vs perturbation size (kin model; perturbed
  particles have no meaningful PID / track features). Pre-registered as WP3d.
- Readout weight: score each `cls_blocks.1` latent by how strongly its
  decoder direction reaches the logits through `norm` + `fc` (most `norm`
  channels have ~zero gain, so many residual directions are invisible to the
  classifier). Latents with negligible readout are flagged and not
  interpreted as important for the classification.
- Causal tests: ablate or clamp latents and measure the change in each class
  score. This separates features the classifier uses from features it merely
  carries.

**WP3b. Concept-level causal analysis (pre-registered 2026-11-07, before any
full-scale number).** Motivation: individual SAE latents are not identifiable
(replication) and single-latent ablations rarely matter (redundancy), so the
causal question is asked of whole concepts instead. Code:
`scripts/concept_erasure.py`, `src/jetsae/erasure.py`, job
`slurm/iitmandi/erasure.sbatch`.
- Method: LEACE (arXiv:2306.03819), our implementation, which matches the
  reference `concept-erasure` package (shrinkage and trace constraint off) to
  1e-6 in a test. Model ParT_kin; hooks `cls_blocks.1` (jet level) and
  `blocks.7` (every particle token; jet-level concept shared by the jet's
  tokens; the forward pass resumes from the hook).
- Jets: fit on jets 20,000-23,999 of each of the 50 validation files (200k),
  evaluate on jets 24,000-24,999 (50k). Neither range was used before.
- Concepts: mass, sdmass, tau21, tau32, n_constituents, ptd, width as one-hot
  of 20 equal-population bins (fit jets), so non-monotonic use such as a mass
  window is erased too; `efp` = log EFPs d <= 5 (continuous); `known_all` =
  efp + the seven raw scalars (continuous). Concept columns standardised;
  directions of W Sigma_xz with singular value <= 0.01 dropped (reference
  default). The erased rank is reported.
- Controls: `label` (positive control: must destroy accuracy), `jet_phi`
  (ParT_kin inputs are phi-invariant: expect rank ~0 or a null-sized loss),
  `jet_eta` (encoded through particle energies, expected irrelevant).
- Null: 999 erasers of random subspaces of the same rank in the same whitened
  coordinates, with directions drawn from the between-jet covariance (W B W,
  B = covariance of per-jet mean activations). At `cls_blocks.1` this is
  uniform over the whitened support; at `blocks.7` it matches the fact that a
  jet-level concept can only correlate with between-jet variation (amended
  2026-11-07 after the smoke test, see DECISIONS.md). Statistic: overall
  held-out accuracy loss;
  one-sided p = (1 + #{null loss >= loss}) / 1000. Per-class losses and
  p-values are reported as exploratory.
- Decision rules, fixed now:
  1. Calibration: at a hook, if `jet_eta` or `jet_phi` has p <= 0.05, the
     null is treated as miscalibrated there; results are reported, not
     claimed.
  2. Erasure check: a concept's erasure counts as complete only if a linear
     probe on held-out activations after erasure is at most chance + 0.02
     (categorical: 2-fold logistic accuracy vs majority rate) or R^2 <= 0.02
     (continuous). Incomplete erasures are reported and flagged.
  3. Claims: per hook, BH at q = 0.05 over the nine physics concepts (seven
     scalars, efp, known_all), only for concepts passing rule 2, only at
     hooks passing rule 1.
  4. "Beyond known physics" is the accuracy left after erasing `known_all`,
     compared with no erasure, with the matched null and with chance (0.1).
     Linear erasure leaves non-linear information, so this is an upper
     bound on what the model uses beyond known observables, and is stated so.
- Reading `blocks.7`: erasure is applied to each token separately, and
  class attention can recombine tokens non-linearly, so the positive control
  is much weaker there (smoke: label erasure costs 0.19 at `blocks.7` vs
  0.64 at `cls_blocks.1`). Losses at `blocks.7` are lower bounds on reliance.
- Group ablation of SAE latents by best-aligned observable: see WP3c.

**WP3c. Group ablation of SAE latents (pre-registered 2026-11-18, before any
group-ablation number exists).** Question: does removing all the SAE latents
aligned with one observable hurt ParT_kin more than removing random latents
that carry the same decoded energy? Code: `src/jetsae/groups.py`,
`scripts/group_ablation.py`, `scripts/group_ablation_rules.py`, job
`slurm/iitmandi/group_ablation.sbatch`.
- SAEs: seed-0 kin SAEs at `blocks.7` (200k-jet sweep, `runs/sae_tokens`), the
  three configs that pass the registered replication gate: L1024 k8, L4096 k16,
  L4096 k32.
- Groups: eligible latents (held-out frequency >= 1e-4) with best |Spearman| >=
  0.3, grouped by `best_observable` in `runs/criteria/`. A group is tested if it
  has at least 10 latents in that config.
- Ablation: subtract scale x z_i x d_i of every group latent from every particle
  token where it fires (the SAE error term stays in), then finish the forward
  pass from `blocks.7`.
- Jets: held-out 24,000-24,999 of each of the 50 validation files (50k);
  matching 20,000-20,999 (50k). The SAEs were trained on, and their latents
  labelled with, jets 0-3,999 only. Both ranges were used in WP3b (eval and fit
  jets), so they are unseen by the SAEs but not unused.
- Null: 999 random groups of the same size from the other eligible latents of
  the same SAE. Each member is drawn uniformly from the 10 unused latents
  nearest in log10 decoded energy (sum of (scale x z)^2 over the matching jets).
  Statistic: overall held-out accuracy loss; one-sided p = (1 + #{null loss >=
  loss}) / 1000. Per-class losses are exploratory.
- Controls: positive, ablate every latent. Negative, per config, the N latents
  with the largest |Spearman| between their per-jet summed activation and jet
  phi, and likewise for jet eta (matching jets, among eligible latents with
  best |Spearman| < 0.3); N is the median physics-group size of that config.
- Decision rules, fixed now, per config:
  1. Pipeline: ablating every latent must cost at least 0.10 in accuracy.
  2. Calibration: if the jet_phi or jet_eta control has p <= 0.05, the config is
     reported, not claimed.
  3. Matching: a group counts only if its decoded energy is 0.8-1.25 times the
     mean of its null groups; others are flagged and not claimed.
  4. Claims: BH at q = 0.05 over all physics groups tested in that config, only
     for groups passing rule 3, only in configs passing rules 1 and 2.
- Exploratory, outside the rules above (added 2026-11-18 before the full run,
  see DECISIONS.md): a second p-value per physics group against 999 matched
  random groups drawn only from aligned latents of other observables, to read
  whether an effect is specific to the observable.
- Reading: a claim says that this group of latents matters more than random
  latents of equal decoded energy in this SAE. It does not say the model
  computes the observable, and single-seed latents are not identifiable
  (section 4). Agreement across the three configs is descriptive.
- Cost gate: if the GPU smoke test projects more than 12 GPU-h, stop and report
  before the full run.

**WP3d. IRC response of ParT_kin (pre-registered 2026-11-23, before any
IRC number exists).** Question: when a jet is changed by an exact collinear
splitting or by one soft emission, does ParT_kin, its linear readouts of known
observables, and its SAE latents respond like IRC-safe observables (response
vanishes as the perturbation goes to zero) or like IRC-unsafe ones (response
stays finite)? This tests the "what does ParT know about QCD" claim directly,
instead of only through alignment with observables we chose. Code to write:
`scripts/irc_response.py`, `scripts/irc_rules.py`, job
`slurm/iitmandi/irc.sbatch`; perturbations from `src/jetsae/irc.py`, extended
as below. Inputs are rebuilt from perturbed 4-vectors with `jetsae.inputs`.
- Jets: held-out 24,000-24,999 of each of the 50 validation files (50k, the
  WP3b/WP3c evaluation jets). Probes are fitted on 20,000-23,999 (200k, the
  WP3b fit jets). Jets already at the 128-particle padding limit cannot take an
  extra particle; they are excluded and their number reported.
- Perturbations (one per jet, fixed seeds):
  - Collinear: split the hardest constituent with z = 0.5. Exact (angle 0) is
    the test point; near-collinear angles 1e-3, 1e-2, 1e-1 give the curve.
    Mass handling, primary `keep`: each daughter keeps the parent's rest mass
    (E recomputed from its momentum), because JetClass four-vectors carry
    generator masses that ParT uses to identify particles (section 4, muon
    finding); halving a mass would test that cue, not collinear safety.
    Secondary `scale`: exact four-momentum split (daughter mass z x m). A
    classification that differs between the two is flagged mass-sensitive.
    Exploratory: a random constituent instead of the hardest; z = 0.1.
  - Soft: one particle with energy fraction f in {1e-5, 1e-4, 1e-3, 1e-2} of
    the jet energy, uniform in Delta R < 0.8 around the jet axis. Primary
    massless; secondary charged-pion mass (0.13957 GeV), where f fixes the
    momentum instead (at f = 1e-5 the energy would be below the pion mass).
  - Noise floor: a random permutation of the constituent order (ParT is
    permutation invariant up to float error). Every quantity's permutation
    response is its noise floor.
- Quantities y, each standardised by its standard deviation over the
  unperturbed evaluation jets; response R_y = mean over jets of |Delta y| / sd(y):
  1. Output: the ten ParT_kin logits (R averaged over classes). Exploratory:
     prediction-flip rate and accuracy change.
  2. Linear readouts at `cls_blocks.1`: ridge probes (fitted on the fit jets)
     for m_J, m_SD, w, tau21, tau32, n_const, p_T D, and the 101 log EFPs
     (R averaged over EFPs).
  3. SAE population at `blocks.7`: per-jet summed activation of every eligible
     seed-0 latent (held-out frequency >= 1e-4) of the three gated configs
     (L1024 k8, L4096 k16, L4096 k32). Controls: random-init ParT_kin with its
     own random-init SAEs on the same perturbed jets, and the shuffled-control
     SAEs applied to real ParT_kin activations, as in criterion (b).
  4. References, computed on the same perturbed jets with
     `jetsae.observables`: IRC-safe m_J, m_SD, w, tau2, tau3 and the log EFPs;
     n_const (IR and collinear unsafe); p_T D (collinear unsafe, infrared
     safe: a soft particle changes it in proportion to its energy); tau21 and
     tau32 (Sudakov safe) reported separately.
- Classification of each quantity, per perturbation type (95% CIs from 1,000
  bootstrap resamples of jets). The scale is set by multiplicity: R_ref is
  the response of n_const at the test point (about 1/sd(n_const)), and the
  floor term max(10 x noise floor, 0.01 x R_ref) keeps float error and the
  tiny mass shift of the `keep` split from counting as a response.
  - Collinear (test point: exact split): "unsafe-like" if the lower CI of R
    exceeds 0.1 x R_ref; "safe-like" if the upper CI is below the floor term;
    otherwise undetermined.
  - Soft (test point: f = 1e-5): "unsafe-like" if the lower CI of R exceeds
    0.1 x R_ref and the slope of log R vs log f over f = 1e-5, 1e-4, 1e-3 is
    <= 0.2; "safe-like" if that slope is >= 0.5 (lower CI) or the upper CI of
    R is below the floor term; otherwise undetermined.
- Decision rules, fixed now:
  1. Reference check: the rules must classify the EFPs (median over EFPs), m_J
     and m_SD as safe-like and n_const as unsafe-like under both
     perturbations, and p_T D as unsafe-like (collinear) and safe-like (soft).
     If not, the classification is miscalibrated; results are reported, not
     claimed.
  2. Output and readouts: classes of the logits and of each probe are reported
     as claims if rule 1 passes. The main comparison is whether each probe's
     class matches its observable's own class (for example, whether the
     model's linear multiplicity readout is collinear-unsafe like n_const).
  3. Population: per config and perturbation type, the fraction of eligible
     latents classified unsafe-like, trained vs each control; claim a
     difference only if a two-sided Fisher exact test gives p <= 0.05 against
     both controls, BH at q = 0.05 over 3 configs x 2 perturbations.
  4. Alignment vs IRC class: among aligned latents (best |Spearman| >= 0.3),
     association between "best observable is unsafe for this perturbation"
     (collinear: n_const, p_T D; soft: n_const) and "latent unsafe-like",
     Fisher exact test per config and perturbation, BH at q = 0.05 over the six
     tests. Per-group tables are exploratory.
- Reading: a safe-like classification means the response vanishes within the
  tested range at detector level (Delphes constituents), not that a quantity
  is IRC safe to all orders. ParT is not IRC safe by construction (every
  particle is a token), so an unsafe-like output is expected; the physics
  content is in which readouts and which latents behave like which
  observables.
- Cost gate: if the smoke test (1k jets) projects more than 6 GPU-h, stop and
  report before the full run. Expected cost: well under 2 GPU-h (forward
  passes and SAE encodings only).

**WP3e. Group ablation across SAE seeds (pre-registered 2026-11-24, before any
seed-1 or seed-2 group label or group-ablation number exists).** Question: do the
WP3c group-ablation claims survive a change of SAE initialisation? Individual
latents do not replicate across seeds (section 4), but a group is defined by the
observable it tracks, so if ParT_kin stores that observable in a subspace, every
seed's group should matter. This tests sensitivity to SAE initialisation only: all
seeds share the same activations, jets and model. Code: extend
`scripts/group_ablation.py` and `scripts/group_ablation_rules.py` with a
`--sae-seed` option; labels with the alignment part of `scripts/criteria.py`; job
`slurm/iitmandi/group_ablation_seeds.sbatch`.
- SAEs: seeds 1 and 2 of the three gated kin configs at `blocks.7` (L1024 k8,
  L4096 k16, L4096 k32; 200k-jet sweep, `runs/sae_tokens`), already trained for
  the replication test. Seed 0 is the WP3c run, reused unchanged.
- Labels: for seeds 1 and 2, compute eligibility (held-out frequency >= 1e-4) and
  each latent's best |Spearman| and best observable exactly as for seed 0 in
  criterion (b) (same 12 per-particle and 11 jet observables, same held-out jets
  of the 200k sweep, same code path), and nothing else of the criterion.
- Groups, ablation, jets, null (999 random groups of equal size, each member drawn
  from the 10 unused eligible latents nearest in log10 decoded energy), positive
  and negative controls, and decision rules 1-4: identical to WP3c, applied per
  seed and config. The exploratory aligned-only null is computed as in WP3c.
- Cross-seed decision rule, fixed now: in a config, an observable group is
  **replicated across seeds** if it is claimed under rules 1-4 in at least 2 of
  the 3 seeds (seed 0 from WP3c, seeds 1 and 2 from this run). A seed that fails
  rule 1 or 2 counts as not claiming anything. A group with fewer than 10
  latents in a seed counts as not claimed in that seed. All per-seed tables are
  reported, including groups claimed in only one seed.
- Exploratory, outside the rules: (i) group sizes and decoded energies per seed;
  (ii) subspace overlap: for each config and observable present in two seeds,
  the mean squared cosine of the principal angles between the spans of the two
  groups' decoder directions, against 999 pairs of random eligible groups of the
  same sizes from the same two seeds (one-sided p); (iii) the fraction of each
  group's latents with a partner at decoder |cos| > 0.9 in the other seed's group.
- Reading: "replicated across seeds" means that, for this config, removing the
  latents aligned with the observable matters beyond energy-matched random latents
  for most SAE initialisations. It does not make individual latents identifiable,
  and it does not test other models, jets or generators.
- Cost gate: if the smoke test projects more than 20 GPU-h for the full run,
  stop and report before running it. Expected: under 1 GPU-h for labels, about
  14 GPU-h for the ablations (WP3c cost 7.2 GPU-h per seed).

**WP3f-WP3i. Four robustness studies before submission (pre-registered
2026-11-25, before any of their numbers exists).** Shared conventions: jets as in
WP3b (fit 20,000-23,999 of each file, 200k; evaluation 24,000-24,999, 50k);
inputs rebuilt from 4-vectors with `jetsae.inputs` and the constituent-sum jet
axis, as in WP3d; 95% CIs from 1,000 bootstrap resamples of evaluation jets;
weaver-core 0.4.17. Results are reported as they come; any change after a smoke
test is logged in DECISIONS.md before the full run. Cost gate for all four
together: stop and report if the smoke tests project more than 10 GPU-h.

**WP3f. What the known observables alone achieve (CPU).** Question: how much of
ParT_kin's accuracy can a flexible classifier reach from the known observables
alone? This is the counterpart of the WP3b upper bound (0.413 left after linear
erasure): the gap between ParT_kin (0.7461) and this classifier is information
ParT_kin uses beyond these observables, up to the classifier's own shortfall.
- Features: exactly the WP3b `known_all` set (101 log EFPs, d <= 5, plus m_J,
  m_SD, w, tau21, tau32, n_const, p_T D, unbinned). Exploratory second set: the
  same plus tau1-tau4.
- Classifiers, fixed now: (a) histogram gradient-boosted trees
  (scikit-learn HistGradientBoostingClassifier, max_iter 2000, learning_rate
  0.05, max_leaf_nodes 63, early stopping on 10% of the fit jets); (b) an MLP
  (3 x 256 ReLU, Adam 1e-3, batch 1024, early stopping on the same 10%,
  standardised inputs); (c) multinomial logistic regression (linear reference).
  No tuning on evaluation jets.
- Report: accuracy and macro one-vs-rest AUC on the 50k evaluation jets with CIs,
  per-class recall, and a learning curve (50k, 100k, 200k fit jets) to show
  whether the best classifier has saturated.
- Reading: L = best evaluation accuracy of (a) and (b). If the learning curve is
  flat at 200k, 0.7461 - L is reported as a lower estimate of what ParT_kin uses
  beyond these observables; otherwise it is reported as an upper estimate only.
  Together with WP3b, ParT_kin's use of information beyond the known observables
  is bracketed, not measured.

**WP3g. Removing generator masses (ParT_kin, forward passes only).** Question:
how much of ParT_kin's accuracy, and in which classes, comes from the
generator-level particle masses in the JetClass 4-vectors (section 4, muon
finding)?
- Primary: every constituent set massless (E = |p|), all else unchanged.
  Secondary: (b) only muons massless (truth PID from the files, used only to
  select particles); (c) all charged hadrons given the pion mass (removes kaon and
  proton identification). Control: masses permuted at random among the
  constituents of each jet (same set of masses, identities scrambled; fixed seed).
- Report per variant: accuracy change, macro AUC change, prediction-flip rate,
  and per-class recall change, with paired-bootstrap CIs.
- Rules: a per-class recall change is claimed if its paired-bootstrap two-sided
  p <= 0.05 after BH at q = 0.05 over the 10 classes, per variant. Registered
  expectation (not a rule): the largest drops in the semileptonic classes
  (t -> b l nu, H -> l nu q q') for (a) and (b).

**WP3h. Same tests on ParT_full.** Question: are the WP3b, WP3d and WP3g results
specific to the kinematics-only checkpoint? ParT_full is the same architecture
trained with charge, five PID flags and track impact parameters.
- (i) LEACE at `cls_blocks.1` exactly as WP3b (same concepts, binning, fit and
  evaluation jets, 999 rank-matched nulls, controls, rules 1-4).
- (ii) IRC response exactly as WP3d for the logits and the `cls_blocks.1`
  readouts (no SAEs exist for ParT_full). Non-kinematic inputs of new particles:
  collinear daughters inherit the parent's charge, PID flags and track
  parameters; the soft particle is a photon (isPhoton 1, charge 0, d0 = dz = 0,
  errors 0). Same classification rules, references and rule 1.
- (iii) WP3g variants (a) and the control on ParT_full.
- Registered expectations (not rules): mass removal costs ParT_full less than
  ParT_kin, because PID is explicit; the IRC classes of the logits and readouts
  stay as for ParT_kin, because the behaviour comes from the architecture.

**WP3i. Per-particle IRC test of SAE latents (blocks.7).** Question: the WP3d
population test summed latents over particles and could not separate trained from
control SAEs. Do individual latents treat a collinear split like an IRC-safe
(additive) quantity?
- Exact collinear split of the hardest constituent, `keep` mass mode (WP3d
  primary), on the 50k evaluation jets; seed-0 SAEs of the three gated configs
  and their random-init and shuffled controls.
- Per eligible latent j, over jets where it fires on the parent or a daughter:
  additivity residual A_j = mean |z_d1 + z_d2 - z_p| / mean z_p; copy residual
  C_j = mean over daughters of |z_d - z_p| / mean z_p; spectator change S_j =
  mean |Delta z| on the unchanged particles of the jet / mean z on them.
- Classes, fixed now: "additive" if A_j <= 0.1 and S_j <= 0.1; "copying" if
  C_j <= 0.1 and S_j <= 0.1; otherwise "neither". Latents firing on fewer than
  200 evaluation jets at the parent are not classified.
- Rules: (1) population: fraction additive among classified latents, trained vs
  each control, two-sided Fisher, claimed only if p <= 0.05 against both
  controls, BH over the 3 configs; (2) alignment: among aligned latents (best
  |Spearman| >= 0.3), association between "best observable IRC safe" (m_J, m_SD,
  w, tau1-tau4) and "additive", Fisher per config, BH over the 3 configs.
- Reading: additivity under an exact split is what an IRC-safe per-particle
  contribution (like an EFP term) does; it is necessary, not sufficient, for IRC
  safety.

**WP4. Beyond-the-basis features (open-ended, 1 to 3 months).**
Take frequent, causally important, replicated latents with low R^2 on every
basis. Characterise them (classes, particle-level attributions, kinematic
regions); try higher-degree EFPs and non-linear fits (symbolic regression)
before claiming novelty. If a feature is IRC safe, write it as an explicit
observable, check it in Pythia and Herwig at particle level, and look at its
perturbative behaviour.

**WP5. Simulation dependence (in parallel, 1 to 2 months).**
Generate Herwig samples for a few JetClass processes (QCD, Z/W -> qq,
t -> bqq'). Confirm JetClass generation settings (MadGraph cards, Delphes
card) from its documentation before generating. Measure which latents shift.

**WP6. Paper.** Candidate venues: PRD, JHEP, SciPost Physics, Machine
Learning: Science and Technology. Check current quartiles yourself.

## 6. Risks

1. Scooping: post an arXiv paper on WP1 to WP3 as soon as it is solid.
2. SAE features can be artifacts: the null controls and seed replication in
   WP2 are non-negotiable.
3. "New" features may reduce to known observables at higher EFP degree or to
   detector-level effects (Delphes); test before claiming.
4. Pooled vs per-token activations may tell different stories; report both.
5. ParT is one model. A second public pretrained model (e.g. OmniJet-alpha)
   would strengthen any universal claim; check its weights' availability and
   licence.

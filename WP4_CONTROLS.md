# WP4: controls requested by the supervisor before journal submission (DGX runs)

Written 2026-12-09 from the supervisor's "Must fix" list. All designs below are fixed before any
number exists. Disclosure (to be added to appendix A): designed after all earlier results were
known, in order to test them. Budget: at most 6 GPU-h in total; results are needed within about
3 hours, so follow the priority order and skip the lowest priority (P4) if time runs short.

## Ground rules (same protocol as WP1-WP3)

- Work on branch `claude/upbeat-edison-wt4j7f`. Pull first. Write new code as new scripts or
  modules; do not change the behaviour of existing ones, so old results stay reproducible.
- Before each full run, append one dated entry to `DECISIONS.md` with the design as implemented and
  any implementation choices left open here. Do the smoke test first (about 100 jets per file),
  and do not change a design after reading a full-run number. Report every outcome as it is.
- Jets: fit/training jets 20,000-23,999 of every file (the same 200k as before); evaluation jets
  24,000-24,999 (the same 50k; drop the one jet at 128 particles for the IRC tests, as before).
  For P4 only: jets 25,000-44,999 for fine-tuning (never used before).
- Perturbations, response definition, thresholds and classification: reuse `jetsae.irc` and the
  rules of `scripts/irc_rules.py` unchanged. That means R = <|dy|>/sd(y); unsafe-like if the lower
  95% bootstrap bound is above 0.1 R_ref (R_ref = 0.0657, the n_const response to one particle);
  safe-like below max(10 x floor, 0.01 R_ref), or falling at least as f^0.5 for soft emission.
- SLURM: small-b200 partition, at most 2 jobs at a time, as in `slurm/iitmandi/`. Log the commit
  and timing in each job.
- Outputs: small CSV/JSON/NPZ files under `runs/wp4/<study>/`. Commit them with `git add -f` and
  push. Write a one-paragraph summary per study to `runs/wp4/SUMMARY.md` (numbers only, no
  interpretation beyond the pre-set readings below).

## P1. IRC readout controls (supervisor item 1; highest priority)

**1a. Energy Flow Network (positive control for "safe-like") and Particle Flow Network (unsafe
control).**
- Architecture (Komiske et al. 2018). Phi is an MLP 2 -> 100 -> 100 -> 128 (ReLU) on
  (d_eta, d_phi) relative to the constituent-sum jet axis. The latent is
  O = sum_i z_i Phi(d_eta_i, d_phi_i), with z_i = pT_i / sum pT. F is an MLP 128 -> 100 -> 100 -> 10.
- PFN: the same network, with Phi on (z_i, d_eta_i, d_phi_i) and an unweighted sum.
- Training: the 200k fit jets with JetClass labels, Adam lr 1e-3, batch 512, up to 20 epochs,
  early stopping on 10% of the fit jets. Report eval accuracy.
- Run exactly the WP3d jet sets of `scripts/irc_response.py` (`jet_sets()`):
  - fit ridge readouts of mass, sdmass, width, tau21, tau32, n_constituents, ptd and the 101 log
    EFPs on the 128-d latent O (same alpha grid, fit jets);
  - record R for the readouts, the logits and the reference observables, and classify with the
    same rules.
- Pre-set reading:
  - The EFN mass and EFP readouts must be safe-like under the four-momentum-conserving
    ("scale") and the mass-keeping exact splits, and under soft emission (slope rule).
  - The PFN readouts should be unsafe-like.
  - If the EFN mass readout is not safe-like, the method cannot detect safety; report that
    prominently.
- Output: `runs/wp4/efn_pfn/{efn,pfn}_quantities.csv` (same columns as `runs/irc/quantities.csv`),
  `training.json` (accuracies, epochs, readout held-out R^2).

**1b. Readouts after erasing multiplicity (ParT_kin, cls_blocks.1).**
- Fit the LEACE eraser of n_constituents on the fit jets exactly as in `scripts/concept_erasure.py`
  (20 equal-population bins, one-hot, svd tol 0.01, cls_blocks.1). Apply it to the fit
  activations, then refit the ridge readouts of mass, sdmass, width, tau21, tau32, ptd and the
  101 log EFPs.
- Second variant: erase n_constituents and ptd jointly (one-hot bins of both).
- On every WP3d jet set, apply the same eraser to the perturbed and unperturbed cls_blocks.1
  activations and compute R of the refitted readouts. Report held-out R^2 before and after.
- Pre-set reading: if the mass/EFP readouts stay unsafe-like after the erasure, their response is
  not carried by the linear multiplicity direction.

**1c. Random-direction null for the readouts.**
- Draw 999 random unit directions at cls_blocks.1 from the activation covariance
  (v proportional to Sigma^{1/2} g; Sigma from the fit jets), plus 999 isotropic ones.
- For each direction, compute R = <|v.dx|>/sd(v.x) on the sets col_keep_a0, col_scale_a0,
  col_keep_a0.01, soft_m0_f1e-05 and soft_m0_f0.0001.
- For each original readout (and each 1b readout), report its percentile in the covariance null and
  the null median and 95th percentile.
- Pre-set reading: a readout at or below the null median moves like a generic direction of the
  jet vector. That means the whole representation moves, not specifically the mass encoding.

**1d. Readout error versus response.**
- For every original readout, report:
  - the held-out residual sd in units of sd(y), sqrt(1 - R^2) as measured;
  - the signed mean shift <dy>/sd(y) with its bootstrap CI;
  - R / residual-sd.
- This is a description only (no rule): the response is a change of the same deterministic readout
  between a jet and its perturbed copy, so the readout error does not cancel it or explain it.

**1e. Exact-split handling (supervisor item 2; CPU, no GPU needed).**
- Print the lines of the installed weaver-core 0.4.17 `pairwise_lv_fts` (ParticleTransformer.py)
  showing how ln Delta, ln kT, ln z and ln m^2 are computed and clamped. The expectation to check:
  `clamp(min=eps)` with eps = 1e-8.
- Report the values these four features take for the two daughters of an exact mass-keeping
  split (median over jets).
- On the 50k unperturbed eval jets, report:
  - the distribution of the smallest pairwise Delta R in each jet: quantiles, and the fraction of
    jets with a pair below 1e-4, 1e-3 and 1e-2;
  - the fraction of pairs with ln Delta at the clamp.

  This quantifies how far outside the training distribution the exact split is.
- Output `runs/wp4/split_handling.json`.

**1f. Response distributions for a figure.**
- For ParT_kin on col_keep_a0, col_keep_a0.01 and soft_m0_f0.0001, histogram the per-jet
  |dy|/sd(y) of:
  - the mean |dlogit| over the ten classes;
  - the mass readout, the EFP-mean readout and the n_constituents readout;
  - the reference mass and n_constituents.
- Use 60 log-spaced bins from 1e-8 to 1e1, plus an exact-zero count.
- Reuse the raw per-set files of the WP3d run if they are still on disk; otherwise recompute only
  these quantities.
- Output `runs/wp4/irc_hist.npz` with arrays `edges` and `<set>__<quantity>`.

## P2. Additivity positive control (supervisor item 3)

- With the trained EFN and PFN of 1a, apply the per-particle collinear test of
  `scripts/irc_tokens.py` (same definitions: A, C, S; additive if A <= 0.1 and S <= 0.1; copying
  if C <= 0.1 and S <= 0.1) to the 128 per-particle terms.
  - EFN: t_i = z_i Phi(d_eta_i, d_phi_i). Additive by construction; expected A ~ 0 for every
    component.
  - PFN: Phi(z_i, d_eta_i, d_phi_i). Not expected to be additive.
- Use the exact mass-keeping split of the hardest constituent (the WP3i set). Count per network:
  additive, copying and neither, among components firing (> 0) at the split particle in at least
  200 jets.
- Pre-set reading: the test must classify the EFN terms as additive. If it does not, the
  additivity result for ParT cannot be read.
- Output `runs/wp4/additivity_controls.csv`.

## P3. Concept erasure: correlations, conditional erasure, binned known_all; mass-removal nulls (supervisor items 4, 5, 6)

All erasure runs below are at cls_blocks.1 only (ParT_kin). Use 999 rank-matched null erasers
from the between-jet covariance, as before, and the same probe-completeness gate.

**3a. Concept correlations (CPU).**
- On the 200k fit jets, compute the Spearman correlation matrix of mass, sdmass, width, tau2,
  tau21, tau32, n_constituents and ptd, plus the first principal component of the 101 log EFPs.
- For each scalar, compute the 5-fold ridge R^2 from the 101 log EFPs, linear and on the 20-bin
  one-hot target (accuracy), to show how much of each scalar the EFP block spans.
- Output `runs/wp4/erasure/concept_corr.csv` and `efp_span.csv`.

**3b. Conditional (incremental) erasure.**
- For each pair (target T | conditioning set C), erase C alone and C with T jointly (one-hot
  20-bin encodings for scalars; the EFP block continuous):
  - tau21 | {mass, n_constituents}
  - tau32 | {mass, n_constituents}
  - efp | {mass, n_constituents}
  - n_constituents | {mass}
  - mass | {n_constituents}
- Statistic: the increment, loss(C and T) - loss(C).
- Null: erase C, then refit the null sampler on the C-erased fit moments and erase a random
  subspace of rank rank(C and T) - rank(C); 999 draws. The p-value is one-sided.
- Record the ranks, the post-erasure probe of T (completeness gate as before) and the increment
  with its null. BH at q = 0.05 over the five targets.
- Secondary: tau21 residualised against the additive bin means of (mass bins, n_const bins),
  re-binned into 20 quantile bins, erased alone with the usual null.
- Output `runs/wp4/erasure/conditional.csv`.

**3c. known_all with binned scalars (supervisor item 5).**
- known_all_binned: the 101 log EFPs (continuous) plus the 20-bin one-hots of the seven scalars.
- known_all_massbinned: the EFPs plus the 20-bin one-hots of mass and sdmass, with the other five
  scalars continuous.
- For each: erased rank, accuracy after erasure (the old known_all value was 0.413), loss, null
  and p, completeness probes (R^2 for the EFPs, bin accuracy for each binned scalar), and
  per-class recall loss.
- Report the erased rank explicitly. If it exceeds about 100 of the 106 effective dimensions,
  flag the result as near-total erasure, informative only relative to its null.
- Output `runs/wp4/erasure/known_all_binned.json`.

**3d. Mass-removal nulls (`scripts/mass_removal.py`, new variants in a new module; ParT_kin).**
- `muons_pion_mass`: muons get the charged-pion mass, everything else unchanged. This tests
  whether the muon mass value, not just massive versus massless, matters.
- `matched_momentum_null`: every particle keeps its mass and its new energy equals the energy of
  the `massless` variant, E' = |p|; the three-momentum is rescaled along its direction to
  |p'| = sqrt(|p|^2 - m^2). This is a perturbation of exactly the same energies that keeps every
  species' mass assignment. If |p| < m (record the fraction), leave the particle unchanged.
- Reuse the existing statistics: paired bootstrap, flips, per-class recall with BH.
- Also report, for every variant (old and new), the mean absolute change of each of the seven
  standardized particle inputs and of the four pairwise features. That puts the size of each
  perturbation in input space next to its accuracy cost.
- Pre-set reading: if `matched_momentum_null` costs much less than `massless`, the massless drop
  reflects reliance on the masses rather than generic out-of-distribution sensitivity.
- Output `runs/wp4/mass/` (results.json, per_class.csv, input_shifts.csv).
- Muon precision (CPU): for muons in the eval jets, report the |p| quantiles and the shift of
  ln E - ln pT between the muon and the pion mass at those |p|. Compare it with the float32
  resolution of the standardized log inputs (about 1e-7 relative). Report the fraction of muons
  where the shift exceeds 1e-5.

## P4. Fine-tuning without masses (supervisor item 6c; only if time remains, about 2 GPU-h)

- Fine-tune ParT_kin from the public checkpoint on jets 25,000-44,999 of every file (1M jets),
  for one epoch, AdamW lr 1e-4 with cosine decay, batch 512, in two runs:
  - (i) massless inputs (E = |p| for every particle);
  - (ii) unmodified inputs (control: the same steps).
- Evaluate on the 50k eval jets: (i) on massless inputs, (ii) on unmodified inputs, and each also
  on the other input type.
- Information content of the masses: acc(ii, unmodified) - acc(i, massless), with paired-bootstrap
  CIs.
- Output `runs/wp4/finetune.json`.

## When done

Commit and push all outputs and `DECISIONS.md`. Add to `PLAN.md` a short WP4 results section in
the style of the earlier ones (numbers only). Finish with a list of what ran, what failed and
what was skipped, with the reason for each.

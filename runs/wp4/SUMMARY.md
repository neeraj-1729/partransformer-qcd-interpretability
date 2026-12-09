# WP4 results (numbers only)

Specification: `WP4_CONTROLS.md`. Designs, the amendment and run records are in `DECISIONS.md` (2026-12-09).

**Primary results: full specification, GPU job 11125.** Commit bef3832 (clean), small-b200, 13:14–13:32 IST, 17 min 48 s = 0.30 GPU-h. Fit jets 200k (20,000–23,999 of each file); eval jets 50k (24,000–24,999), 49,999 in the IRC tests. Outputs are in `runs/wp4_gpu/`.

The job started unexpectedly while the login-node CPU runs were going. The CPU runs follow it, for the record:
- full sample on the CPU: P1a, P2, P1d–f, P3a (`runs/wp4/`);
- reduced sample (amendment: 50k fit / 5k eval jets): P1b, P1c, P3b–d (`runs/wp4/reduced/`).

Every pre-set reading gives the same outcome in both. Where the two differ, the full-specification numbers stand. P4 ran afterwards as GPU job 11154 (see its section).

## Full specification (GPU job 11125, `runs/wp4_gpu/`)

### P1a. EFN and PFN

| | EFN | PFN |
|---|---|---|
| eval accuracy | 0.3563 | 0.5386 |
| best epoch (of 20, cap reached) | 19 | 18 |
| readout R² mass / sdmass / width | 0.780 / 0.762 / 0.999 | 0.817 / 0.764 / 0.994 |
| readout R² tau21 / tau32 | 0.303 / 0.093 | 0.503 / 0.128 |
| readout R² n_const / ptd / EFP median | 0.223 / 0.130 / 0.824 | 0.999 / 0.991 / 0.823 |

Rule 1 passes in the primary modes for both networks (R_ref 0.0657, floor 6.6e-4) and fails in the secondary modes for both.

| quantity | EFN collinear keep = scale | EFN soft massless = pion (slope) | PFN collinear keep = scale | PFN soft massless = pion (slope) |
|---|---|---|---|---|
| logits | safe-like 1.2e-7 | safe-like 1.8e-4 (1.00) | unsafe-like 0.172 | unsafe-like 0.057 (0.01) |
| mass readout | safe-like 1.3e-6 | safe-like 9.9e-5 (1.00) | unsafe-like 0.056 | unsafe-like 0.068 (−0.00) |
| EFP-mean readout | safe-like 2.6e-6 | safe-like 1.0e-4 (1.00) | unsafe-like 0.064 | unsafe-like 0.037 (0.02) |
| n_const readout | safe-like 1.5e-6 | safe-like 8.8e-5 (1.00) | unsafe-like 0.066 | unsafe-like 0.064 (0.00) |
| ptd readout | safe-like 1.6e-6 | safe-like 5.3e-5 (1.00) | unsafe-like 0.387 | unsafe-like 0.007 (0.02) |
| tau32 readout | safe-like 2.5e-6 | safe-like 9.6e-5 (1.00) | unsafe-like 0.234 | unsafe-like 0.032 (−0.02) |

In all four families, all 8 EFN readouts and all 101 per-EFP readouts are safe-like, and all PFN ones are unsafe-like. Predictions flipped:

| | col_keep_a0 | soft f = 1e-5 |
|---|---|---|
| EFN | 0.0000 | 0.0002 |
| PFN | 0.137 | 0.047 |

**Pre-set readings:**
- EFN mass and EFP readouts safe-like under the scale and keep splits and under soft emission: **held**.
- PFN readouts unsafe-like: **held**.

### P1b. Readouts after erasing multiplicity

ParT_kin accuracy 0.7461. Erased rank 19 for n_const and 38 for n_const + ptd.

Held-out R², as original / after erasing n_const / after erasing n_const + ptd:
- mass 0.921 / 0.560 / 0.447
- sdmass 0.806 / 0.533 / 0.450
- width 0.868 / 0.588 / 0.519
- tau21 0.792 / 0.599 / 0.506
- tau32 0.551 / 0.446 / 0.353
- n_const 0.934 / −0.000 / −0.000
- ptd 0.920 / 0.346 / 0.001
- EFP median 0.873 / 0.532 / 0.462

Rule 1 passes for both erased variants. All 8 refitted readouts and all 101 per-EFP readouts are **unsafe-like** in collinear keep, collinear scale and soft massless.

R of the refitted mass readout:

| erasure | collinear keep | collinear scale | soft massless |
|---|---|---|---|
| n_const | 0.132 [0.130, 0.133] | 0.129 | 0.441 [0.439, 0.444] |
| n_const + ptd | 0.179 [0.177, 0.182] | 0.180 | 0.382 [0.379, 0.385] |

R of the refitted EFP-mean readout (collinear keep / soft massless): 0.155 / 0.309 after erasing n_const, 0.192 / 0.342 after erasing n_const + ptd. The original readouts (WP3d) give mass 0.066 / 0.255 and EFP mean 0.096 / 0.192.

### P1c. Random-direction null (999 covariance + 999 isotropic directions)

| set | covariance median [95th] | isotropic median [95th] |
|---|---|---|
| col_keep_a0 | 0.125 [0.164] | 0.156 [0.215] |
| col_scale_a0 | 0.137 [0.181] | 0.170 [0.241] |
| col_keep_a0.01 | 0.166 [0.235] | 0.210 [0.290] |
| soft_m0_f1e-05 | 0.161 [0.250] | 0.230 [0.333] |
| soft_m0_f0.0001 | 0.035 [0.056] | 0.050 [0.073] |

Percentile of the original readouts in the covariance null:

| set | mass | sdmass | width | tau21 | tau32 | n_const | ptd | EFP mean |
|---|---|---|---|---|---|---|---|---|
| col_keep_a0 | 0 | 1 | 7 | 35 | 93 | 8 | 100 | 10 |
| col_scale_a0 | 0 | 1 | 6 | 28 | 84 | 6 | 100 | 10 |
| col_keep_a0.01 | 0 | 0 | 2 | 15 | 44 | 3 | 98 | 2 |
| soft_m0_f1e-05 | 95 | 58 | 55 | 78 | 98 | 4 | 44 | 77 |
| soft_m0_f0.0001 | 75 | 18 | 47 | 65 | 90 | 89 | 50 | 83 |

**At or below the null median:**
- In all three collinear sets: mass, sdmass, width, tau21, n_const and EFP mean, plus tau32 in col_keep_a0.01.
- In soft f = 1e-5: n_const and ptd.
- In soft f = 1e-4: sdmass and width.

Refitted mass readout percentiles (col_keep_a0 / col_scale_a0 / col_keep_a0.01 / soft 1e-5 / soft 1e-4):
- after erasing n_const: 64 / 39 / 45 / 100 / 91;
- after erasing n_const + ptd: 98 / 95 / 90 / 100 / 98.

### P1d–f

These are computed from the WP3d run and the eval jets. The GPU job agrees with the CPU tables to floating-point precision (largest relative difference 2e-5, in one Delta R quantile); the tables are in the CPU sections below.

### P2. Additivity control (49,999 jets)

| network | classified (of 128) | additive | copying | neither | A median | A max | S max |
|---|---|---|---|---|---|---|---|
| EFN | 108 | **108** | 0 | 0 | 0 | 0 | 0 |
| PFN | 94 | 1 | 0 | 93 | 0.50 | 5.52 | 0 |

The one additive PFN component has A = 0.093 and fires at the parent in 49,915 jets. **Pre-set reading** (EFN terms classified additive): **held**.

### P3a

Agrees with the CPU table below to floating-point precision (largest difference 3e-10); same jets and code.

### P3b. Conditional erasure (base accuracy 0.7461)

| T given C | ranks | loss C | loss C+T | increment | null mean [q95] | p | BH | probe of T before / after C / after C+T (limit) | complete | claimed |
|---|---|---|---|---|---|---|---|---|---|---|
| tau21 given mass, n_const | 38 → 57 | 0.3797 | 0.4702 | +0.0905 | 0.0481 [0.0623] | 0.001 | yes | 0.239 / 0.156 / 0.057 (0.071) | yes | **yes** |
| tau32 given mass, n_const | 38 → 57 | 0.3797 | 0.4553 | +0.0756 | 0.0479 [0.0624] | 0.001 | yes | 0.156 / 0.123 / 0.057 (0.072) | yes | **yes** |
| efp given mass, n_const | 38 → 48 | 0.3797 | 0.4602 | +0.0805 | 0.0247 [0.0349] | 0.001 | yes | R² 0.855 / 0.095 / −0.002 (0.02) | yes | **yes** |
| n_const given mass | 19 → 38 | 0.2680 | 0.3797 | +0.1117 | 0.0479 [0.0633] | 0.001 | yes | 0.346 / 0.223 / 0.072 (0.084) | yes | **yes** |
| mass given n_const | 19 → 38 | 0.1442 | 0.3797 | +0.2355 | 0.0733 [0.0905] | 0.001 | yes | 0.455 / 0.408 / 0.088 (0.072) | **no** | no |

Secondary test, tau21 residualised against the additive (mass, n_const) bin means: rank 19, loss 0.1605, null 0.0532 [0.0684], p 0.001, probe 0.178 → 0.065 (limit 0.072), complete.

### P3c. known_all with binned scalars (base accuracy 0.7461; continuous known_all left 0.413)

**known_all_binned** (241 columns):
- Rank **111 of 128: near-total erasure, informative only relative to its null.**
- Accuracy after erasure 0.1349, loss 0.6112, null 0.5337 [q95 0.5598, max 0.5846], **p 0.001**.
- All probes complete: EFP R² −0.001; bin accuracy mass 0.056, sdmass 0.058, tau21 0.049, tau32 0.053, n_const 0.061, ptd 0.057, width 0.053.
- Per-class recall loss (QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl): +0.412, +0.360, −0.018, +0.721, +0.781, +0.854, +0.485, +0.696, +0.904, +0.919.

**known_all_massbinned** (146 columns):
- Rank 53.
- Accuracy after erasure 0.2679, loss 0.4783, null 0.1956 [q95 0.2261, max 0.2526], **p 0.001**.
- Probes: EFP and the five continuous scalars complete (R² −0.003 to −0.002); **mass bins 0.079 and sdmass bins 0.081 incomplete**.
- Per-class recall loss: +0.397, +0.049, −0.001, +0.567, +0.682, +0.679, +0.380, +0.603, +0.901, +0.525.

### P3d. Mass-removal nulls (base accuracy 0.7461)

| variant | d accuracy [95% CI] | d AUC | flips | BH-claimed classes |
|---|---|---|---|---|
| massless | −0.1059 [−0.1101, −0.1022] | −0.0230 | 0.273 | 9 (Hgg −0.433, Wqq −0.196, QCD −0.169) |
| muons_massless | −0.0163 [−0.0178, −0.0149] | −0.0041 | 0.036 | 9 (Hbb −0.099, Hqql −0.037) |
| pion_mass | −0.0221 [−0.0245, −0.0195] | −0.0055 | 0.102 | 10 |
| permuted_mass | −0.1150 [−0.1189, −0.1114] | −0.0377 | 0.251 | 10 |
| **muons_pion_mass** | −0.0370 [−0.0389, −0.0350] | −0.0110 | 0.059 | 9 (Hqql −0.143, Tbl −0.118, Hbb −0.097) |
| **matched_momentum_null** | −0.0013 [−0.0019, −0.0007] | −0.0003 | 0.007 | 3 (Hcc, Hgg, Wqq, each −0.003) |

For matched_momentum_null, 1.5e-5 of the particles had |p| < m and were left unchanged. **Pre-set reading** (matched_momentum_null costs much less than massless): **held**.

Mean |change| of the inputs. The other particle inputs, and ln z, do not change except under matched_momentum_null.

| variant | e_log | logerel | ln kT | ln Δ | ln m² |
|---|---|---|---|---|---|
| massless | 4.79e-4 | 5.24e-4 | 4.94e-3 | 4.94e-3 | 0.186 |
| muons_massless | 5.1e-7 | 5.8e-7 | 4.7e-6 | 4.7e-6 | 2.65e-4 |
| pion_mass | 3.54e-4 | 4.24e-4 | 3.49e-3 | 3.49e-3 | 0.082 |
| permuted_mass | 1.55e-3 | 1.60e-3 | 1.39e-2 | 1.39e-2 | 0.282 |
| muons_pion_mass | 3.7e-7 | 4.3e-7 | 3.5e-6 | 3.5e-6 | 1.41e-4 |
| matched_momentum_null | 4.74e-4 | 5.19e-4 | 1.26e-3 | 2.28e-4 | 9.8e-4 |

Further columns for matched_momentum_null: pt_log 5.30e-4, logptrel 5.74e-4, deltaR 9.2e-5, deta 2.2e-5, dphi 2.0e-5, ln z 1.09e-3.

**Muon precision** (11,613 muons):
- |p| quantiles (GeV): min 0.76, 1% 1.41, 10% 6.0, median 83, 90% 447, 99% 905, max 1960.
- Shift of ln E − ln pT from the muon to the pion mass: median 6.0e-7, 90% 1.2e-4, 99% 2.1e-3, max 6.9e-3.
- Fraction of muons with a shift > 1e-5: 0.251.
- Fraction above the float32 spacing of the standardised input: 0.591.

### P4. Fine-tuning without masses (GPU job 11154, `runs/wp4_gpu/finetune.json`)

Commit c479066 (clean), 16:49–17:09 IST, 20 min 19 s = 0.34 GPU-h. Smoke test on the login-node CPU. Two runs from the public ParT_kin checkpoint, each one epoch on jets 25,000–44,999 of every file (1M jets, 1,954 steps, AdamW lr 1e-4 with cosine decay, batch 512):
- massless inputs: final training loss 0.896;
- unmodified inputs: final training loss 0.766.

Evaluation on 50k eval jets, accuracy [95% CI] and macro AUC:

| model | on unmodified inputs | on massless inputs |
|---|---|---|
| pretrained | 0.7461 [0.7424, 0.7499], AUC 0.9657 | 0.6402 [0.6361, 0.6444], AUC 0.9427 |
| fine-tuned massless (i) | 0.6545 [0.6504, 0.6587], AUC 0.9439 | **0.6844** [0.6802, 0.6887], AUC 0.9487 |
| fine-tuned unmodified (ii) | **0.7326** [0.7287, 0.7364], AUC 0.9621 | 0.6447 [0.6405, 0.6486], AUC 0.9413 |

**Information content of the masses**, acc(ii on unmodified) − acc(i on massless): **+0.0482 [+0.0453, +0.0513]**, p 0.002 (the bootstrap minimum).

Paired differences, all with p 0.002:

| difference | value [95% CI] |
|---|---|
| pretrained: unmodified − massless | +0.1059 [+0.1022, +0.1101] |
| (i) on massless − pretrained on massless | +0.0442 [+0.0408, +0.0480] |
| (ii) on unmodified − pretrained on unmodified | −0.0135 [−0.0156, −0.0113] |
| (i): on unmodified − on massless | −0.0299 [−0.0330, −0.0269] |
| (ii): on massless − on unmodified | −0.0879 [−0.0916, −0.0845] |

# Login-node CPU runs (before the GPU job was seen to have run)

## CPU P1a. EFN (safe-like positive control) and PFN (unsafe control) (full: 200k fit, 49,999 eval jets; `runs/wp4/efn_pfn/`)

Training stopped at the 20-epoch cap for both networks; neither met the early-stopping criterion.

| | EFN | PFN |
|---|---|---|
| eval accuracy | 0.3585 | 0.5370 |
| best epoch | 19 of 20 | 20 of 20 |
| training time on the CPU | 522 s | 440 s |

Held-out R² of the readouts on the 128-d latent O:

| readout | EFN | PFN |
|---|---|---|
| mass | 0.779 | 0.817 |
| sdmass | 0.762 | 0.764 |
| width | 0.999 | 0.992 |
| tau21 | 0.302 | 0.490 |
| tau32 | 0.092 | 0.129 |
| n_const | 0.222 | 0.999 |
| ptd | 0.129 | 0.989 |
| EFP median | 0.822 | 0.822 |

The WP3d rules (`scripts/irc_rules.py`, unchanged) gave rule 1 passing for both networks, with R_ref = 0.0657 and floor 6.6e-4. The reference observables are the WP3d ones (DECISIONS.md).

**EFN.** The logits and all eight readouts are **safe-like** in collinear keep, collinear scale, soft massless and soft pion. All 101 per-EFP readouts are safe-like in all four families.
- Mass readout R: 1.7e-6 under the collinear splits; 9.9e-5 under soft emission at f = 1e-5, with slope 1.00 [CI low 1.00].
- EFP-mean R: 4.4e-6 (collinear) and 9.9e-5 (soft, slope 1.00).
- Logits R: 1.5e-7 (collinear) and 1.8e-4 (soft, slope 1.00).
- Predictions flipped: 0.0000 (col_keep_a0) and 0.0001 (soft f = 1e-5).
- **Pre-set reading held:** the EFN mass and EFP readouts are safe-like under the scale and keep exact splits and under soft emission (slope rule).

**PFN.** The logits and all eight readouts are **unsafe-like** in all four families, and so are all 101 per-EFP readouts.

| PFN quantity | collinear keep | soft massless | soft slope |
|---|---|---|---|
| logits | 0.169 | 0.061 | 0.01 |
| mass | 0.050 | 0.074 | −0.01 |
| EFP mean | 0.066 | 0.037 | 0.02 |
| n_const | 0.066 | 0.064 | 0.00 |
| ptd | 0.389 | 0.008 | 0.02 |
| tau32 | 0.228 | 0.032 | −0.02 |

Predictions flipped: 0.140 (col_keep_a0) and 0.050 (soft f = 1e-5). **Pre-set reading held:** the PFN readouts are unsafe-like.

## CPU P2. Additivity positive control (full: 49,999 eval jets, exact keep split of the hardest constituent; `runs/wp4/additivity_controls.csv`)

| network | classified (of 128) | additive | copying | neither | A median | A max | C median | S max |
|---|---|---|---|---|---|---|---|---|
| EFN, z_i Phi_i | 104 | **104** | 0 | 0 | 5.7e-13 | 3.6e-12 | 0.5 | 0 |
| PFN, Phi_i | 92 | 0 | 0 | 92 | 0.541 | 23.9 | 0.565 | 0 |

The other components were unclassified (fewer than 200 jets firing at the parent). **Pre-set reading held:** the test classifies every classified EFN term as additive.

## CPU P1d. Readout error versus response (full, WP3d run; `runs/wp4/readout_error.csv`)

Original cls_blocks.1 readouts:

| readout | residual sd, sqrt(1 − R²) | R / residual sd, col_keep_a0 | R / residual sd, soft f = 1e-5 |
|---|---|---|---|
| mass | 0.281 | 0.235 | 0.905 |
| sdmass | 0.440 | 0.165 | 0.385 |
| width | 0.363 | 0.249 | 0.460 |
| tau21 | 0.457 | 0.255 | 0.424 |
| tau32 | 0.670 | 0.237 | 0.411 |
| n_const | 0.256 | 0.361 | 0.474 |
| ptd | 0.283 | 0.973 | 0.551 |
| EFP mean | 0.373 | 0.257 | 0.516 |

Signed mean shift <dy>/sd(y) [95% CI]:

| readout | col_keep_a0 | soft f = 1e-5 |
|---|---|---|
| mass | +0.0042 [+0.0032, +0.0052] | +0.242 [+0.241, +0.244] |
| n_const | +0.068 [+0.067, +0.069] | +0.051 [+0.049, +0.052] |
| ptd | −0.273 [−0.275, −0.270] | −0.096 [−0.097, −0.095] |
| EFP mean | +0.050 [+0.049, +0.052] | +0.145 [+0.144, +0.147] |

The csv has all five sets.

## CPU P1e. Exact-split handling in weaver-core 0.4.17 (`runs/wp4/split_handling.json`)

`pairwise_lv_fts` (with eps = 1e-8, set through `partial(pairwise_lv_fts, num_outputs=pairwise_lv_dim, eps=eps, ...)`) computes:
- lnDelta = log(delta.clamp(min=eps))
- lnkT = log((ptmin * delta).clamp(min=eps))
- lnz = log((ptmin / (pti + ptj).clamp(min=eps)).clamp(min=eps))
- lnm2 = log(to_m2(xi + xj, eps)), where to_m2 clamps m² at eps

Delta is the rapidity–phi distance.

For the two daughters of the exact keep split (median over 49,999 jets):
- lnkT −18.421 and lnDelta −18.421, at the clamp in 100% of jets;
- lnz −0.693;
- lnm2 −3.466, at the clamp in 29.1% of jets.

Unperturbed eval jets, smallest pairwise Delta R per jet:
- quantiles: min 7.2e-6, 0.1% 8.6e-5, 1% 3.7e-4, 5% 8.5e-4, 10% 1.25e-3, 25% 2.1e-3, median 3.5e-3, 75% 5.2e-3, 90% 7.4e-3;
- fraction of jets with a pair below 1e-4: 0.0012; below 1e-3: 0.067; below 1e-2: 0.964;
- pairs at the lnDelta clamp: 0 of 43,592,768.

## CPU P1f. Response distributions (`runs/wp4/irc_hist.npz`)

60 log bins from 1e-8 to 10 for col_keep_a0, col_keep_a0.01 and soft_m0_f0.0001, each with 49,999 jets.
- No quantity has an exact zero or an overflow.
- The reference mass under col_keep_a0 has 140 jets below 1e-8. Its median bin starts at 7.1e-6, against 0.028 for the mass readout and 0.056 for the logits.
- Reference mass median bins in the other two sets: 2.2e-4 (col_keep_a0.01) and 1.3e-3 (soft f = 1e-4).

## CPU P1b. Readouts after erasing multiplicity (reduced: 50k fit, 5k eval jets; `runs/wp4/reduced/readout_erasure/`)

LEACE at ParT_kin cls_blocks.1 (constituent-sum axis). Erased rank 19 for n_const and 38 for n_const + ptd, out of a whitened rank of 128. ParT_kin eval accuracy is 0.7415.

Held-out R² of the readouts (original, refitted on the same 50k fit jets / after erasing n_const / after erasing n_const + ptd):

| readout | original | erase n_const | erase n_const + ptd |
|---|---|---|---|
| mass | 0.916 | 0.576 | 0.458 |
| sdmass | 0.795 | 0.536 | 0.448 |
| width | 0.865 | 0.576 | 0.505 |
| tau21 | 0.790 | 0.583 | 0.490 |
| tau32 | 0.564 | 0.414 | 0.375 |
| n_const | 0.935 | −0.000 | −0.000 |
| ptd | 0.915 | 0.318 | −0.001 |
| EFP median | 0.875 | 0.522 | 0.451 |

The WP3d rules (`scripts/irc_rules.py`, unchanged) were applied to both erased variants:
- Rule 1 passes in the primary modes.
- Every refitted readout (mass, sdmass, width, tau21, tau32, ptd, EFP mean, n_const) is **unsafe-like** in collinear keep, collinear scale and soft massless.
- R_ref = 0.0645.

R [95% CI] of the refitted readouts:

| readout | collinear keep, erase n_const | soft massless, erase n_const | collinear keep, erase n_const + ptd | soft massless, erase n_const + ptd |
|---|---|---|---|---|
| mass | 0.122 [0.118, 0.126] | 0.200 [0.196, 0.206] | 0.155 [0.149, 0.160] | 0.232 [0.226, 0.237] |
| EFP mean | 0.134 [0.130, 0.139] | 0.202 [0.198, 0.207] | 0.167 [0.160, 0.173] | 0.260 [0.253, 0.265] |
| tau21 | 0.145 | 0.226 | 0.191 | 0.283 |
| tau32 | 0.216 | 0.311 | 0.221 | 0.341 |

For comparison, the original readouts give mass 0.066 (collinear keep) and 0.254 (soft massless), and EFP mean 0.097 and 0.187. These are from the same 5k jets, in the P1c table.

## CPU P1c. Random-direction null at cls_blocks.1 (reduced; `runs/wp4/reduced/random_directions.csv`)

There are 999 covariance directions and 999 isotropic ones. Each readout's R is placed as a percentile of the covariance null.

| set | covariance null: median [95th pct] | isotropic null: median [95th pct] |
|---|---|---|
| col_keep_a0 | 0.125 [0.165] | 0.157 [0.216] |
| col_scale_a0 | 0.138 [0.183] | 0.171 [0.242] |
| col_keep_a0.01 | 0.163 [0.232] | 0.208 [0.285] |
| soft_m0_f1e-05 | 0.162 [0.253] | 0.232 [0.333] |
| soft_m0_f0.0001 | 0.035 [0.056] | 0.050 [0.073] |

Original readouts, as R / percentile:

| set | mass | sdmass | width | tau21 | tau32 | n_const | ptd | EFP mean |
|---|---|---|---|---|---|---|---|---|
| col_keep_a0 | 0.066 / 0 | 0.072 / 1 | 0.088 / 6 | 0.112 / 28 | 0.163 / 95 | 0.093 / 8 | 0.274 / 100 | 0.097 / 11 |
| col_scale_a0 | 0.074 / 0 | 0.079 / 1 | 0.094 / 4 | 0.121 / 24 | 0.168 / 89 | 0.097 / 5 | 0.274 / 100 | 0.105 / 11 |
| col_keep_a0.01 | 0.091 / 0 | 0.093 / 0 | 0.106 / 2 | 0.128 / 13 | 0.165 / 53 | 0.111 / 4 | 0.247 / 98 | 0.107 / 2 |
| soft_m0_f1e-05 | 0.254 / 95 | 0.166 / 53 | 0.162 / 50 | 0.192 / 76 | 0.283 / 98 | 0.121 / 3 | 0.157 / 44 | 0.187 / 73 |
| soft_m0_f0.0001 | 0.043 / 76 | 0.029 / 18 | 0.034 / 47 | 0.038 / 63 | 0.052 / 91 | 0.050 / 88 | 0.036 / 51 | 0.046 / 82 |

**At or below the covariance-null median:**
- In all three collinear sets: mass, sdmass, width, tau21, n_const and EFP mean.
- In soft_m0_f1e-05: ptd and width.
- In soft_m0_f0.0001: sdmass, width and ptd.

Percentiles of the refitted readouts after erasing n_const:
- mass 44 (col_keep_a0), 81 (soft f = 1e-5), 69 (soft f = 1e-4).
- EFP mean 67, 81 and 87.

After erasing n_const + ptd:
- mass 90, 92 and 91.
- EFP mean 95, 96 and 97.

All percentiles are in the csv.

## CPU P3a. Concept correlations and EFP span (full; `runs/wp4/erasure/concept_corr.csv`, `efp_span.csv`)

Spearman correlations on the 200k fit jets:

| | mass | sdmass | width | tau2 | tau21 | tau32 | n_const | ptd | EFP PC1 |
|---|---|---|---|---|---|---|---|---|---|
| mass | 1 | +0.83 | +0.80 | +0.62 | −0.05 | −0.23 | +0.54 | −0.39 | +0.86 |
| sdmass | | 1 | +0.84 | +0.49 | −0.24 | −0.21 | +0.43 | −0.37 | +0.72 |
| width | | | 1 | +0.59 | −0.26 | −0.22 | +0.45 | −0.40 | +0.88 |
| tau2 | | | | 1 | +0.52 | −0.42 | +0.76 | −0.61 | +0.73 |
| tau21 | | | | | 1 | −0.24 | +0.37 | −0.23 | +0.03 |
| tau32 | | | | | | 1 | +0.00 | −0.05 | −0.25 |
| n_const | | | | | | | 1 | −0.79 | +0.53 |
| ptd | | | | | | | | 1 | −0.40 |

How much of each scalar the 101 log EFPs span, from 5-fold ridge regression. The second number is the 20-bin one-hot accuracy (argmax); chance is 0.050, or 0.064 for n_constituents.

| scalar | R² | one-hot accuracy |
|---|---|---|
| mass | 0.732 | 0.170 |
| sdmass | 0.707 | 0.219 |
| width | 0.906 | 0.197 |
| tau2 | 0.896 | 0.205 |
| tau21 | 0.945 | 0.234 |
| tau32 | 0.667 | 0.139 |
| n_constituents | 0.747 | 0.172 |
| ptd | 0.648 | 0.160 |

## CPU P3b. Conditional (incremental) erasure (reduced: 50k fit, 5k eval jets; `runs/wp4/reduced/erasure/conditional.csv`)

ParT_kin cls_blocks.1, base accuracy 0.7428. The increment is loss(C and T) − loss(C). Its null: erase C, then a random subspace of rank rank(C and T) − rank(C) from the C-erased moments, 999 draws, one-sided p. BH is at q = 0.05 over the five targets. "Complete" applies the WP3b rule 2 to the probe of T after erasing C and T.

| T given C | ranks C → C+T | loss C | loss C+T | increment | null mean [q95] | p | BH | probe of T: before / after C / after C+T (limit) | complete | claimed |
|---|---|---|---|---|---|---|---|---|---|---|
| tau21 given mass, n_const | 38 → 57 | 0.3784 | 0.4486 | +0.0702 | 0.0509 [0.0676] | 0.029 | yes | 0.195 / 0.134 / 0.064 (0.077) | yes | **yes** |
| tau32 given mass, n_const | 38 → 57 | 0.3784 | 0.4418 | +0.0634 | 0.0512 [0.0680] | 0.126 | no | 0.130 / 0.107 / 0.058 (0.077) | yes | no |
| efp given mass, n_const | 38 → 48 | 0.3784 | 0.4660 | +0.0876 | 0.0272 [0.0396] | 0.001 | yes | R² 0.851 / 0.067 / −0.037 (0.02) | yes | **yes** |
| n_const given mass | 19 → 38 | 0.2610 | 0.3784 | +0.1174 | 0.0483 [0.0646] | 0.001 | yes | 0.266 / 0.195 / 0.075 (0.084) | yes | **yes** |
| mass given n_const | 19 → 38 | 0.1592 | 0.3784 | +0.2192 | 0.0705 [0.0904] | 0.001 | yes | 0.376 / 0.353 / 0.097 (0.075) | **no** | no |

Secondary test, tau21 residualised against the additive (mass, n_const) bin means and erased alone: rank 19, loss 0.1290, null mean 0.0515 [q95 0.0674], p 0.001, probe 0.148 → 0.061 (chance 0.056, limit 0.076, complete).

## CPU P3c. known_all with binned scalars (reduced; `runs/wp4/reduced/erasure/known_all_binned.json`)

Base accuracy 0.7428, whitened rank 128. For comparison, the earlier continuous known_all left 0.413 (full sample).

- **known_all_binned:** 241 concept columns.
  - Erased rank **121 of 128: near-total erasure, informative only relative to its null.**
  - Accuracy after erasure 0.1162, loss 0.6266.
  - Null mean 0.5935 [q95 0.6138], **p 0.005**.
  - Probes after erasure, all complete: EFP R² −0.001; bin accuracy mass 0.054, sdmass 0.063, tau21 0.050, tau32 0.050, n_const 0.055, ptd 0.049, width 0.051 (chance about 0.05–0.06).
  - Per-class recall loss, in the order QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl: +0.490, +0.502, −0.136, +0.734, +0.788, +0.866, +0.482, +0.702, +0.890, +0.948.
  - Per-class null means: 0.372, 0.501, 0.008, 0.709, 0.783, 0.824, 0.246, 0.669, 0.887, 0.935.
  - Per-class p: 0.183, 0.594, 0.969, 0.278, 0.611, 0.175, 0.024, 0.167, 0.747, 0.438.
- **known_all_massbinned:** 146 concept columns.
  - Erased rank 53.
  - Accuracy after erasure 0.2646, loss 0.4782.
  - Null mean 0.1934 [q95 0.2246], **p 0.001**.
  - Probes after erasure: EFP R² −0.033, tau21 −0.020, tau32 −0.021, n_const −0.023, ptd −0.029, width −0.027 (all complete). **mass bins 0.082 (limit 0.076) and sdmass bins 0.081 (limit 0.081): not complete.**
  - Per-class recall loss: +0.400, +0.046, +0.008, +0.530, +0.734, +0.630, +0.364, +0.636, +0.886, +0.548.
  - Per-class null means: 0.096, 0.103, 0.041, 0.164, 0.284, 0.248, 0.090, 0.195, 0.418, 0.295.
  - Per-class p: 0.001, 0.84, 0.753, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.008.

## CPU P3d. Mass-removal nulls (reduced, 5,000 eval jets; `runs/wp4/reduced/mass/`)

ParT_kin accuracy on the unmodified jets is 0.7414. Changes in accuracy are paired-bootstrap values with 95% CIs. "Claims" counts the classes with a BH-claimed change in recall (q = 0.05).

| variant | d accuracy [95% CI] | flips | claims |
|---|---|---|---|
| massless | −0.1046 [−0.1170, −0.0930] | 0.263 | 7 |
| muons_massless | −0.0174 [−0.0222, −0.0126] | 0.039 | 4 |
| pion_mass | −0.0196 [−0.0262, −0.0126] | 0.098 | 8 |
| permuted_mass | −0.1080 [−0.1194, −0.0958] | 0.246 | 7 |
| **muons_pion_mass** | −0.0384 [−0.0444, −0.0324] | 0.059 | 4 (Hbb −0.094, Hgg, Hqql −0.162, Tbl −0.124) |
| **matched_momentum_null** | −0.0022 [−0.0042, −0.0002] | 0.007 | 0 |

For comparison, WP3g measured massless −0.1059 and permuted −0.1150 on 50k jets. For matched_momentum_null, 1.0e-5 of the particles had |p| < m and were left unchanged; 73.9% of the particles are massive.

**Pre-set reading:** matched_momentum_null costs much less than massless (−0.002 vs −0.105).

Mean |change| of the inputs. The particle inputs are standardised. pt_log, logptrel, deltaR, deta and dphi do not change, except under matched_momentum_null. ln z does not change except under matched_momentum_null.

| variant | e_log | logerel | ln kT | ln Δ | ln m² |
|---|---|---|---|---|---|
| massless | 4.75e-4 | 5.21e-4 | 4.98e-3 | 4.98e-3 | 0.185 |
| muons_massless | 6.1e-7 | 6.9e-7 | 4.3e-6 | 4.3e-6 | 2.9e-4 |
| pion_mass | 3.51e-4 | 4.21e-4 | 3.49e-3 | 3.49e-3 | 0.081 |
| permuted_mass | 1.54e-3 | 1.60e-3 | 1.39e-2 | 1.39e-2 | 0.279 |
| muons_pion_mass | 4.5e-7 | 5.1e-7 | 3.2e-6 | 3.2e-6 | 1.5e-4 |
| matched_momentum_null | 4.72e-4 | 5.17e-4 | 1.23e-3 | 2.2e-4 | 1.0e-3 |

Further columns for matched_momentum_null: pt_log 5.24e-4, logptrel 5.68e-4, deltaR 9.0e-5, deta 2.1e-5, dphi 2.0e-5, ln z 1.07e-3.

**Muon precision** (1,141 muons in the 5k eval jets):
- |p| quantiles (GeV): min 0.77, 1% 1.36, 10% 5.64, median 75.2, 90% 414, 99% 906, max 1959.
- Shift of ln E − ln pT from the muon mass to the pion mass: median 7.4e-7, 90% 1.3e-4, 99% 2.2e-3, max 6.9e-3.
- Fraction of muons with a shift > 1e-5: 0.254.
- Fraction where the standardised shift exceeds the float32 spacing of the standardised input (median spacing 1.19e-7): 0.609.

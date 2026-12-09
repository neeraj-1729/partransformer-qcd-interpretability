# Pre-registration, amendments and disclosures

This is the full protocol list for "What does the Particle Transformer know about QCD?" (revised version). Table 10 (appendix A) of the paper summarises it. The dated entries are in `DECISIONS.md`, and the pre-registered designs are in `PLAN.md`.

Every design choice, calibration acceptance rule and amendment was recorded in the timestamped decision log before the corresponding real-model outcomes were examined. There are seven exceptions, given below as Disclosures 1–7.

1. **Per-particle SAE criterion** (pre-registered before any per-particle SAE was trained).
   - The pre-registered criteria (a)–(c) used 19 isotropic causal null draws and frequency-matched 95th-percentile alignment thresholds.
   - Both amendments below are explicitly post hoc. They were motivated by calibration failure or by p-value floors, not by inspecting real latents.
   - The pre-registered counts (58 latent–configuration pairs) are reported alongside the amended results in section 7.2 of the paper.
   - *Amendment 1 (causal calibration and FDR):*
     - The miscalibrated isotropic null was replaced with p_a = max(p_cov, p_shuf).
     - Criterion (b) became a Bonferroni-corrected empirical p-value.
     - BH and BY at q = 0.05 were added.
     - The change was validated on control latents, with a pre-set ceiling of at most 7.5% passing at α = 0.05, before real outputs were opened.
   - *Amendment 2 (Monte Carlo resolution only):*
     - Null draws and frequency-matched control pools at the last particle layer were raised from 499 to 4,999 (control seeds 1–8).
     - The test statistic, nulls, α, family and q were not changed.
     - The test was re-calibrated on the full control families before real outputs were opened.
2. **LEACE concept erasure** (pre-registered before any full-scale run).
   - The probe-completeness gate (rule 2) and the between-jet covariance null (W B W) were added after a tiny CPU smoke test (400 fit / 200 eval jets per file, 19 nulls, numbers unused). The smoke test had shown residual probes and failed negative controls under a uniform whitened null at the token hooks.
   - *Disclosure 1:*
     - The automated decision script that applies the erasure rules was written after the jet-embedding numbers had appeared in the job log, and before any last-particle-layer output existed.
     - It applies BH over all nine physics concepts.
     - The alternative reading, BH only over concepts that pass completeness, gives the same five claims at the jet embedding and zero claims at the last particle layer.
3. **SAE group ablation** (pre-registered before any group-ablation number existed).
   - *Disclosure 2:* the design and rules were written after the LEACE results and the per-configuration SAE group sizes were known. No single-latent ablation column or group-ablation output was used.
   - *Disclosure 3:* the exploratory aligned-only null (p_al) was added after reading the first GPU smoke run for timing and energy ratios, before the full run. It stays strictly outside all decision rules and BH families.
4. **IRC response** (pre-registered before any IRC response was computed).
   - Perturbations, quantities, thresholds, controls and decision rules were fixed in advance and not amended after the smoke test.
   - *Disclosure 4:*
     - The design was written after the SAE, concept-erasure and seed-0 group-ablation results were known.
     - The population quantity, the per-jet summed latent activation, turned out to respond to the particle count by construction. This limits rules 3 and 4; it is reported, not corrected post hoc.
5. **Group ablation across SAE seeds** (pre-registered before any seed-1 or seed-2 label or ablation number existed).
   - The group-ablation design and rules were reused unchanged, with one added cross-seed rule: a group must be claimed in at least two of three seeds.
   - There was no amendment after the smoke test.
   - *Disclosure 5:* the study was designed after the seed-0 results were known, in order to test them.
6. **Robustness studies** (pre-registered together, before any of their numbers existed).
   - The studies are:
     - classifiers on the known observables;
     - removal of the generator masses;
     - the per-particle IRC test of SAE latents;
     - the ParT_full tests.
   - Implementation choices the plan left open, including the criterion for a flat learning curve, were logged before each full run. No amendment followed any smoke test.
   - *Disclosure 6:* these studies were designed after all earlier results were known, in order to test them.
7. **Later controls** (WP4, `WP4_CONTROLS.md`; designs and expected readings logged before any of their numbers existed).
   - The controls are:
     - the EFN and PFN readout controls;
     - readouts refitted after erasing multiplicity;
     - random-direction nulls;
     - readout errors and signed shifts;
     - the exact-split diagnostics and per-jet distributions;
     - the additivity positive control;
     - concept correlations, conditional erasure and binned erasure of the known observables;
     - the muon-to-pion-mass and matched-momentum variants;
     - fine-tuning on massless inputs, with a fine-tuned control on unmodified inputs (P4).
   - **Run.** All reported numbers except P4 come from one run of the full design: 200k fit and 50k evaluation jets, GPU job 11125, 0.30 GPU-h. Outputs are in `runs/wp4_gpu/`, with the summary in `runs/wp4/SUMMARY.md`.
   - **CPU replication.** Because the GPU queue was blocked, a replication on a login-node CPU was logged in advance (outputs in `runs/wp4/` and `runs/wp4/reduced/`).
     - Its ParT_kin-dependent parts ran on 50k fit and 5k evaluation jets.
     - Every pre-set reading agrees between the two runs.
     - The only difference: the conditional increment of τ32 given (m_J, n_const), significant in the full run, is not significant on the reduced sample (p = 0.126).
   - **P4 run.** P4 ran last, as GPU job 11154 (0.34 GPU-h), with its design logged before the run and not changed. It used 10⁶ training jets not used elsewhere and the same 50k evaluation jets. Output: `runs/wp4_gpu/finetune.json`; numbers in `runs/wp4/SUMMARY.md`.
   - *Disclosure:* one epoch of fine-tuning on unmodified inputs costs 0.013 against the pretrained checkpoint, so the control is not neutral. The information content of the masses is therefore taken between the two fine-tuned models, which used identical steps, as designed.
   - *Disclosure 7:* these controls were designed after all earlier results were known, in order to test them.

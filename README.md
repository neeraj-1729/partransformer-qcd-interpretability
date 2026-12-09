# What does the Particle Transformer know about QCD?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24671641.svg)](https://doi.org/10.5281/zenodo.24671641)

Analysis code, pre-registration and result tables for

> Neeraj and A. Sarkar, *What does the Particle Transformer know about QCD?
> Sparse autoencoders and concept erasure with null controls*,
> [arXiv:2611.35801](https://arxiv.org/abs/2611.35801) [hep-ph] (2026).

The study asks which QCD information the public kinematic Particle Transformer
checkpoint (`ParT_kin`) encodes and uses on JetClass, with sparse autoencoders
(SAEs), linear concept erasure (LEACE), SAE group ablation and direct infrared
and collinear (IRC) perturbations, each tested against null controls that can
fail. Decision rules were fixed before the corresponding results existed.

## Pre-registration and decision log

- `PLAN.md`: research plan. The learned-feature criterion for single SAE
  latents is pre-registered in section 4; section 5 holds the pre-registered
  designs of the concept-level and follow-up studies (WP3b-WP3i): perturbations,
  nulls, controls, thresholds and decision rules. Section 4 also records the
  results.
- `DECISIONS.md`: dated decision log of implementation choices, amendments,
  smoke-test outcomes and job numbers for each study.

- `PROTOCOL_DISCLOSURES.md`: the full list of post-hoc amendments and
  disclosures. Appendix A of the revised paper summarises it in one table.
- `WP4_CONTROLS.md`: specification of the later controls (WP4), written before
  any of their numbers existed (added in v1.1.0).

The paper's Appendix A summarises the timeline and the amendments. Commit hashes quoted in `PLAN.md` and `DECISIONS.md`
refer to the private development repository; this archive is a snapshot of
its final state (code, plan, log and result tables).

## Installation

```
python3 -m venv .venv && . .venv/bin/activate
pip install torch                     # the CUDA build for your machine
pip install -e '.[test]'              # pins weaver-core 0.4.17
scripts/get_part_models.sh            # pretrained ParT weights -> models/
python3 scripts/get_jetclass.py val -o data/jetclass   # JetClass validation split (Zenodo 6619768), ~7.6 GB
python3 -m pytest -q tests
```

`weaver-core` must be 0.4.x: the public 2022 ParT checkpoints load into 0.5.x
without error but give wrong outputs (accuracy 0.79 -> 0.27 on 3,000 jets).

## Code

- `src/jetsae/`: library: model hooks and input building (`model.py`,
  `inputs.py`), top-k SAE (`sae.py`), observables and EFPs
  (`observables.py`), latent-observable matching (`match.py`), LEACE
  (`erasure.py`), group ablation (`groups.py`), IRC perturbations (`irc.py`),
  generator-mass changes (`masses.py`), paired bootstrap (`bootstrap.py`).
- `scripts/`: one script per analysis step (table below).
- `slurm/iitmandi/`: the batch jobs as run (NVIDIA B200, one 45 GB MIG slice per
  job); job numbers and run times are in `DECISIONS.md`.
- `tests/`: unit tests.
- `paper/make_figures.py`: Figs. 1 and 2 of the paper (`paper/figures/`).

## Paper sections and the code behind them

| Paper | Study | Scripts |
|---|---|---|
| Sec. II (setup, ParT_full check) | | `extract.py`, `part_full_check.py` |
| Sec. III (SAEs, controls) | | `extract_tokens.py`, `train_sae.py`, `summarise_saes.py` |
| Sec. III B, IV A-B (criterion, population, cut-flow) | | `criteria.py`, `criteria_fdr.py`, `population.py`, `binding.py`, `floor_bound.py` |
| Sec. IV C (muon-specific latents) | | `lepton_check.py` |
| Sec. IV C (generator masses removed) | WP3g | `mass_removal.py` |
| Sec. V A (LEACE) | WP3b | `concept_erasure.py`, `erasure_rules.py` |
| Sec. V A (classifiers on known observables) | WP3f | `known_classifiers.py` |
| Sec. V B (group ablation, seed 0) | WP3c | `group_ablation.py`, `group_ablation_rules.py` |
| Sec. V B (group ablation across seeds) | WP3e | `seed_labels.py`, `group_ablation.py --sae-seed`, `group_ablation_rules.py`, `group_ablation_seeds.py` |
| Sec. VI (IRC response) | WP3d | `irc_response.py`, `irc_rules.py` |
| Sec. VI (per-particle IRC test) | WP3i | `irc_tokens.py` |
| Sec. VII (ParT_full) | WP3h | `concept_erasure.py --variant full`, `irc_response.py --variant full`, `mass_removal.py --variant full` |

Later controls (WP4, added in v1.1.0; appendix A and the sections on concept
erasure, IRC response and generator masses of the revised paper):

| Study | Scripts | Outputs |
|---|---|---|
| P1a-c, P2: EFN/PFN readout controls, multiplicity-erased refits, random-direction null, additivity control | `wp4_irc_controls.py` | `runs/wp4_gpu/efn_pfn/`, `readout_erasure/`, `random_directions.csv`, `additivity_controls.csv` |
| P1d-f: readout errors and signed shifts, exact-split handling, per-jet distributions | `wp4_irc_cpu.py` | `runs/wp4_gpu/readout_error.csv`, `split_handling.json`, `irc_hist.npz` |
| P3a-c: concept correlations, conditional erasure, binned known_all | `wp4_erasure.py` | `runs/wp4_gpu/erasure/` |
| P3d: mass-removal nulls (muons at the pion mass, matched-momentum null) | `wp4_mass.py`, `src/jetsae/masses_wp4.py` | `runs/wp4_gpu/mass/` |
| P4: fine-tuning without masses, with a fine-tuned control (added in v1.2.0; job `slurm/iitmandi/wp4_finetune.sbatch`) | `wp4_finetune.py` | `runs/wp4_gpu/finetune.json` |
| Summary | `wp4_summary.py` | `runs/wp4/SUMMARY.md` |

The full specification ran as one GPU job (`slurm/iitmandi/wp4.sbatch`); its
outputs in `runs/wp4_gpu/` are the primary results. `runs/wp4/` holds the
login-node CPU runs, including the reduced-sample replication in
`runs/wp4/reduced/` (see `DECISIONS.md`, 2026-12-09).

The `*_rules.py` scripts apply the pre-registered decision rules to the raw
outputs and write the decision files.

## Results

`runs/` holds the result tables of the follow-up studies (WP3d-WP3i) as
committed from the cluster: `irc/`, `irc_tokens/`, `group_ablation_seeds/`,
`known_classifiers/`, `mass_removal/` and `part_full/`, and of the later
controls in `wp4_gpu/` and `wp4/`. The numbers of the
earlier studies (SAE criterion, population test, WP3b, WP3c) are recorded in
`PLAN.md` section 4 and in `DECISIONS.md`; they are regenerated by the scripts
above. Activations, SAE
checkpoints and per-jet outputs are not included (tens to hundreds of GB).

## Data

- JetClass (Qu, Li, Qian 2022): https://doi.org/10.5281/zenodo.6619768
- Pretrained ParT weights: https://github.com/jet-universe/particle_transformer
  (downloaded by `scripts/get_part_models.sh`)

## Licence and citation

Code: MIT licence (`LICENSE`). Please cite the paper and this archive,
doi:[10.5281/zenodo.24671641](https://doi.org/10.5281/zenodo.24671641) (all
versions; see `CITATION.cff`).

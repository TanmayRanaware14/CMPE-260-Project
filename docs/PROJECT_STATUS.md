# Project status before the final IR-count study

Recorded at git revision `6ce5e1ce114eccc76617eb1476a780c62e515f61` before the final experiment code was added. The working tree at that revision contained the random-baseline pilot and no trained policies.

## Verified in this repository

- CompilerGym `llvm-v0` loads, and `scripts/smoke_test.py` had already completed on `cbench-v1/qsort` (56 Autophase features, 124 passes).
- `docs/checkin2/random_baseline.csv` is the historical pilot: 12 successful episodes, four training programs, seeds 7, 17, and 27. `cbench-v1/qsort` seed 7 goes from 638 to 760 instructions, about -19.12%. A later replay matched the action list and both counts.
- `run_greedy_first_action()` existed and had not been evaluated.
- `train_ppo()` existed and had not been called. `src/evaluation.py` and `src/plotting.py` were empty.
- No checkpoint files were in this repository.

## Unverified earlier claims

A separate directory, `Desktop/Projects/CMPE-260-Project`, contains summary CSVs that mention PPO and greedy results. That directory has no saved PPO checkpoints and is not this repository. Those numbers were not copied and are not targets.

The Check-In 4 PDF named in the task was not present in this workspace. No figure or sentence from it was used as a measurement.

## Final run

The IR instruction-count study has been executed from `configs/final.json`. Preflight tests passed, and every baseline and PPO episode in `experiments/final/failure_summary.json` completed. Three PPO seeds (7, 17, and 27) each requested 50,000 steps and recorded 50,176 actual steps. Their selected checkpoints are `experiments/final/ppo/seed_*/best_model.zip`. Held-out evaluation covers six unseen cBench programs and seven CHStone programs. Summaries, figures, and the report were generated from those files. Older PPO and greedy numbers from Check-In 4 and from the other project directory were not used.

## Environment note

This Mac is Apple Silicon. CompilerGym 0.2.5 supplies an x86_64 macOS build, so the project environment is x86_64 Python 3.9 under Rosetta. The current Command Line Tools `libxcrun` is arm64-only. `src/environment.py` therefore installs a small linker wrapper around the bundled clang before creating an environment. That wrapper is what allows benchmark initialization to link. It does not change pass behavior or instruction-count definitions.

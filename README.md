
# Distribution-Shift-Aware Reinforcement Learning for Compiler Pass Ordering

This project investigates whether reinforcement learning can learn LLVM optimization-pass sequences that generalize to unseen programs.

## Research question

Can a PPO agent learn optimization-pass sequences that improve a compiler optimization objective and generalize to held-out benchmark programs?

## Initial scope

- Environment: CompilerGym LLVM (`llvm-v0`)
- Observation: LLVM Autophase features
- Initial reward: `IrInstructionCountOz`
- RL algorithm: Proximal Policy Optimization (PPO)
- Baselines: random action selection and greedy action selection
- Evaluation: held-out programs, optimization budgets, and multiple random seeds

## Setup

CompilerGym 0.2.5 publishes a macOS wheel for x86_64. On Apple Silicon, the tested environment is an x86_64 Python 3.9 install under Rosetta:

```bash
CONDA_SUBDIR=osx-64 conda create -p .venv python=3.9 pip -y
.venv/bin/python -m pip install "pip==24.0" "setuptools==65.5.1"
.venv/bin/python -m pip install "numpy<2"
.venv/bin/python -m pip install gym==0.21.0 --no-build-isolation
.venv/bin/python -m pip install -r requirements.txt
```

`gym==0.21.0` needs that older pip and setuptools. The remaining pins are in `requirements.txt`, and the versions imported for the final run are in `experiments/final/environment.json`.

On this Mac, the current `libxcrun` is arm64-only, so an x86_64 process cannot probe the system compiler or link through CompilerGym's bundled clang. Importing `src.environment` installs a linker wrapper under `~/.local/share/compiler_gym` only when the process is macOS and `platform.machine()` is x86_64. Native arm64 Python and non-macOS platforms do not install it. When the `c++` probe fails, the same import points `CXX` at `scripts/host_cxx.sh`. The wrapper is a host-link workaround. It is not part of the pass-ordering policy and it is not stored in the repository.

Test the environment from the repository root:

```bash
.venv/bin/python scripts/smoke_test.py
```

## Random baseline pilot

`scripts/run_random_baseline.py` connects the configuration loader, CompilerGym environment, and random policy. It runs one episode for every training benchmark and seed. Validation and test programs are left unused. Each episode applies at most `max_episode_steps` randomly chosen LLVM passes, then records the result.

Run it from the repository root:

```bash
.venv/bin/python scripts/run_random_baseline.py --config configs/default.json --seeds 7 17 27 --output results/random_baseline.csv
```

Those seeds and that output path are the defaults. Generated files under `results/` stay ignored. The same command with `--output docs/checkin2/random_baseline.csv` writes the check-in copy, which is tracked with the runner.

Important CSV fields:

- `benchmark`, `split`, and `seed` identify the training program and the action-selection seed. `split` is `train` for this pilot.
- `steps_taken` is the number of passes applied. `actions` is a JSON list of pass indices, so a sequence can be inspected or replayed.
- `initial_ir_count` and `final_ir_count` are raw `IrInstructionCount` observations taken on the original program and after the sequence. `instruction_delta` is `initial_ir_count - final_ir_count`. `instruction_reduction_pct` is that delta as a percentage of the initial count, and only when the initial count is positive. A negative percentage means the sequence increased the instruction count.
- `total_reward` is the sum of per-step `IrInstructionCountOz` rewards. That reward is scaled against the `-Oz` baseline, so it is a different number from `instruction_reduction_pct`.
- `elapsed_seconds` is wall-clock time for the optimization procedure: resetting to the original program and applying the sampled passes. It is not the execution time of the compiled program, and it does not include environment construction or the separate instruction-count reads.
- `status` is `ok`, `error`, or `aborted`. A failed or aborted row keeps the benchmark, seed, and `error` text. Counts, the percentage, and the cumulative reward are left blank when that optimization outcome is not available. Blank cells are missing measurements, not zeros.

A negative `instruction_reduction_pct` means the sampled sequence increased the IR instruction count.

## Final IR instruction-count study

The frozen study is `configs/final.json` with the program list in `configs/benchmark_manifest.json`. Training uses `cbench-v1` qsort, crc32, adpcm, and bitcount. Validation uses sha and dijkstra. The within-cBench test set is blowfish, stringsearch, patricia, rijndael, susan, and gsm. The CHStone set is aes, dfadd, dfdiv, dfmul, dfsin, mips, and motion. Each episode commits at most 20 passes. The training reward remains `IrInstructionCountOz`. Reported percentages are raw instruction-count changes, not that reward.

One command reruns the stages. A completed stage is reused only when three things match: the configuration hash, the computation provenance (hashes of the measurement code plus the Python and package versions), and the required output files. Checkpoints must be non-empty zip files, and PPO metadata must name `IrInstructionCountOz`. A stage recorded before provenance existed is stamped once when those files are intact. `--force` reruns every stage in place. `--fresh-output` writes a new directory and does not reuse the frozen run.

```bash
.venv/bin/python scripts/run_experiments.py --config configs/final.json
.venv/bin/python scripts/run_experiments.py --config configs/final.json --force
.venv/bin/python scripts/run_experiments.py --config configs/final.json --fresh-output experiments/rerun
```

Individual stages:

```bash
.venv/bin/python tests/test_measurements.py
.venv/bin/python scripts/evaluate_suite.py --config configs/final.json --methods references random sequential_greedy --tag baselines
.venv/bin/python scripts/train_ppo.py --config configs/final.json --seed 7 --timesteps 5000 --output experiments/ppo_pilot/seed_7
.venv/bin/python scripts/train_ppo.py --config configs/final.json --seed 7 --output experiments/final/ppo/seed_7
.venv/bin/python scripts/evaluate_suite.py --config configs/final.json --methods ppo --tag ppo --ppo-root experiments/final/ppo
.venv/bin/python scripts/analyze_results.py
.venv/bin/python scripts/generate_report.py
.venv/bin/python scripts/verify_checkpoints.py --config configs/final.json
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

## Presentation demonstration

These commands load a saved checkpoint and apply it in a new compiler session. They do not train and they do not rewrite `experiments/final`.

```bash
.venv/bin/python scripts/demo_project.py --config configs/final.json --check
.venv/bin/python scripts/demo_project.py --config configs/final.json --benchmark blowfish --seed 7
.venv/bin/python scripts/demo_project.py --config configs/final.json --benchmark dfadd --seed 7
.venv/bin/python scripts/demo_project.py --config configs/final.json --benchmark blowfish --seed 7 --include-greedy
```

`--check` runs `tests/test_measurements.py` and `tests/test_cache_checks.py` through unittest, then `scripts/verify_checkpoints.py`. A live rollout prints every committed pass. Fresh counts are labeled separately from the saved experiment row. Traces and `before.ll` / `after.ll` go under `demonstrations/`. `--include-greedy` runs the full sequential search on that one program.

`scripts/run_baselines.py` and `scripts/evaluate_ppo.py` are deprecated. Running either one prints the canonical command and does not start another study. The measured reward remains `IrInstructionCountOz`.

`train_ppo.py` requests 50,000 environment steps unless `--timesteps` is set. Stable-Baselines3 finishes the current rollout, so the saved metadata records the actual step count. Checkpoints are chosen by mean raw instruction-count reduction on the validation programs. Evaluation loads `best_model.zip` from disk.

The final measurements are in `experiments/final/`. Figures are in `reports/figures/`. The report is `reports/final_report.md`, with `final_report.docx`, `final_report.pdf`, and `reports/final_presentation.pptx`. Instruction-count reduction is not compiled-program runtime and it is not object-code size.

# Distribution-Shift-Aware Reinforcement Learning for Compiler Pass Ordering

Tanmay Ranaware and Jordan Phillips

CMPE 260

Repository: https://github.com/TanmayRanaware14/CMPE-260-Project

## Abstract

This study asks whether one Proximal Policy Optimization (PPO) policy can choose sequences of LLVM optimization passes that reduce LLVM IR instruction count on programs it was not trained on. The policy is trained on four cBench programs for a fixed budget of 20 passes, using the CompilerGym reward IrInstructionCountOz. It is compared with random selection, a sequential greedy search on the raw instruction count, and the LLVM -O3 and -Oz reference counts. Evaluation uses held-out cBench programs and a separate CHStone set. On the within-cBench test split, the equal-program mean IR reduction is 41.94% for PPO, 56.68% for sequential greedy, 10.05% for random selection, and 54.64% for -Oz. On CHStone, PPO's equal-program mean is 50.87%. IR instruction-count reduction does not establish faster execution or smaller machine code. Within-suite results speak to unseen programs from the same suite. The CHStone results are a second evaluation setting, not a proof that the policy solves distribution shift in general.

## 1. Introduction

The order of compiler optimization passes changes the code a compiler emits. The phase-ordering problem is too large for exhaustive search: CompilerGym's LLVM environment exposes 124 passes, and this study allows a sequence of 20 committed passes. A policy that memorizes the four training programs is not enough. The research question is whether a shared PPO policy learns pass sequences whose instruction-count reductions transfer to unseen cBench programs and to CHStone programs.

The study answers three narrower questions:

1. How much raw IR instruction-count reduction do random search, sequential greedy search, -O3, and -Oz achieve under the same starting states?
2. Does one PPO policy trained on qsort, crc32, adpcm, and bitcount reduce instruction count on held-out programs?
3. How stable is that result across three training seeds and across prefixes of 5, 10, and 20 passes?

## 2. Related work

LLVM is the compiler infrastructure used here (Lattner and Adve, CGO 2004). CompilerGym exposes LLVM pass ordering as a Gym-style environment (Cummins et al., CGO 2022, https://doi.org/10.1109/CGO53902.2022.9741258). Its Autophase observation is the 56-feature static IR summary from AutoPhase (Haj-Ali et al., Proceedings of Machine Learning and Systems, 2020). AutoPhase studied phase ordering for high-level synthesis and compared deep reinforcement learning with greedy search, genetic search, and -O3. This project uses the same feature family and a different objective: LLVM IR instruction count, not circuit latency.

cBench comes from the Collective Benchmarks / MiDataSets line of work (Fursin, Cavazos, O'Boyle, and Temam, HiPEAC 2007). CHStone is a C benchmark suite built for high-level synthesis (Hara, Tomiyama, Honda, Takada, and Ishii, ISCAS 2008). PPO is the clipped-surrogate policy-gradient method of Schulman, Wolski, Dhariwal, Radford, and Klimov (arXiv:1707.06347, 2017). Training uses Stable-Baselines3 (Raffin et al., Journal of Machine Learning Research, 2021).

## 3. Problem formulation

An episode starts from an unoptimized benchmark. At each step the agent commits one of 124 LLVM passes. The episode terminates when 20 passes have been committed. Truncation is reserved for an external interruption and did not occur in the final evaluation. The observation has 58 float32 values: log1p of the 56 Autophase features, the current raw instruction count divided by the initial count, and the fraction of the pass budget still remaining. At reset the last two values are 1 and 1. After the twentieth pass the remaining-budget feature is 0.

The training reward is CompilerGym's IrInstructionCountOz. On the installed implementation the step reward is the drop in raw instruction count divided by max(O0 count - Oz count, 1). For every program in the frozen manifest, the initial IrInstructionCount matched O0 and the Oz gap was positive, so the denominator was the actual Oz gap and was not clamped. The cumulative reward is therefore (initial count - final count) / (initial count - Oz count). That is not the percentage reduction from the original program.

The reported percentages are separate:

- reduction_pct = 100 * (initial_count - final_count) / initial_count
- improvement_vs_oz_pct = 100 * (oz_count - final_count) / oz_count
- improvement_vs_o3_pct uses the same formula with the -O3 reference count

A negative reduction means the sequence increased the IR instruction count. -O3 and -Oz counts are CompilerGym reference observations, not single actions in the 124-pass space. Their lookup time is stored as reference time and is not described as the runtime of the compiled program. Optimization seconds measure the search or policy rollout after the compiler service is already open.

## 4. Methods

Random selection draws each pass uniformly with NumPy's Generator, using seeds 7, 17, and 27. The same seed produces the same action indices on every program because the sampler does not read the observation. The one-step sampled greedy helper from the earlier pilot is unchanged and is not the evaluated baseline.

Sequential greedy, at the current committed state, tries every pass. It prefers an environment fork so a failed candidate cannot replace the committed program. It commits the pass with the largest immediate drop in raw instruction count. Equal counts keep the lowest action index. It stops when no pass strictly improves the count or 20 passes have been committed. Repeated passes are allowed. The final unsuccessful sweep is included in the trial count.

PPO trains one shared MlpPolicy on the four training programs. The network has two hidden layers of 64 units. The learning rate is 0.0003, the rollout length is 256, the batch size is 64, gamma is 1.0, GAE lambda is 0.95, the clip range is 0.2, and the entropy coefficient is 0.01. Execution is on CPU with one environment. Each final seed requests about 50,000 environment steps. Validation programs are scored every 2,048 steps. The checkpoint with the highest mean raw instruction-count reduction on the validation programs is the one that is evaluated. Ties keep the earlier checkpoint. Test programs are not used to choose checkpoints. Final evaluation uses deterministic action selection and loads the saved checkpoint from disk.

## 5. Programs and splits

Programs were frozen after a load check and before training. All 19 candidates loaded. Their initial IR texts have distinct SHA-256 hashes. A hash match would have marked a duplicate starting state. Different hashes do not prove that two programs are unrelated.

Training: cbench-v1/qsort, crc32, adpcm, bitcount.

Validation: cbench-v1/sha, dijkstra.

Within-cBench test: cbench-v1/blowfish, stringsearch, patricia, rijndael, susan, gsm.

CHStone test: chstone-v0/aes, dfadd, dfdiv, dfmul, dfsin, mips, motion.

CHStone programs named adpcm, sha, blowfish, and gsm were excluded because those names also appear in the cBench partitions. cbench-v1/stringsearch2 was excluded because it is another variant of the selected stringsearch program.

## 6. Software

Python 3.9.23 on macOS-27.2-x86_64-i386-64bit, machine tag x86_64 (x86_64 Python under Rosetta on Apple Silicon). CompilerGym 0.2.5 with LLVM 10.0.0. Gym 0.21.0, Gymnasium 0.29.1, Stable-Baselines3 2.3.2, and PyTorch 2.2.2. The exact import versions recorded for the run are in experiments/final/environment.json.

CompilerGym's bundled clang is an x86_64 binary. The current macOS libxcrun is arm64-only, so benchmark initialization could not link until a repository-local linker wrapper forwarded ld through the arm64 system linker. Pass selection still uses the bundled LLVM 10 opt pipeline. The wrapper is a host-link workaround, not a change to the reward.

## 7. Results

Means below average successful seeds inside each program, then average programs equally inside a split. Random and PPO have three seeds. Greedy, -O3, and -Oz are single deterministic measurements per program and are not treated as independent replicates.

In the table, mean and median are raw instruction-count reduction. The -Oz column is 100 * (Oz count - final count) / Oz count. W/T/L counts programs whose final count is lower than, equal to, or higher than the -Oz count.

| Split | Method | Programs | Mean (%) | Median (%) | vs -Oz (%) | W/T/L |
|---|---|---:|---:|---:|---:|---|
| training | Original | 4 | 0.00 | 0.00 | -124.19 | 0 / 0 / 4 |
| training | LLVM -O3 | 4 | 9.89 | 30.51 | -92.32 | 0 / 0 / 4 |
| training | LLVM -Oz | 4 | 54.80 | 52.71 | 0.00 | 0 / 4 / 0 |
| training | Random | 4 | -1.79 | -4.19 | -129.42 | 0 / 0 / 4 |
| training | Sequential greedy | 4 | 56.27 | 55.32 | 2.72 | 2 / 1 / 1 |
| validation | Original | 2 | 0.00 | 0.00 | -71.28 | 0 / 0 / 2 |
| validation | LLVM -O3 | 2 | 14.96 | 14.96 | -45.45 | 0 / 0 / 2 |
| validation | LLVM -Oz | 2 | 41.55 | 41.55 | 0.00 | 0 / 2 / 0 |
| validation | Random | 2 | -4.53 | -4.53 | -79.13 | 0 / 0 / 2 |
| validation | Sequential greedy | 2 | 49.36 | 49.36 | 12.82 | 1 / 0 / 1 |
| cBench test | Original | 6 | 0.00 | 0.00 | -130.83 | 0 / 0 / 6 |
| cBench test | LLVM -O3 | 6 | 47.05 | 47.06 | -19.24 | 0 / 0 / 6 |
| cBench test | LLVM -Oz | 6 | 54.64 | 52.75 | 0.00 | 0 / 6 / 0 |
| cBench test | Random | 6 | 10.05 | 12.34 | -109.78 | 0 / 0 / 6 |
| cBench test | Sequential greedy | 6 | 56.68 | 55.61 | 3.88 | 5 / 0 / 1 |
| CHStone | Original | 7 | 0.00 | 0.00 | -123.68 | 0 / 0 / 7 |
| CHStone | LLVM -O3 | 7 | 30.59 | 42.49 | -56.67 | 1 / 0 / 6 |
| CHStone | LLVM -Oz | 7 | 54.39 | 57.42 | 0.00 | 0 / 7 / 0 |
| CHStone | Random | 7 | -2.79 | -6.02 | -131.30 | 0 / 0 / 7 |
| CHStone | Sequential greedy | 7 | 56.08 | 59.35 | 3.67 | 7 / 0 / 0 |
| training | PPO | 4 | 49.62 | 51.09 | -11.64 | 1 / 0 / 3 |
| validation | PPO | 2 | 44.43 | 44.43 | 4.36 | 1 / 0 / 1 |
| cBench test | PPO | 6 | 41.94 | 39.67 | -29.32 | 0 / 0 / 6 |
| CHStone | PPO | 7 | 50.87 | 54.13 | -8.01 | 0 / 1 / 6 |

On the within-cBench test split, sequential greedy reaches 56.68% mean reduction, -Oz reaches 54.64%, -O3 reaches 47.05%, PPO reaches 41.94%, and random selection reaches 10.05%. PPO's win/tie/loss record against -Oz on that split is 0 / 0 / 6. On CHStone, the same order is greedy 56.08%, -Oz 54.39%, PPO 50.87%, -O3 30.59%, and random -2.79%. PPO's CHStone record against -Oz is 0 / 1 / 6.

On the training programs, PPO's equal-program mean reduction is 49.62%. That number is not a held-out result. The validation set was used to pick checkpoints, so validation scores are a model-selection measurement. The within-cBench test set and the CHStone set were not used to pick checkpoints. Across the cBench test programs, seed 7 averages 49.01%, seed 17 averages 36.80%, and seed 27 averages 40.00%. The study reports all three seeds.

### 7.1 PPO seeds and training cost

| Seed | Requested steps | Actual steps | Training seconds | Best validation (%) |
|---:|---:|---:|---:|---:|
| 7 | 50000 | 50176 | 162.6 | 44.81 |
| 17 | 50000 | 50176 | 196.0 | 44.94 |
| 27 | 50000 | 50176 | 188.3 | 43.54 |

| Split | Seed | Programs | Mean reduction (%) |
|---|---:|---:|---:|
| CHStone | 17 | 7 | 51.40 |
| CHStone | 27 | 7 | 48.93 |
| CHStone | 7 | 7 | 52.29 |
| cBench test | 17 | 6 | 36.80 |
| cBench test | 27 | 6 | 40.00 |
| cBench test | 7 | 6 | 49.01 |
| training | 17 | 4 | 45.35 |
| training | 27 | 4 | 50.09 |
| training | 7 | 4 | 53.42 |
| validation | 17 | 2 | 44.94 |
| validation | 27 | 2 | 43.54 |
| validation | 7 | 2 | 44.81 |

The gap between seeds is training-seed variation. The gap between programs inside one seed is program variation. Those are different sources of variation, and the three training seeds are not a large sample for a significance test. The report therefore stays with means, medians, and win/tie/loss counts.

### 7.2 Prefixes and pass use

Counts after 5, 10, and 20 committed passes are prefixes of the same 20-pass policy or search. They are not separately trained policies for those shorter budgets. If greedy stops before the budget, later prefixes keep its final state. Each cell averages seeds inside a program, then averages programs equally.

| Split | Method | 5 passes (%) | 10 passes (%) | 20 passes (%) |
|---|---|---:|---:|---:|
| cBench test | Random | 12.10 | 0.36 | 10.05 |
| cBench test | Sequential greedy | 55.01 | 56.42 | 56.68 |
| cBench test | PPO | 41.48 | 41.88 | 41.94 |
| CHStone | Random | 14.44 | 1.17 | -2.79 |
| CHStone | Sequential greedy | 55.89 | 56.08 | 56.08 |
| CHStone | PPO | 50.87 | 50.87 | 50.87 |

Across successful PPO rollouts the policy committed 1140 passes. 990 of those repeated the immediately previous pass, and 951 left the raw instruction count unchanged. A count-neutral pass is not a proof that the IR text was identical. The most selected passes were: -instcombine (409), -newgvn (338), -early-cse-memssa (207), -sroa (77), -simplifycfg (75), -mem2reg (34). The learned policy is repetitive: most committed actions repeat the previous pass, and most leave the instruction count unchanged. That pattern is a measured result. It helps explain why PPO reduces the count but does not match a search that tries every pass.

### 7.3 Failures

Every evaluated episode completed. Failure counts are zero in experiments/final/failure_summary.json.

## 8. Interpretation

Sequential greedy directly optimizes the quantity in the tables, so a strong greedy result is the expected behavior of a search that tries every pass. PPO is trained on the Oz-normalized reward and must act from the 58-value observation without trying the other 123 passes. Beating greedy is not required for the study to be complete.

A positive improvement versus -Oz means a lower instruction count than the -Oz reference. -Oz remains a strong instruction-count baseline on these programs. -O3 sometimes increases the IR instruction count relative to the unoptimized program, notably on qsort and on CHStone motion, because -O3 is a speed pipeline.

Within-cBench test performance is evidence about unseen programs from the same suite. CHStone performance is evidence about a second family of C programs compiled into this LLVM environment. Neither result, alone or together, establishes a general solution to distribution shift.

## 9. Changes from the initial plan

The repository's initial scope named Autophase features, the IrInstructionCountOz reward, random and greedy baselines, and held-out evaluation. The final observation keeps those 56 features and adds the current-count ratio and the remaining pass budget. The training reward stayed IrInstructionCountOz. It was not relabeled as an initial-count percentage, and the reported reduction percentages are computed separately from the raw counts. The evaluated greedy baseline is a full sequential search. The earlier sampled one-step greedy function remains in the code and was not used as this baseline.

The program list was frozen after checking which benchmarks load. The within-cBench test set adds patricia, rijndael, susan, and gsm to blowfish and stringsearch. CHStone supplies the cross-family set. CHStone adpcm, sha, blowfish, and gsm were left out because those names already appear in the cBench partitions. cbench-v1/stringsearch2 was left out as another variant of stringsearch. Runtime rewards, action masking, and additional learning algorithms were not part of this run.

## 10. Limitations

The objective is IR instruction count. It is not measured wall-clock speed and it is not object-code size. The pass budget is fixed at 20. The training set has four programs and the validation set has two, so checkpoint selection has a small sample. Three PPO seeds describe seed sensitivity. They do not support a precise confidence interval. Random seeds share action sequences across programs, so the twelve historical pilot rows are correlated and are not twelve independent trials. Greedy trial time includes candidate search. PPO time includes network inference. Reference-count time is not included in those optimization times.

## 11. Conclusion

The repository now trains one PPO policy per seed, selects its checkpoint on validation reduction, and evaluates that checkpoint on frozen held-out cBench and CHStone programs beside random search, sequential greedy search, -O3, and -Oz. The measured instruction-count changes are in Section 7 and in experiments/final. Future work can study runtime or code-size rewards, action masking, and larger training sets. Those extensions are outside this final run.

## 12. Team contributions

Jordan Phillips built the initial repository, the CompilerGym environment wrapper, the smoke test, and the first random, one-step greedy, and PPO function skeletons. Those commits are under the git author jordphilli. Tanmay Ranaware added the reproducible random-baseline runner, the Gymnasium 20-pass adapter, sequential greedy search, multi-program PPO training and checkpoint selection, the held-out evaluation, and this report. Those commits are under the git author TanmayRanaware.

## 13. Reproduction

From the repository root, with the tested x86_64 Python 3.9 environment:

```bash
python tests/test_measurements.py
python scripts/run_experiments.py --config configs/final.json
```

Completed stages are reused when the config hash, the computation-code and package provenance, and the required artifacts all match. `--force` reruns every stage. Individual stages:

```bash
python scripts/discover_benchmarks.py results/discovery.json
python scripts/evaluate_suite.py --config configs/final.json --methods references random sequential_greedy --tag baselines
python scripts/train_ppo.py --config configs/final.json --seed 7 --output experiments/final/ppo/seed_7
python scripts/evaluate_suite.py --config configs/final.json --methods ppo --tag ppo --ppo-root experiments/final/ppo
python scripts/analyze_results.py
python scripts/generate_report.py
python scripts/verify_checkpoints.py --config configs/final.json
```

The historical Check-In 2 pilot remains at docs/checkin2/random_baseline.csv.


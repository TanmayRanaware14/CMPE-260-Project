"""Run reference, baseline, and PPO evaluations from the frozen config."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from environment import action_names, make_compilergym_env
from evaluation import (
    EPISODE_COLUMNS,
    STEP_COLUMNS,
    evaluate_greedy,
    evaluate_ppo,
    evaluate_random,
    evaluate_references,
)
from records import canonical_hash, read_json, write_table


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--manifest", default="configs/benchmark_manifest.json")
    parser.add_argument("--output", default="experiments/final")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["references", "random", "sequential_greedy"],
    )
    parser.add_argument("--ppo-root", default="experiments/final/ppo")
    parser.add_argument("--tag", default="baselines")
    return parser.parse_args()


def iter_programs(config):
    for split, benchmarks in config["splits"].items():
        for benchmark in benchmarks:
            yield split, benchmark


def main():
    args = parse_args()
    config = read_json(args.config)
    manifest = read_json(args.manifest)
    output = Path(args.output)
    config_hash = canonical_hash({"config": config, "manifest": manifest})
    budget = int(config["episode_budget"])
    run_id = config["run_id"]
    episodes = []
    steps = []

    probe = make_compilergym_env(config["splits"]["train"][0])
    try:
        names = action_names(probe)
    finally:
        probe.close()

    ppo_models = {}
    if "ppo" in args.methods:
        from stable_baselines3 import PPO

        for seed in config["seeds"]:
            checkpoint = Path(args.ppo_root) / f"seed_{seed}" / "best_model.zip"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing PPO checkpoint: {checkpoint}")
            ppo_models[seed] = (PPO.load(str(checkpoint), device="cpu"), checkpoint)

    for split, benchmark in iter_programs(config):
        print(f"Evaluating {split}: {benchmark}", flush=True)
        identity = {
            "run_id": run_id,
            "config_hash": config_hash,
            "benchmark": benchmark,
            "split": split,
        }
        env = make_compilergym_env(benchmark)
        trial_env = make_compilergym_env(benchmark) if "sequential_greedy" in args.methods else None
        try:
            reference_rows, references = evaluate_references(env, identity, budget)
            if "references" in args.methods:
                episodes.extend(reference_rows)
            if "random" in args.methods:
                for seed in config["seeds"]:
                    row, trace = evaluate_random(
                        env, names, identity, budget, seed, references
                    )
                    episodes.append(row)
                    steps.extend(trace)
                    print(
                        f"  random seed {seed}: {row['status']} "
                        f"{row['reduction_pct']}",
                        flush=True,
                    )
            if "sequential_greedy" in args.methods:
                row, trace = evaluate_greedy(
                    env, trial_env, names, identity, budget, references
                )
                episodes.append(row)
                steps.extend(trace)
                print(
                    f"  greedy: {row['status']} {row['reduction_pct']} "
                    f"trials={row['candidate_trials']}",
                    flush=True,
                )
            if "ppo" in args.methods:
                for seed, (model, checkpoint) in ppo_models.items():
                    row, trace = evaluate_ppo(
                        model,
                        names,
                        identity,
                        budget,
                        seed,
                        checkpoint,
                        references,
                    )
                    episodes.append(row)
                    steps.extend(trace)
                    print(
                        f"  ppo seed {seed}: {row['status']} {row['reduction_pct']}",
                        flush=True,
                    )
        finally:
            env.close()
            if trial_env is not None:
                trial_env.close()

    write_table(output / f"{args.tag}_episodes.csv", EPISODE_COLUMNS, episodes)
    write_table(output / f"{args.tag}_steps.csv", STEP_COLUMNS, steps)
    print(f"Wrote {len(episodes)} episodes to {output}")


if __name__ == "__main__":
    main()

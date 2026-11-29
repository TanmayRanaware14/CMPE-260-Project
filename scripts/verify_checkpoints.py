"""Reload saved PPO checkpoints and rerun validation episodes.

This check does not read the run manifest and does not train. It compares
the deterministic final instruction count with experiments/final/ppo_episodes.csv.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO

from environment import action_names, make_compilergym_env
from evaluation import evaluate_ppo, evaluate_references
from records import read_json, read_table, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--episodes", default="experiments/final/ppo_episodes.csv")
    parser.add_argument("--ppo-root", default="experiments/final/ppo")
    parser.add_argument("--output", default="experiments/final/checkpoint_verification.json")
    args = parser.parse_args()

    config = read_json(ROOT / args.config)
    saved = read_table(ROOT / args.episodes)
    budget = int(config["episode_budget"])
    benchmarks = list(config["splits"]["validation"])
    probe = make_compilergym_env(benchmarks[0])
    try:
        names = action_names(probe)
    finally:
        probe.close()

    comparisons = []
    failures = []
    for seed in config["seeds"]:
        checkpoint = Path(args.ppo_root) / f"seed_{seed}" / "best_model.zip"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        model = PPO.load(str(checkpoint), device="cpu")
        for benchmark in benchmarks:
            expected = [
                row
                for row in saved
                if row["benchmark"] == benchmark
                and str(row["seed"]) == str(seed)
                and row["status"] == "ok"
            ]
            if len(expected) != 1:
                raise RuntimeError(
                    f"Expected one saved PPO row for {benchmark} seed {seed}."
                )
            env = make_compilergym_env(benchmark)
            try:
                _rows, references = evaluate_references(
                    env,
                    {
                        "run_id": config["run_id"],
                        "config_hash": "",
                        "benchmark": benchmark,
                        "split": "validation",
                    },
                    budget,
                )
            finally:
                env.close()
            row, _trace = evaluate_ppo(
                model,
                names,
                {
                    "run_id": config["run_id"],
                    "config_hash": "",
                    "benchmark": benchmark,
                    "split": "validation",
                },
                budget,
                seed,
                checkpoint,
                references,
            )
            match = (
                row["status"] == "ok"
                and int(row["final_ir_count"]) == int(expected[0]["final_ir_count"])
                and row["actions"] == expected[0]["actions"]
                and row["reward_definition"] == "IrInstructionCountOz"
            )
            comparisons.append(
                {
                    "benchmark": benchmark,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "saved_final_ir_count": int(expected[0]["final_ir_count"]),
                    "reloaded_final_ir_count": row["final_ir_count"],
                    "reward_definition": row["reward_definition"],
                    "match": match,
                }
            )
            print(
                f"{benchmark} seed {seed}: saved {expected[0]['final_ir_count']} "
                f"reloaded {row['final_ir_count']} match {match}",
                flush=True,
            )
            if not match:
                failures.append(comparisons[-1])

    report = {
        "programs": benchmarks,
        "seeds": list(config["seeds"]),
        "comparisons": comparisons,
        "passed": not failures,
    }
    write_json(ROOT / args.output, report)
    if failures:
        raise SystemExit(f"{len(failures)} reloaded checkpoints did not match.")
    print(f"Reloaded checkpoints matched {len(comparisons)} validation episodes.")


if __name__ == "__main__":
    main()

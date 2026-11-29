"""Train one shared PPO policy and keep the best validation checkpoint."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from environment import CompilerPassEnv
from ppo_agent import train_ppo
from records import canonical_hash, read_json, write_json
from training import ValidationCallback


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--manifest", default="configs/benchmark_manifest.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    config = read_json(args.config)
    manifest = read_json(args.manifest)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    timesteps = args.timesteps or int(config["ppo"]["total_timesteps"])
    ppo = config["ppo"]
    benchmarks = config["splits"]["train"]
    validation = config["splits"]["validation"]
    config_hash = canonical_hash({"config": config, "manifest": manifest})

    env = CompilerPassEnv(
        benchmarks,
        max_steps=int(config["episode_budget"]),
    )
    callback = ValidationCallback(
        benchmarks=validation,
        max_steps=int(config["episode_budget"]),
        eval_interval=int(ppo["eval_interval"]),
        best_path=output / "best_model",
        history_path=output / "validation_history.csv",
    )
    started = time.perf_counter()
    try:
        model = train_ppo(
            env,
            total_timesteps=timesteps,
            learning_rate=float(ppo["learning_rate"]),
            n_steps=int(ppo["n_steps"]),
            batch_size=int(ppo["batch_size"]),
            seed=args.seed,
            verbose=1,
            gamma=float(ppo["gamma"]),
            gae_lambda=float(ppo["gae_lambda"]),
            clip_range=float(ppo["clip_range"]),
            ent_coef=float(ppo["ent_coef"]),
            policy_kwargs={"net_arch": list(ppo["net_arch"])},
            device=ppo["device"],
            callback=callback,
        )
        model.save(str(output / "final_model"))
        metadata = {
            "seed": args.seed,
            "requested_timesteps": timesteps,
            "actual_timesteps": int(model.num_timesteps),
            "training_seconds": time.perf_counter() - started,
            "best_validation_reduction_pct": callback.best_score,
            "config_hash": config_hash,
            "reward_definition": config["reward_space"],
            "observation": config["observation"],
            "train_benchmarks": benchmarks,
            "validation_benchmarks": validation,
            "best_checkpoint": str(output / "best_model.zip"),
            "final_checkpoint": str(output / "final_model.zip"),
        }
        write_json(output / "metadata.json", metadata)
        print(json.dumps(metadata, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()

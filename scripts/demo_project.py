"""Present a saved PPO checkpoint on a fresh compiler session.

This script does not train and does not write into experiments/final.
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from records import read_json, read_table, write_json


def resolve_benchmark(config, name):
    """Match a frozen identifier or its short program name."""
    programs = [
        (split, benchmark)
        for split, benchmarks in config["splits"].items()
        for benchmark in benchmarks
    ]
    matches = [
        item
        for item in programs
        if item[1] == name or item[1].endswith("/" + name)
    ]
    if len(matches) != 1:
        known = ", ".join(benchmark for _, benchmark in programs)
        raise SystemExit(
            f"Benchmark {name!r} matched {len(matches)} frozen programs. "
            f"Use one of: {known}"
        )
    return matches[0]


def checkpoint_for_seed(seed):
    """Use the selected checkpoint recorded in that seed's metadata."""
    directory = ROOT / "experiments" / "final" / "ppo" / f"seed_{seed}"
    metadata_path = directory / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"Missing checkpoint metadata: {metadata_path}")
    metadata = read_json(metadata_path)
    recorded = Path(metadata.get("best_checkpoint", ""))
    checkpoint = recorded if recorded.is_file() else directory / "best_model.zip"
    if not checkpoint.is_file():
        raise SystemExit(f"Missing selected checkpoint: {checkpoint}")
    if metadata.get("reward_definition") != "IrInstructionCountOz":
        raise SystemExit(
            f"{metadata_path} reward is {metadata.get('reward_definition')!r}, "
            "not IrInstructionCountOz."
        )
    return checkpoint, metadata


def saved_ppo_row(benchmark, seed):
    path = ROOT / "experiments" / "final" / "ppo_episodes.csv"
    if not path.is_file():
        return None
    matches = [
        row
        for row in read_table(path)
        if row["benchmark"] == benchmark and str(row["seed"]) == str(seed) and row["status"] == "ok"
    ]
    if len(matches) != 1:
        return None
    return matches[0]


def print_table(rows):
    headers = ("Source", "Method", "Final count", "Reduction %", "Seconds")
    widths = [max(len(headers[index]), *(len(row[index]) for row in rows)) for index in range(5)]
    line = "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    print(line)
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(row[index].ljust(widths[index]) for index in range(5)))


def run_check(config_path):
    print("Running measurement and cache tests", flush=True)
    tests = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
        cwd=ROOT,
    )
    if tests.returncode != 0:
        raise SystemExit(tests.returncode)
    print("Running saved-checkpoint verification", flush=True)
    verification = subprocess.run(
        [sys.executable, "scripts/verify_checkpoints.py", "--config", str(config_path)],
        cwd=ROOT,
    )
    if verification.returncode != 0:
        raise SystemExit(verification.returncode)

    config = read_json(ROOT / config_path)
    manifest = read_json(ROOT / "configs" / "benchmark_manifest.json")
    manifest_names = {row["benchmark"] for row in manifest["programs"]}
    for split, benchmarks in config["splits"].items():
        for benchmark in benchmarks:
            if benchmark not in manifest_names:
                raise SystemExit(f"{benchmark} is in the config but not the manifest.")
            print(f"Manifest contains {split}: {benchmark}")

    for seed in config["seeds"]:
        checkpoint, metadata = checkpoint_for_seed(seed)
        print(
            f"Checkpoint seed {seed}: {checkpoint} "
            f"actual_timesteps={metadata['actual_timesteps']} "
            f"reward={metadata['reward_definition']}"
        )

    from environment import CompilerPassEnv

    for name in ("blowfish", "dfadd"):
        split, benchmark = resolve_benchmark(config, name)
        env = CompilerPassEnv([benchmark], max_steps=int(config["episode_budget"]))
        try:
            _observation, info = env.reset(seed=0, options={"benchmark": benchmark})
        finally:
            env.close()
        print(
            f"Loaded {split}: {benchmark} initial_ir_count={info['initial_ir_count']} "
            f"actions={env.action_space.n}"
        )
    print("Demonstration check passed.")


def run_demo(config, benchmark_name, seed, include_greedy):
    from stable_baselines3 import PPO

    from environment import CompilerPassEnv, CompilerSessionError, make_compilergym_env
    from evaluation import evaluate_greedy, evaluate_random, evaluate_references
    from metrics import reduction_pct

    split, benchmark = resolve_benchmark(config, benchmark_name)
    checkpoint, metadata = checkpoint_for_seed(seed)
    budget = int(config["episode_budget"])
    model = PPO.load(str(checkpoint), device="cpu")
    env = CompilerPassEnv([benchmark], max_steps=budget)
    print("Fresh compiler session. This rollout does not use the experiment cache.")
    print(f"Benchmark: {benchmark}")
    print(f"Split: {split}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Training seed: {seed}")
    print(f"Reward definition: {metadata['reward_definition']}")
    print(f"Observation size: {env.observation_space.shape[0]}")
    print(f"Action count: {env.action_space.n}")
    print("Inference: deterministic PPO. model.learn() is not called.")

    try:
        observation, info = env.reset(seed=0, options={"benchmark": benchmark})
        before_ir = env._env.ir
        initial = int(info["initial_ir_count"])
        print(f"Initial raw IR count: {initial}")
        terminated = False
        truncated = False
        step = 0
        cumulative_reward = 0.0
        previous = initial
        trace = []
        started = time.perf_counter()
        while not terminated and not truncated:
            action, _state = model.predict(observation, deterministic=True)
            action = int(action)
            try:
                observation, reward, terminated, truncated, info = env.step(action)
            except CompilerSessionError as exc:
                raise SystemExit(f"Compiler session aborted at step {step + 1}: {exc}")
            step += 1
            current = int(info["ir_count"])
            cumulative_reward += float(reward)
            reduction = reduction_pct(initial, current)
            remaining = 1.0 - (step / float(budget))
            name = env.action_names[action]
            print(
                f"step {step:2d}  {name}  count {previous} -> {current}  "
                f"reward {float(reward):.6f}  "
                f"cumulative reduction {reduction:.2f}%  "
                f"remaining budget {remaining:.2f}"
            )
            trace.append(
                {
                    "step": step,
                    "action": action,
                    "action_name": name,
                    "count_before": previous,
                    "count_after": current,
                    "reward": float(reward),
                    "cumulative_reward": cumulative_reward,
                    "cumulative_reduction_pct": reduction,
                    "remaining_budget": remaining,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
            previous = current
        elapsed = time.perf_counter() - started
        after_ir = env._env.ir
        final_count = previous
    finally:
        env.close()

    reduction = reduction_pct(initial, final_count)
    print(
        f"Final count: {final_count}  reduction: {reduction:.2f}%  "
        f"terminated: {terminated}  truncated: {truncated}  "
        f"optimization seconds: {elapsed:.3f}"
    )

    reference_env = make_compilergym_env(benchmark)
    try:
        reference_rows, references = evaluate_references(
            reference_env,
            {
                "run_id": "demo",
                "config_hash": "",
                "benchmark": benchmark,
                "split": split,
            },
            budget,
        )
    finally:
        reference_env.close()

    from environment import action_names

    random_env = make_compilergym_env(benchmark)
    try:
        names = action_names(random_env)
        random_row, _random_trace = evaluate_random(
            random_env,
            names,
            {
                "run_id": "demo",
                "config_hash": "",
                "benchmark": benchmark,
                "split": split,
            },
            budget,
            seed,
            references,
        )
    finally:
        random_env.close()

    greedy_row = None
    if include_greedy:
        print(
            "Starting a fresh sequential greedy search. "
            "It tries every pass from the current state and is not a cached result.",
            flush=True,
        )
        greedy_env = make_compilergym_env(benchmark)
        trial_env = make_compilergym_env(benchmark)
        try:
            greedy_row, greedy_trace = evaluate_greedy(
                greedy_env,
                trial_env,
                names,
                {
                    "run_id": "demo",
                    "config_hash": "",
                    "benchmark": benchmark,
                    "split": split,
                },
                budget,
                references,
            )
            print(
                f"Greedy finished: status {greedy_row['status']}  "
                f"final {greedy_row['final_ir_count']}  "
                f"reduction {greedy_row['reduction_pct']}%  "
                f"trials {greedy_row['candidate_trials']}  "
                f"seconds {greedy_row['optimization_seconds']}",
                flush=True,
            )
            for step_row in greedy_trace:
                print(
                    f"  greedy commit {step_row['step_index']}  "
                    f"{step_row['action_name']}  count {step_row['ir_count']}",
                    flush=True,
                )
        finally:
            greedy_env.close()
            trial_env.close()

    saved = saved_ppo_row(benchmark, seed)

    def cell(method, final, pct, seconds, source):
        return (
            source,
            method,
            "" if final in ("", None) else str(final),
            "" if pct in ("", None) else f"{float(pct):.2f}",
            "" if seconds in ("", None) else f"{float(seconds):.3f}",
        )

    rows = [
        cell("PPO", final_count, reduction, elapsed, "fresh session"),
        cell(
            "random",
            random_row["final_ir_count"],
            random_row["reduction_pct"],
            random_row["optimization_seconds"],
            "fresh session",
        ),
        cell("LLVM -O3", references["o3_count"], reference_rows[1]["reduction_pct"], "", "fresh reference"),
        cell("LLVM -Oz", references["oz_count"], reference_rows[2]["reduction_pct"], "", "fresh reference"),
    ]
    if greedy_row is not None:
        rows.append(
            cell(
                "sequential greedy",
                greedy_row["final_ir_count"],
                greedy_row["reduction_pct"],
                greedy_row["optimization_seconds"],
                "fresh session",
            )
        )
    if saved is not None:
        rows.append(
            cell(
                "PPO",
                saved["final_ir_count"],
                saved["reduction_pct"],
                saved["optimization_seconds"],
                "saved experiment row",
            )
        )
    print()
    print("Same-program comparison. Fresh rows were executed now. The saved row is from experiments/final.")
    print_table(rows)
    if saved is not None:
        same_count = int(saved["final_ir_count"]) == int(final_count)
        print(
            "Fresh PPO final count "
            + ("matches" if same_count else "does not match")
            + " the saved experiment row."
        )

    slug = benchmark.replace("/", "_")
    output = ROOT / "demonstrations" / f"{slug}_seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "before.ll").write_text(before_ir, encoding="utf-8")
    (output / "after.ll").write_text(after_ir, encoding="utf-8")
    with (output / "steps.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(trace[0].keys()))
        writer.writeheader()
        writer.writerows(trace)
    write_json(
        output / "summary.json",
        {
            "benchmark": benchmark,
            "split": split,
            "seed": seed,
            "checkpoint": str(checkpoint),
            "reward_definition": metadata["reward_definition"],
            "initial_ir_count": initial,
            "final_ir_count": final_count,
            "reduction_pct": reduction,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "optimization_seconds": elapsed,
            "fresh_random_final_ir_count": random_row["final_ir_count"],
            "fresh_o3_count": references["o3_count"],
            "fresh_oz_count": references["oz_count"],
            "saved_ppo_final_ir_count": None if saved is None else saved["final_ir_count"],
        },
    )
    print(f"Saved fresh trace and IR to {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Demonstrate a saved PPO checkpoint on a fresh compiler session."
    )
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--benchmark", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--include-greedy", action="store_true")
    args = parser.parse_args()
    if args.check == bool(args.benchmark):
        raise SystemExit("Use either --check or --benchmark, not both.")
    if args.check:
        run_check(args.config)
        return
    if args.seed is None:
        raise SystemExit("--benchmark requires --seed.")
    config = read_json(ROOT / args.config)
    if args.seed not in config["seeds"]:
        raise SystemExit(f"Seed {args.seed} is not one of {config['seeds']}.")
    run_demo(config, args.benchmark, args.seed, args.include_greedy)


if __name__ == "__main__":
    main()

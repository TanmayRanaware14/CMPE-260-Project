"""Run the frozen IR instruction-count study."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from records import canonical_hash, read_json, write_json


def run(command):
    print("+", " ".join(command), flush=True)
    subprocess.check_call(command, cwd=ROOT)


def stage_done(manifest, name, config_hash):
    stage = manifest["stages"].get(name, {})
    return stage.get("status") == "ok" and stage.get("config_hash") == config_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--manifest", default="configs/benchmark_manifest.json")
    parser.add_argument("--output", default="experiments/final")
    parser.add_argument("--skip-pilot", action="store_true")
    args = parser.parse_args()

    config = read_json(ROOT / args.config)
    manifest_payload = read_json(ROOT / args.manifest)
    config_hash = canonical_hash({"config": config, "manifest": manifest_payload})
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "environment.json").exists():
        import platform
        from importlib.metadata import version

        packages = [
            "compiler-gym",
            "gym",
            "gymnasium",
            "numpy",
            "stable-baselines3",
            "torch",
            "pandas",
            "matplotlib",
        ]
        write_json(
            output / "environment.json",
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "machine": platform.machine(),
                "packages": {name: version(name) for name in packages},
                "config_hash": config_hash,
            },
        )
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
    else:
        manifest = {"config_hash": config_hash, "stages": {}}
    manifest["config_hash"] = config_hash
    python = sys.executable

    def mark(name, status, **extra):
        manifest["stages"][name] = {"status": status, "config_hash": config_hash, **extra}
        write_json(manifest_path, manifest)

    if not stage_done(manifest, "preflight", config_hash):
        run([python, "tests/test_measurements.py"])
        mark("preflight", "ok")

    if not stage_done(manifest, "baselines", config_hash):
        run(
            [
                python,
                "scripts/evaluate_suite.py",
                "--config",
                args.config,
                "--manifest",
                args.manifest,
                "--output",
                args.output,
                "--tag",
                "baselines",
                "--methods",
                "references",
                "random",
                "sequential_greedy",
            ]
        )
        mark("baselines", "ok")

    ppo = config["ppo"]
    if not args.skip_pilot and not stage_done(manifest, "ppo_pilot", config_hash):
        pilot = ROOT / "experiments" / "ppo_pilot" / "seed_7"
        run(
            [
                python,
                "scripts/train_ppo.py",
                "--config",
                args.config,
                "--manifest",
                args.manifest,
                "--seed",
                "7",
                "--timesteps",
                str(ppo["pilot_timesteps"]),
                "--output",
                str(pilot),
            ]
        )
        metadata = read_json(pilot / "metadata.json")
        reloaded = subprocess.check_output(
            [
                python,
                "-c",
                (
                    "from stable_baselines3 import PPO; "
                    f"model = PPO.load(r'{pilot / 'best_model.zip'}', device='cpu'); "
                    "print(int(model.num_timesteps) if hasattr(model, 'num_timesteps') else 'loaded')"
                ),
            ],
            cwd=ROOT,
            text=True,
        ).strip()
        if not (pilot / "best_model.zip").is_file() or not (pilot / "final_model.zip").is_file():
            raise RuntimeError(f"Pilot did not save reloadable checkpoints: {reloaded}")
        mark("ppo_pilot", "ok", actual_timesteps=metadata["actual_timesteps"])

    for seed in config["seeds"]:
        name = f"ppo_seed_{seed}"
        if stage_done(manifest, name, config_hash):
            continue
        seed_dir = output / "ppo" / f"seed_{seed}"
        run(
            [
                python,
                "scripts/train_ppo.py",
                "--config",
                args.config,
                "--manifest",
                args.manifest,
                "--seed",
                str(seed),
                "--timesteps",
                str(ppo["total_timesteps"]),
                "--output",
                str(seed_dir),
            ]
        )
        metadata = read_json(seed_dir / "metadata.json")
        mark(name, "ok", actual_timesteps=metadata["actual_timesteps"])

    if not stage_done(manifest, "ppo_evaluation", config_hash):
        run(
            [
                python,
                "scripts/evaluate_suite.py",
                "--config",
                args.config,
                "--manifest",
                args.manifest,
                "--output",
                args.output,
                "--ppo-root",
                str(output / "ppo"),
                "--tag",
                "ppo",
                "--methods",
                "ppo",
            ]
        )
        mark("ppo_evaluation", "ok")

    if not stage_done(manifest, "analysis", config_hash):
        from evaluation import EPISODE_COLUMNS, STEP_COLUMNS
        from records import read_table, write_table

        episodes = read_table(output / "baselines_episodes.csv") + read_table(
            output / "ppo_episodes.csv"
        )
        steps = read_table(output / "baselines_steps.csv") + read_table(
            output / "ppo_steps.csv"
        )
        write_table(output / "episodes.csv", EPISODE_COLUMNS, episodes)
        write_table(output / "steps.csv", STEP_COLUMNS, steps)
        run(
            [
                python,
                "scripts/analyze_results.py",
                "--episodes",
                str(output / "episodes.csv"),
                "--steps",
                str(output / "steps.csv"),
                "--ppo-root",
                str(output / "ppo"),
                "--output",
                args.output,
                "--figures",
                "reports/figures",
            ]
        )
        mark("analysis", "ok")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

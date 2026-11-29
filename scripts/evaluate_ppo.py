"""Deprecated entry point from the parallel check-in.

The completed study loads experiments/final/ppo/seed_*/best_model.zip.
This file used to call CompilerGymWrapper and evaluate_ppo_on_benchmark,
which are not part of that study.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Deprecated. The completed IR-count study evaluates saved PPO "
            "checkpoints with scripts/evaluate_suite.py."
        )
    )
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--ppo-root", default="experiments/final/ppo")
    args, _unknown = parser.parse_known_args()
    print(
        "scripts/evaluate_ppo.py is deprecated and does not run a study.\n"
        "The measured PPO rows are already in experiments/final/ppo_episodes.csv.\n"
        "Reward definition for those rows: IrInstructionCountOz.\n"
        "Canonical command:\n"
        "  python scripts/evaluate_suite.py "
        f"--config {args.config} --methods ppo --tag ppo "
        f"--ppo-root {args.ppo_root}\n"
        "To reload the saved checkpoints without using the run cache:\n"
        "  python scripts/verify_checkpoints.py --config configs/final.json",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

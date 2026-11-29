"""Deprecated entry point from the parallel check-in.

The completed study does not use this script. Its old helpers
(run_greedy_sequence and a separate reward accounting path) are not the
implementation that produced experiments/final.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Deprecated. The completed IR-count study evaluates baselines "
            "with scripts/evaluate_suite.py."
        )
    )
    parser.add_argument("--config", default="configs/final.json")
    args, _unknown = parser.parse_known_args()
    print(
        "scripts/run_baselines.py is deprecated and does not run a study.\n"
        "The measured baselines are already in experiments/final/"
        "baselines_episodes.csv.\n"
        "Canonical command:\n"
        "  python scripts/evaluate_suite.py "
        f"--config {args.config} "
        "--methods references random sequential_greedy --tag baselines\n"
        "Or the full frozen run:\n"
        "  python scripts/run_experiments.py --config configs/final.json",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

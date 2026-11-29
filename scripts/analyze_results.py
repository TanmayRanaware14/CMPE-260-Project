"""Build summaries and figures from saved episode tables."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis import (
    failure_summary,
    pass_summary,
    ppo_seed_summaries,
    prefix_summaries,
    program_summaries,
    split_summaries,
)
from plotting import (
    plot_learning_curves,
    plot_pass_frequency,
    plot_ppo_seeds,
    plot_prefixes,
    plot_programs,
    plot_quality_cost,
    plot_split_methods,
)
from records import read_json, read_table, write_json, write_table


SUMMARY_COLUMNS = [
    "split",
    "benchmark",
    "method",
    "attempted_seeds",
    "successful_seeds",
    "failed",
    "mean_reduction_pct",
    "median_reduction_pct",
    "mean_improvement_vs_o3_pct",
    "mean_improvement_vs_oz_pct",
    "mean_final_ir_count",
    "oz_comparison",
    "mean_optimization_seconds",
]

SPLIT_COLUMNS = [
    "split",
    "method",
    "programs",
    "mean_reduction_pct",
    "median_reduction_pct",
    "mean_improvement_vs_o3_pct",
    "mean_improvement_vs_oz_pct",
    "wins_vs_oz",
    "ties_vs_oz",
    "losses_vs_oz",
    "mean_optimization_seconds",
    "failed_episodes",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", default="experiments/final/episodes.csv")
    parser.add_argument("--steps", default="experiments/final/steps.csv")
    parser.add_argument("--ppo-root", default="experiments/final/ppo")
    parser.add_argument("--output", default="experiments/final")
    parser.add_argument("--figures", default="reports/figures")
    return parser.parse_args()


def load_histories(ppo_root):
    histories = {}
    root = Path(ppo_root)
    if not root.exists():
        return histories
    for path in sorted(root.glob("seed_*/validation_history.csv")):
        seed = path.parent.name.replace("seed_", "")
        rows = []
        for row in read_table(path):
            rows.append(
                {
                    "timesteps": int(float(row["timesteps"])),
                    "mean_reduction_pct": float(row["mean_reduction_pct"]),
                }
            )
        histories[seed] = rows
    return histories


def main():
    args = parse_args()
    episodes = read_table(args.episodes)
    steps = read_table(args.steps)
    output = Path(args.output)
    figures = Path(args.figures)
    programs = program_summaries(episodes)
    splits = split_summaries(programs)
    seeds = ppo_seed_summaries(episodes)
    prefixes = prefix_summaries(episodes, steps)
    passes = pass_summary(steps, episodes)
    failures = failure_summary(episodes)

    write_table(output / "program_summary.csv", SUMMARY_COLUMNS, programs)
    write_table(output / "split_summary.csv", SPLIT_COLUMNS, splits)
    write_table(
        output / "ppo_seed_summary.csv",
        ["split", "seed", "programs", "mean_reduction_pct", "median_reduction_pct"],
        seeds,
    )
    write_table(
        output / "prefix_summary.csv",
        ["split", "benchmark", "method", "seed", "prefix_budget", "ir_count", "reduction_pct"],
        prefixes,
    )
    write_json(output / "pass_summary.json", passes)
    write_json(output / "failure_summary.json", failures)

    histories = load_histories(args.ppo_root)
    if histories:
        plot_learning_curves(histories, figures / "validation_learning_curves.png")
    plot_split_methods(splits, figures / "reduction_by_split.png")
    for split in sorted({row["split"] for row in programs}):
        plot_programs(programs, figures / f"programs_{split}.png", split)
    if seeds:
        plot_ppo_seeds(seeds, figures / "ppo_seed_variation.png")
    plot_prefixes(prefixes, figures / "prefix_budgets.png")
    plot_quality_cost(programs, figures / "quality_versus_time.png")
    if passes["ranking"]:
        plot_pass_frequency(passes, figures / "ppo_pass_frequency.png")
    print(f"Wrote summaries to {output} and figures to {figures}")


if __name__ == "__main__":
    main()

"""Figures for the final instruction-count study."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = [
    "original",
    "random",
    "sequential_greedy",
    "ppo",
    "llvm_O3",
    "llvm_Oz",
]
METHOD_LABELS = {
    "original": "Original",
    "random": "Random",
    "sequential_greedy": "Greedy",
    "ppo": "PPO",
    "llvm_O3": "LLVM -O3",
    "llvm_Oz": "LLVM -Oz",
}
SPLIT_LABELS = {
    "train": "Train",
    "validation": "Validation",
    "test": "cBench test",
    "cross_family_test": "CHStone test",
}


def _save(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_learning_curves(histories, path):
    """Validation mean reduction against actual training timesteps."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for seed, rows in sorted(histories.items()):
        timesteps = [row["timesteps"] for row in rows]
        values = [row["mean_reduction_pct"] for row in rows]
        axis.plot(timesteps, values, marker="o", label=f"Seed {seed}")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Environment steps")
    axis.set_ylabel("Validation mean IR reduction (%)")
    axis.set_title("Validation learning curves")
    axis.legend(loc="lower right")
    _save(figure, path)


def plot_split_methods(split_rows, path):
    figure, axis = plt.subplots(figsize=(9, 4.8))
    splits = []
    for row in split_rows:
        if row["split"] not in splits:
            splits.append(row["split"])
    methods = [method for method in METHOD_ORDER if method != "original"]
    x = np.arange(len(splits))
    width = 0.15
    for index, method in enumerate(methods):
        values = []
        for split in splits:
            match = [
                row["mean_reduction_pct"]
                for row in split_rows
                if row["split"] == split and row["method"] == method
            ]
            values.append(match[0] if match and match[0] is not None else np.nan)
        axis.bar(x + (index - len(methods) / 2) * width, values, width, label=METHOD_LABELS[method])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels([SPLIT_LABELS.get(split, split) for split in splits])
    axis.set_ylabel("Mean IR instruction-count reduction (%)")
    axis.set_title("Equal-program mean reduction by split")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.16), ncol=5, frameon=False)
    _save(figure, path)


def plot_programs(program_rows, path, split):
    rows = [row for row in program_rows if row["split"] == split]
    benchmarks = []
    for row in rows:
        if row["benchmark"] not in benchmarks:
            benchmarks.append(row["benchmark"])
    methods = [method for method in METHOD_ORDER if method != "original"]
    figure, axis = plt.subplots(figsize=(max(8, len(benchmarks) * 1.3), 4.8))
    x = np.arange(len(benchmarks))
    width = 0.15
    for index, method in enumerate(methods):
        values = []
        for benchmark in benchmarks:
            match = [
                row["mean_reduction_pct"]
                for row in rows
                if row["benchmark"] == benchmark and row["method"] == method
            ]
            values.append(match[0] if match and match[0] is not None else np.nan)
        axis.bar(
            x + (index - len(methods) / 2) * width,
            values,
            width,
            label=METHOD_LABELS[method],
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels([name.split("/")[-1] for name in benchmarks], rotation=30, ha="right")
    axis.set_ylabel("Mean IR reduction (%)")
    axis.set_title(f"{SPLIT_LABELS.get(split, split)} programs")
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    _save(figure, path)


def plot_ppo_seeds(seed_rows, path):
    figure, axis = plt.subplots(figsize=(8, 4.5))
    splits = []
    for row in seed_rows:
        if row["split"] not in splits:
            splits.append(row["split"])
    preferred = ["train", "validation", "test", "cross_family_test"]
    splits = [split for split in preferred if split in splits] + [
        split for split in splits if split not in preferred
    ]
    seeds = sorted({str(row["seed"]) for row in seed_rows})
    x = np.arange(len(splits))
    width = 0.2
    for index, seed in enumerate(seeds):
        values = []
        for split in splits:
            match = [
                row["mean_reduction_pct"]
                for row in seed_rows
                if row["split"] == split and str(row["seed"]) == seed
            ]
            values.append(match[0] if match and match[0] is not None else np.nan)
        axis.bar(x + (index - len(seeds) / 2) * width, values, width, label=f"Seed {seed}")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels([SPLIT_LABELS.get(split, split) for split in splits])
    axis.set_ylabel("Mean IR reduction (%)")
    axis.set_title("PPO training-seed variation")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)
    _save(figure, path)


def _equal_program_prefix(prefix_rows, split, method, budget):
    by_program = {}
    for row in prefix_rows:
        if row["split"] != split or row["method"] != method:
            continue
        if int(row["prefix_budget"]) != budget or row["reduction_pct"] in ("", None):
            continue
        by_program.setdefault(row["benchmark"], []).append(float(row["reduction_pct"]))
    program_means = [sum(values) / len(values) for values in by_program.values() if values]
    if not program_means:
        return np.nan
    return sum(program_means) / len(program_means)


def plot_prefixes(prefix_rows, path):
    """Prefixes of the same 20-pass runs, averaged equally across test programs."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    methods = ["random", "sequential_greedy", "ppo"]
    budgets = [5, 10, 20]
    x = np.arange(len(budgets))
    width = 0.2
    for index, method in enumerate(methods):
        values = [
            _equal_program_prefix(prefix_rows, "test", method, budget) for budget in budgets
        ]
        axis.bar(x + (index - 1) * width, values, width, label=METHOD_LABELS[method])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels([f"{budget} passes" for budget in budgets])
    axis.set_ylabel("Equal-program mean IR reduction (%)")
    axis.set_title("Within-cBench test prefixes of the 20-pass runs")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    _save(figure, path)


def plot_quality_cost(program_rows, path):
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for method in ["random", "sequential_greedy", "ppo"]:
        rows = [
            row for row in program_rows
            if row["method"] == method and row["mean_optimization_seconds"] not in (None, "")
        ]
        axis.scatter(
            [row["mean_optimization_seconds"] for row in rows],
            [row["mean_reduction_pct"] for row in rows],
            label=METHOD_LABELS[method],
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Mean optimization time (seconds)")
    axis.set_ylabel("Mean IR reduction (%)")
    axis.set_title("Instruction-count change versus compiler work")
    axis.legend()
    _save(figure, path)


def plot_pass_frequency(pass_report, path, limit=12):
    ranking = pass_report["ranking"][:limit]
    figure, axis = plt.subplots(figsize=(8, 5))
    names = [row["action_name"] for row in ranking][::-1]
    counts = [row["count"] for row in ranking][::-1]
    axis.barh(names, counts)
    axis.set_xlabel("Committed selections across PPO seeds and programs")
    axis.set_title(
        "Most selected PPO passes "
        f"(repeats={pass_report['repeated_actions']}, "
        f"count-neutral={pass_report['count_neutral_actions']})"
    )
    _save(figure, path)

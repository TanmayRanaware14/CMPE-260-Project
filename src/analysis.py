"""Summaries of the final instruction-count experiment."""

import json
from collections import defaultdict

from metrics import comparison_label, reduction_pct


STOCHASTIC_METHODS = {"random", "ppo"}
DETERMINISTIC_METHODS = {"original", "llvm_O3", "llvm_Oz", "sequential_greedy"}


def _number(value):
    if value is None or value == "":
        return None
    return float(value)


def _mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _median(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


def program_summaries(episodes):
    """Average successful seeds within each program, then keep one row."""
    groups = defaultdict(list)
    for row in episodes:
        groups[(row["split"], row["benchmark"], row["method"])].append(row)

    summaries = []
    for (split, benchmark, method), rows in groups.items():
        successful = [row for row in rows if row["status"] == "ok"]
        failed = len(rows) - len(successful)
        reductions = [_number(row["reduction_pct"]) for row in successful]
        versus_o3 = [_number(row["improvement_vs_o3_pct"]) for row in successful]
        versus_oz = [_number(row["improvement_vs_oz_pct"]) for row in successful]
        finals = [_number(row["final_ir_count"]) for row in successful]
        seconds = [_number(row["optimization_seconds"]) for row in successful]
        oz_count = _number(successful[0]["oz_count"]) if successful else None
        mean_final = _mean(finals)
        summaries.append(
            {
                "split": split,
                "benchmark": benchmark,
                "method": method,
                "attempted_seeds": len(rows) if method in STOCHASTIC_METHODS else "",
                "successful_seeds": len(successful) if method in STOCHASTIC_METHODS else 1 if successful else 0,
                "failed": failed,
                "mean_reduction_pct": _mean(reductions),
                "median_reduction_pct": _median(reductions),
                "mean_improvement_vs_o3_pct": _mean(versus_o3),
                "mean_improvement_vs_oz_pct": _mean(versus_oz),
                "mean_final_ir_count": mean_final,
                "oz_comparison": comparison_label(mean_final, oz_count),
                "mean_optimization_seconds": _mean(seconds),
            }
        )
    return summaries


def split_summaries(program_rows):
    """Average programs equally inside each split and method."""
    groups = defaultdict(list)
    for row in program_rows:
        if row["failed"] and row["mean_reduction_pct"] is None:
            continue
        groups[(row["split"], row["method"])].append(row)

    summaries = []
    for (split, method), rows in groups.items():
        summaries.append(
            {
                "split": split,
                "method": method,
                "programs": len(rows),
                "mean_reduction_pct": _mean(
                    [row["mean_reduction_pct"] for row in rows]
                ),
                "median_reduction_pct": _median(
                    [row["mean_reduction_pct"] for row in rows]
                ),
                "mean_improvement_vs_o3_pct": _mean(
                    [row["mean_improvement_vs_o3_pct"] for row in rows]
                ),
                "mean_improvement_vs_oz_pct": _mean(
                    [row["mean_improvement_vs_oz_pct"] for row in rows]
                ),
                "wins_vs_oz": sum(row["oz_comparison"] == "win" for row in rows),
                "ties_vs_oz": sum(row["oz_comparison"] == "tie" for row in rows),
                "losses_vs_oz": sum(row["oz_comparison"] == "loss" for row in rows),
                "mean_optimization_seconds": _mean(
                    [row["mean_optimization_seconds"] for row in rows]
                ),
                "failed_episodes": sum(int(row["failed"]) for row in rows),
            }
        )
    return summaries


def ppo_seed_summaries(episodes):
    """Split score for each PPO training seed, averaging programs equally."""
    groups = defaultdict(list)
    for row in episodes:
        if row["method"] != "ppo" or row["status"] != "ok":
            continue
        groups[(row["split"], str(row["seed"]))].append(row)

    summaries = []
    for (split, seed), rows in sorted(groups.items()):
        by_program = defaultdict(list)
        for row in rows:
            by_program[row["benchmark"]].append(_number(row["reduction_pct"]))
        program_means = [_mean(values) for values in by_program.values()]
        summaries.append(
            {
                "split": split,
                "seed": seed,
                "programs": len(program_means),
                "mean_reduction_pct": _mean(program_means),
                "median_reduction_pct": _median(program_means),
            }
        )
    return summaries


def prefix_summaries(episodes, steps, budgets=(5, 10, 20)):
    """Instruction count after a prefix of a policy trained for the full budget."""
    step_groups = defaultdict(list)
    for step in steps:
        step_groups[
            (step["split"], step["benchmark"], step["method"], str(step["seed"]))
        ].append(step)

    records = []
    for episode in episodes:
        if episode["status"] != "ok" or episode["method"] in {"original", "llvm_O3", "llvm_Oz"}:
            continue
        key = (
            episode["split"],
            episode["benchmark"],
            episode["method"],
            str(episode["seed"]),
        )
        episode_steps = step_groups.get(key, [])
        initial = _number(episode["initial_ir_count"])
        for budget in budgets:
            chosen = [
                step for step in episode_steps
                if int(step["step_index"]) <= budget and step["ir_count"] != ""
            ]
            if chosen:
                count = int(float(max(chosen, key=lambda step: int(step["step_index"]))["ir_count"]))
            elif episode["final_ir_count"] != "":
                count = int(float(episode["final_ir_count"]))
            else:
                count = None
            records.append(
                {
                    "split": episode["split"],
                    "benchmark": episode["benchmark"],
                    "method": episode["method"],
                    "seed": episode["seed"],
                    "prefix_budget": budget,
                    "ir_count": count if count is not None else "",
                    "reduction_pct": reduction_pct(initial, count),
                }
            )
    return records


def pass_summary(steps, episodes):
    """Frequencies for PPO actions, repeats, and count-neutral passes."""
    ok_keys = {
        (row["benchmark"], str(row["seed"]))
        for row in episodes
        if row["method"] == "ppo" and row["status"] == "ok"
    }
    counts = defaultdict(int)
    repeats = 0
    neutral = 0
    total = 0
    previous = {}
    previous_count = {}
    ordered = sorted(
        [step for step in steps if step["method"] == "ppo"],
        key=lambda step: (
            step["benchmark"],
            str(step["seed"]),
            int(step["step_index"]),
        ),
    )
    for step in ordered:
        key = (step["benchmark"], str(step["seed"]))
        if key not in ok_keys:
            continue
        total += 1
        counts[step["action_name"]] += 1
        if previous.get(key) == step["action"]:
            repeats += 1
        if (
            key in previous_count
            and step["ir_count"] != ""
            and int(float(step["ir_count"])) == int(previous_count[key])
        ):
            neutral += 1
        previous[key] = step["action"]
        if step["ir_count"] != "":
            previous_count[key] = int(float(step["ir_count"]))
    ranking = [
        {"action_name": name, "count": count, "share": count / total if total else 0}
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    return {
        "committed_actions": total,
        "repeated_actions": repeats,
        "count_neutral_actions": neutral,
        "ranking": ranking,
    }


def failure_summary(episodes):
    groups = defaultdict(lambda: {"attempted": 0, "failed": 0})
    for row in episodes:
        key = (row["split"], row["method"])
        groups[key]["attempted"] += 1
        if row["status"] != "ok":
            groups[key]["failed"] += 1
    return [
        {
            "split": split,
            "method": method,
            "attempted": values["attempted"],
            "failed": values["failed"],
            "failure_rate": values["failed"] / values["attempted"] if values["attempted"] else None,
        }
        for (split, method), values in sorted(groups.items())
    ]


def dump_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

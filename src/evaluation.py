"""Evaluate original, reference, baseline, and PPO episodes."""

import json
import time

import numpy as np

from baselines import run_random_episode, run_sequential_greedy
from environment import (
    CompilerPassEnv,
    CompilerSessionError,
    ir_instruction_count,
    make_compilergym_env,
    reset_compat,
)
from metrics import improvement_vs_reference_pct, reduction_pct


EPISODE_COLUMNS = [
    "run_id",
    "config_hash",
    "benchmark",
    "split",
    "method",
    "seed",
    "episode_budget",
    "initial_ir_count",
    "final_ir_count",
    "o0_count",
    "o3_count",
    "oz_count",
    "oz_denominator_clamped",
    "reduction_pct",
    "improvement_vs_o3_pct",
    "improvement_vs_oz_pct",
    "total_reward",
    "reward_definition",
    "steps_taken",
    "candidate_trials",
    "failed_trials",
    "replay_applications",
    "commit_applications",
    "optimization_seconds",
    "reference_seconds",
    "status",
    "error",
    "actions",
    "action_names",
    "checkpoint",
    "search_mode",
]

STEP_COLUMNS = [
    "run_id",
    "benchmark",
    "split",
    "method",
    "seed",
    "step_index",
    "action",
    "action_name",
    "ir_count",
    "reward",
    "cumulative_reward",
]


def blank_episode(**identity):
    row = {column: "" for column in EPISODE_COLUMNS}
    row.update(identity)
    row["reward_definition"] = "IrInstructionCountOz"
    row["status"] = "error"
    return row


def _scalar(env, name):
    value = np.asarray(env.observation[name]).reshape(-1)
    if value.size != 1 or not np.isfinite(value[0]):
        raise RuntimeError(f"{name} did not return one finite value.")
    return int(value[0])


def read_references(env):
    """Read raw counts. O3 and Oz come from CompilerGym reference observations."""
    started = time.perf_counter()
    initial = ir_instruction_count(env)
    o0 = _scalar(env, "IrInstructionCountO0")
    o3 = _scalar(env, "IrInstructionCountO3")
    oz = _scalar(env, "IrInstructionCountOz")
    return {
        "initial_ir_count": initial,
        "o0_count": o0,
        "o3_count": o3,
        "oz_count": oz,
        "oz_denominator_clamped": bool((o0 - oz) <= 0),
        "reference_seconds": time.perf_counter() - started,
    }


def _finish_counts(row, final_count):
    row["final_ir_count"] = final_count
    row["reduction_pct"] = reduction_pct(row["initial_ir_count"], final_count)
    row["improvement_vs_o3_pct"] = improvement_vs_reference_pct(
        row["o3_count"], final_count
    )
    row["improvement_vs_oz_pct"] = improvement_vs_reference_pct(
        row["oz_count"], final_count
    )


def _clear_outcome(row):
    row["final_ir_count"] = ""
    row["reduction_pct"] = ""
    row["improvement_vs_o3_pct"] = ""
    row["improvement_vs_oz_pct"] = ""
    row["total_reward"] = ""


def _step_rows(identity, names, actions, rewards, counts):
    rows = []
    cumulative = 0.0
    for index, action in enumerate(actions, start=1):
        reward = float(rewards[index - 1])
        cumulative += reward
        rows.append(
            {
                "run_id": identity["run_id"],
                "benchmark": identity["benchmark"],
                "split": identity["split"],
                "method": identity["method"],
                "seed": identity.get("seed", ""),
                "step_index": index,
                "action": int(action),
                "action_name": names[int(action)],
                "ir_count": counts[index],
                "reward": reward,
                "cumulative_reward": cumulative,
            }
        )
    return rows


def evaluate_references(env, identity, budget):
    reset_compat(env)
    references = read_references(env)
    rows = []
    for method, final_key in (
        ("original", "initial_ir_count"),
        ("llvm_O3", "o3_count"),
        ("llvm_Oz", "oz_count"),
    ):
        row = blank_episode(**identity, method=method, episode_budget=budget)
        row.update(references)
        row["reference_seconds"] = f"{references['reference_seconds']:.6f}"
        row["search_mode"] = "reference_observation"
        row["actions"] = "[]"
        row["action_names"] = "[]"
        row["steps_taken"] = 0 if method == "original" else ""
        _finish_counts(row, references[final_key])
        row["total_reward"] = ""
        row["status"] = "ok"
        row["error"] = ""
        rows.append(row)
    return rows, references


def evaluate_random(env, names, identity, budget, seed, references):
    row = blank_episode(
        **identity, method="random", seed=seed, episode_budget=budget
    )
    row.update(references)
    started = time.perf_counter()
    try:
        result = run_random_episode(env, max_steps=budget, seed=seed)
        row["optimization_seconds"] = f"{time.perf_counter() - started:.6f}"
        row["actions"] = json.dumps(result["actions"])
        row["action_names"] = json.dumps(
            [names[action] for action in result["actions"]]
        )
        row["steps_taken"] = result["steps"]
        row["candidate_trials"] = result["steps"]
        row["failed_trials"] = 0 if not result.get("error") else ""
        row["commit_applications"] = result["steps"]
        row["replay_applications"] = 0
        row["search_mode"] = "random"
        if result.get("error"):
            row["status"] = "aborted"
            row["error"] = result["error"]
            _clear_outcome(row)
            return row, []
        final_count = ir_instruction_count(env)
        reset_compat(env)
        restored = ir_instruction_count(env)
        if restored != references["initial_ir_count"]:
            raise RuntimeError(
                "Random rollout initial count changed across reset: "
                f"{references['initial_ir_count']} vs {restored}"
            )
        reward_sum = float(sum(result["rewards"]))
        if abs(reward_sum - float(result["total_reward"])) > 1e-6:
            raise RuntimeError(
                "Random cumulative reward does not match per-step rewards."
            )
        if result["steps"] != len(result["actions"]) or result["steps"] > budget:
            raise RuntimeError("Random action list does not match the step count.")
        _finish_counts(row, final_count)
        row["total_reward"] = f"{result['total_reward']:.10f}"
        row["status"] = "ok"
        row["error"] = ""
        return row, _step_rows(
            row, names, result["actions"], result["rewards"], result["counts"]
        )
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        _clear_outcome(row)
        if row["optimization_seconds"] == "":
            row["optimization_seconds"] = f"{time.perf_counter() - started:.6f}"
        return row, []


def evaluate_greedy(env, trial_env, names, identity, budget, references):
    row = blank_episode(
        **identity, method="sequential_greedy", episode_budget=budget
    )
    row.update(references)
    started = time.perf_counter()
    try:
        result = run_sequential_greedy(env, max_steps=budget, trial_env=trial_env)
        row["optimization_seconds"] = f"{time.perf_counter() - started:.6f}"
        row["actions"] = json.dumps(result["actions"])
        row["action_names"] = json.dumps(
            [names[action] for action in result["actions"]]
        )
        row["steps_taken"] = result["steps"]
        row["candidate_trials"] = result["trials"]
        row["failed_trials"] = result["failed_trials"]
        row["replay_applications"] = result["replay_applications"]
        row["commit_applications"] = result["commit_applications"]
        row["search_mode"] = result["search_mode"] or ""
        if result.get("error"):
            row["status"] = "aborted"
            row["error"] = result["error"]
            _clear_outcome(row)
            return row, []
        if result["initial_count"] != references["initial_ir_count"]:
            raise RuntimeError(
                "Greedy started from a different instruction count: "
                f"{result['initial_count']} vs {references['initial_ir_count']}"
            )
        _finish_counts(row, result["final_count"])
        row["total_reward"] = f"{result['total_reward']:.10f}"
        row["status"] = "ok"
        row["error"] = ""
        return row, _step_rows(
            row, names, result["actions"], result["rewards"], result["counts"]
        )
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        _clear_outcome(row)
        if row["optimization_seconds"] == "":
            row["optimization_seconds"] = f"{time.perf_counter() - started:.6f}"
        return row, []


def evaluate_ppo(model, names, identity, budget, seed, checkpoint, references):
    """Roll out a saved policy deterministically on one benchmark."""
    row = blank_episode(**identity, method="ppo", seed=seed, episode_budget=budget)
    row.update(references)
    row["checkpoint"] = str(checkpoint)
    env = CompilerPassEnv([identity["benchmark"]], max_steps=budget)
    started = time.perf_counter()
    actions = []
    rewards = []
    counts = [references["initial_ir_count"]]
    try:
        observation, info = env.reset(
            seed=0, options={"benchmark": identity["benchmark"]}
        )
        if int(info["initial_ir_count"]) != int(references["initial_ir_count"]):
            raise RuntimeError(
                "PPO environment started from a different program state: "
                f"{info['initial_ir_count']} vs {references['initial_ir_count']}"
            )
        terminated = False
        truncated = False
        while not terminated and not truncated:
            action, _state = model.predict(observation, deterministic=True)
            action = int(action)
            try:
                observation, reward, terminated, truncated, info = env.step(action)
            except CompilerSessionError as exc:
                row["optimization_seconds"] = f"{time.perf_counter() - started:.6f}"
                row["status"] = "aborted"
                row["error"] = str(exc)
                row["actions"] = json.dumps(actions)
                row["steps_taken"] = len(actions)
                _clear_outcome(row)
                return row, []
            actions.append(action)
            rewards.append(float(reward))
            counts.append(int(info["ir_count"]))
            if truncated:
                raise RuntimeError("PPO evaluation was truncated before the budget.")
        row["optimization_seconds"] = f"{time.perf_counter() - started:.6f}"
        if len(actions) > budget:
            raise RuntimeError(f"PPO committed {len(actions)} passes, above {budget}.")
        row["actions"] = json.dumps(actions)
        row["action_names"] = json.dumps([names[action] for action in actions])
        row["steps_taken"] = len(actions)
        row["candidate_trials"] = len(actions)
        row["failed_trials"] = 0
        row["commit_applications"] = len(actions)
        row["replay_applications"] = 0
        row["search_mode"] = "deterministic_ppo"
        _finish_counts(row, counts[-1])
        row["total_reward"] = f"{float(sum(rewards)):.10f}"
        row["status"] = "ok"
        row["error"] = ""
        return row, _step_rows(row, names, actions, rewards, counts)
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        _clear_outcome(row)
        if row["optimization_seconds"] == "":
            row["optimization_seconds"] = f"{time.perf_counter() - started:.6f}"
        return row, []
    finally:
        env.close()

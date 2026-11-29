"""Validation checkpointing for multi-program PPO."""

import csv
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from environment import CompilerPassEnv, CompilerSessionError
from metrics import reduction_pct


class ValidationCallback(BaseCallback):
    """Score the current policy on validation programs and keep the best one.

    The score is the mean raw instruction-count reduction. Test programs are
    not read here. A compiler abort fails the training run instead of being
    stored as a zero-reward success.
    """

    def __init__(self, benchmarks, max_steps, eval_interval, best_path, history_path):
        super().__init__()
        self.benchmarks = list(benchmarks)
        self.max_steps = max_steps
        self.eval_interval = eval_interval
        self.best_path = Path(best_path)
        self.history_path = Path(history_path)
        self.best_score = float("-inf")
        self.history = []
        self.envs = {
            benchmark: CompilerPassEnv([benchmark], max_steps=max_steps)
            for benchmark in self.benchmarks
        }
        self.best_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)

    def _on_step(self):
        if self.num_timesteps % self.eval_interval != 0:
            return True
        self._evaluate()
        return True

    def _on_training_end(self):
        if not self.history or self.history[-1]["timesteps"] != self.num_timesteps:
            self._evaluate()
        for env in self.envs.values():
            env.close()

    def _evaluate(self):
        reductions = []
        details = {}
        for benchmark, env in self.envs.items():
            observation, info = env.reset(seed=0)
            initial = int(info["initial_ir_count"])
            terminated = False
            truncated = False
            final_count = initial
            try:
                while not terminated and not truncated:
                    action, _state = self.model.predict(observation, deterministic=True)
                    observation, _reward, terminated, truncated, info = env.step(int(action))
                    final_count = int(info["ir_count"])
            except CompilerSessionError as exc:
                raise CompilerSessionError(
                    f"Validation aborted on {benchmark} at "
                    f"{self.num_timesteps} steps: {exc}"
                ) from exc
            reduction = reduction_pct(initial, final_count)
            reductions.append(reduction)
            details[benchmark] = reduction
        score = sum(reductions) / len(reductions)
        row = {
            "timesteps": int(self.num_timesteps),
            "mean_reduction_pct": score,
        }
        row.update(details)
        self.history.append(row)
        self._write_history()
        if score > self.best_score:
            self.best_score = score
            self.model.save(str(self.best_path))
        return score

    def _write_history(self):
        fieldnames = ["timesteps", "mean_reduction_pct", *self.benchmarks]
        with self.history_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.history:
                writer.writerow(
                    {
                        key: (
                            f"{row[key]:.6f}"
                            if isinstance(row[key], float)
                            else row[key]
                        )
                        for key in fieldnames
                    }
                )

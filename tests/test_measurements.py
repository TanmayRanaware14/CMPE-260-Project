"""Measurement tests for the pass-ordering study."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis import program_summaries
from baselines import run_random_episode, run_sequential_greedy
from environment import (
    CompilerPassEnv,
    ir_instruction_count,
    make_compilergym_env,
    reset_compat,
)
from metrics import reduction_pct
from records import read_json


CONFIG = read_json(ROOT / "configs" / "final.json")


class MeasurementTests(unittest.TestCase):
    def test_observation_shape_and_horizon(self):
        env = CompilerPassEnv(["cbench-v1/qsort"], max_steps=20)
        try:
            observation, info = env.reset(seed=1)
            self.assertEqual(observation.shape, (58,))
            self.assertEqual(observation.dtype.name, "float32")
            self.assertAlmostEqual(float(observation[-1]), 1.0)
            self.assertAlmostEqual(float(observation[-2]), 1.0)
            terminated = False
            for step in range(20):
                observation, reward, terminated, truncated, info = env.step(0)
                self.assertIsInstance(reward, float)
                self.assertFalse(truncated)
                self.assertAlmostEqual(
                    float(observation[-1]), 1.0 - (step + 1) / 20.0, places=5
                )
            self.assertTrue(terminated)
            self.assertEqual(info["ir_count"], ir_instruction_count(env._env))
        finally:
            env.close()

    def test_training_samples_only_training_programs(self):
        expected = set(CONFIG["splits"]["train"])
        env = CompilerPassEnv(sorted(expected), max_steps=20)
        try:
            seen = set()
            observation, info = env.reset(seed=7)
            seen.add(info["configured_benchmark"])
            for _ in range(24):
                terminated = False
                while not terminated:
                    observation, reward, terminated, truncated, info = env.step(0)
                observation, info = env.reset()
                seen.add(info["configured_benchmark"])
            self.assertTrue(seen <= expected)
            self.assertGreater(len(seen), 1)
        finally:
            env.close()

    def test_historical_qsort_seed_7(self):
        env = make_compilergym_env("cbench-v1/qsort")
        try:
            result = run_random_episode(env, max_steps=20, seed=7)
            final_count = result["counts"][-1]
            initial_count = result["counts"][0]
            self.assertIsNone(result["error"])
            self.assertEqual(initial_count, 638)
            self.assertEqual(final_count, 760)
            self.assertEqual(result["steps"], 20)
            self.assertEqual(len(result["actions"]), 20)
            self.assertEqual(len(result["rewards"]), 20)
            self.assertAlmostEqual(
                sum(result["rewards"]), result["total_reward"], places=6
            )
            self.assertAlmostEqual(
                reduction_pct(initial_count, final_count), -19.122257, places=4
            )
        finally:
            env.close()

    def test_reward_matches_oz_normalization(self):
        env = make_compilergym_env("cbench-v1/qsort")
        try:
            reset_compat(env)
            initial = ir_instruction_count(env)
            o0 = int(env.observation["IrInstructionCountO0"])
            oz = int(env.observation["IrInstructionCountOz"])
            result = run_random_episode(env, max_steps=20, seed=7)
            final_count = result["counts"][-1]
            expected = (o0 - final_count) / max(o0 - oz, 1)
            self.assertEqual(initial, o0)
            self.assertGreater(o0 - oz, 0)
            self.assertAlmostEqual(result["total_reward"], expected, places=5)
        finally:
            env.close()

    def test_greedy_is_deterministic_and_keeps_state(self):
        env = make_compilergym_env("cbench-v1/qsort")
        trial = make_compilergym_env("cbench-v1/qsort")
        try:
            first = run_sequential_greedy(env, max_steps=1, trial_env=trial)
            second = run_sequential_greedy(env, max_steps=1, trial_env=trial)
            self.assertIsNone(first["error"])
            self.assertEqual(first["actions"], second["actions"])
            self.assertEqual(first["final_count"], second["final_count"])
            self.assertLess(first["final_count"], first["initial_count"])
            self.assertGreater(first["trials"], 1)
        finally:
            env.close()
            trial.close()

    def test_failed_measurement_is_not_zero(self):
        rows = [
            {
                "split": "train",
                "benchmark": "cbench-v1/qsort",
                "method": "ppo",
                "status": "ok",
                "seed": "7",
                "reduction_pct": "10",
                "improvement_vs_o3_pct": "1",
                "improvement_vs_oz_pct": "1",
                "final_ir_count": "90",
                "oz_count": "80",
                "optimization_seconds": "1",
            },
            {
                "split": "train",
                "benchmark": "cbench-v1/qsort",
                "method": "ppo",
                "status": "aborted",
                "seed": "17",
                "reduction_pct": "",
                "improvement_vs_o3_pct": "",
                "improvement_vs_oz_pct": "",
                "final_ir_count": "",
                "oz_count": "80",
                "optimization_seconds": "",
            },
        ]
        summary = program_summaries(rows)[0]
        self.assertEqual(summary["successful_seeds"], 1)
        self.assertEqual(summary["failed"], 1)
        self.assertAlmostEqual(summary["mean_reduction_pct"], 10.0)

    def test_check_env(self):
        from stable_baselines3.common.env_checker import check_env

        env = CompilerPassEnv(["cbench-v1/crc32"], max_steps=20)
        try:
            check_env(env, warn=True, skip_render_check=True)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

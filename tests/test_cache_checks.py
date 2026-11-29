"""Cache reuse depends on artifacts and computation provenance."""

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_cache import artifact_errors, stage_decision


CONFIG_HASH = "a" * 64


def _metadata(directory):
    directory.mkdir(parents=True)
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "config_hash": CONFIG_HASH,
                "actual_timesteps": 50176,
                "reward_definition": "IrInstructionCountOz",
            }
        ),
        encoding="utf-8",
    )
    (directory / "validation_history.csv").write_text(
        "timesteps,mean_reduction_pct\n2048,1.0\n",
        encoding="utf-8",
    )
    for name in ("best_model.zip", "final_model.zip"):
        with zipfile.ZipFile(directory / name, "w") as archive:
            archive.writestr("model", "checkpoint")


class CacheDecisionTests(unittest.TestCase):
    def test_matching_hash_reuses_a_complete_stage(self):
        decision = stage_decision(
            {
                "stages": {
                    "baselines": {
                        "status": "ok",
                        "config_hash": CONFIG_HASH,
                        "computation_hash": "code-hash",
                    }
                }
            },
            "baselines",
            CONFIG_HASH,
            "code-hash",
            artifact_ok=True,
            force=False,
        )
        self.assertEqual(decision, "reuse")

    def test_changed_code_hash_reruns(self):
        decision = stage_decision(
            {
                "stages": {
                    "baselines": {
                        "status": "ok",
                        "config_hash": CONFIG_HASH,
                        "computation_hash": "old",
                    }
                }
            },
            "baselines",
            CONFIG_HASH,
            "new",
            artifact_ok=True,
            force=False,
        )
        self.assertEqual(decision, "run")

    def test_legacy_success_can_be_stamped_once(self):
        decision = stage_decision(
            {
                "stages": {
                    "baselines": {"status": "ok", "config_hash": CONFIG_HASH}
                }
            },
            "baselines",
            CONFIG_HASH,
            "code-hash",
            artifact_ok=True,
            force=False,
        )
        self.assertEqual(decision, "stamp")

    def test_force_reruns_even_when_the_hash_matches(self):
        decision = stage_decision(
            {
                "stages": {
                    "baselines": {
                        "status": "ok",
                        "config_hash": CONFIG_HASH,
                        "computation_hash": "code-hash",
                    }
                }
            },
            "baselines",
            CONFIG_HASH,
            "code-hash",
            artifact_ok=True,
            force=True,
        )
        self.assertEqual(decision, "run")

    def test_missing_checkpoint_is_not_reusable(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            errors = artifact_errors(
                output,
                output,
                "ppo_seed_7",
                CONFIG_HASH,
                output / "figures",
            )
            self.assertTrue(errors)
            _metadata(output / "ppo" / "seed_7")
            errors = artifact_errors(
                output,
                output,
                "ppo_seed_7",
                CONFIG_HASH,
                output / "figures",
            )
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()

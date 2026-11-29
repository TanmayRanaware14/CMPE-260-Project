"""Decide whether a finished experiment stage can be reused."""

import hashlib
import platform
import zipfile
from importlib.metadata import version
from pathlib import Path

from records import canonical_hash, read_json


COMPUTATION_FILES = [
    "src/environment.py",
    "src/baselines.py",
    "src/evaluation.py",
    "src/metrics.py",
    "src/ppo_agent.py",
    "src/training.py",
    "src/analysis.py",
    "scripts/evaluate_suite.py",
    "scripts/train_ppo.py",
    "scripts/analyze_results.py",
]

PACKAGE_NAMES = [
    "compiler-gym",
    "gym",
    "gymnasium",
    "numpy",
    "stable-baselines3",
    "torch",
    "pandas",
    "matplotlib",
]

FIGURES = [
    "validation_learning_curves.png",
    "reduction_by_split.png",
    "programs_train.png",
    "programs_validation.png",
    "programs_test.png",
    "programs_cross_family_test.png",
    "ppo_seed_variation.png",
    "prefix_budgets.png",
    "quality_versus_time.png",
    "ppo_pass_frequency.png",
]


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_versions():
    return {name: version(name) for name in PACKAGE_NAMES}


def computation_provenance(root):
    """Hash the code and package versions that determine a measured result."""
    root = Path(root)
    files = {relative: file_digest(root / relative) for relative in COMPUTATION_FILES}
    return canonical_hash(
        {
            "files": files,
            "packages": package_versions(),
            "python": platform.python_version(),
        }
    )


def _nonempty(path):
    path = Path(path)
    return path.is_file() and path.stat().st_size > 0


def _valid_model(path):
    path = Path(path)
    return _nonempty(path) and zipfile.is_zipfile(path)


def _valid_metadata(path, config_hash):
    if not _nonempty(path):
        return False
    payload = read_json(path)
    return (
        payload.get("config_hash") == config_hash
        and int(payload.get("actual_timesteps", 0)) > 0
        and payload.get("reward_definition") == "IrInstructionCountOz"
    )


def artifact_errors(root, output, stage, config_hash, figures_dir, pilot_dir=None):
    """Return missing or damaged artifacts for one stage."""
    root = Path(root)
    output = Path(output)
    errors = []

    def need_file(path):
        if not _nonempty(path):
            errors.append(str(path))

    def need_model(path):
        if not _valid_model(path):
            errors.append(str(path))

    def need_metadata(path):
        if not _valid_metadata(path, config_hash):
            errors.append(str(path))

    if stage == "preflight":
        return errors
    if stage == "baselines":
        need_file(output / "baselines_episodes.csv")
        need_file(output / "baselines_steps.csv")
    elif stage == "ppo_pilot":
        pilot = Path(pilot_dir) if pilot_dir else root / "experiments" / "ppo_pilot" / "seed_7"
        need_model(pilot / "best_model.zip")
        need_model(pilot / "final_model.zip")
        need_metadata(pilot / "metadata.json")
        need_file(pilot / "validation_history.csv")
    elif stage.startswith("ppo_seed_"):
        seed = stage.removeprefix("ppo_seed_")
        directory = output / "ppo" / f"seed_{seed}"
        need_model(directory / "best_model.zip")
        need_model(directory / "final_model.zip")
        need_metadata(directory / "metadata.json")
        need_file(directory / "validation_history.csv")
    elif stage == "ppo_evaluation":
        need_file(output / "ppo_episodes.csv")
        need_file(output / "ppo_steps.csv")
    elif stage == "analysis":
        for name in [
            "episodes.csv",
            "steps.csv",
            "program_summary.csv",
            "split_summary.csv",
            "ppo_seed_summary.csv",
            "prefix_summary.csv",
            "pass_summary.json",
            "failure_summary.json",
        ]:
            need_file(output / name)
        for name in FIGURES:
            need_file(Path(figures_dir) / name)
    else:
        errors.append(f"unknown stage {stage}")
    return errors


def stage_decision(manifest, name, config_hash, provenance, artifact_ok, force):
    """Return reuse, stamp, or run.

    A missing computation hash can be stamped onto an existing successful
    stage when its artifacts are present. A later code or package change
    produces a different provenance and the stage runs again.
    """
    if force or not artifact_ok:
        return "run"
    stage = manifest.get("stages", {}).get(name, {})
    if stage.get("status") != "ok" or stage.get("config_hash") != config_hash:
        return "run"
    recorded = stage.get("computation_hash")
    if recorded in (None, ""):
        return "stamp"
    if recorded != provenance:
        return "run"
    return "reuse"

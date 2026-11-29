"""Probe candidate benchmarks and write a discovery report.

This script does not choose programs because a method performed well.
It records which requested benchmarks load, their raw instruction-count
references, and an IR hash used only to flag identical starting states.
"""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from environment import (  # noqa: E402
    action_names,
    ir_instruction_count,
    make_compilergym_env,
    reset_compat,
)


CANDIDATES = {
    "train": [
        "cbench-v1/qsort",
        "cbench-v1/crc32",
        "cbench-v1/adpcm",
        "cbench-v1/bitcount",
    ],
    "validation": [
        "cbench-v1/sha",
        "cbench-v1/dijkstra",
    ],
    "test": [
        "cbench-v1/blowfish",
        "cbench-v1/stringsearch",
        "cbench-v1/patricia",
        "cbench-v1/rijndael",
        "cbench-v1/susan",
        "cbench-v1/gsm",
    ],
    "cross_family_test": [
        "chstone-v0/aes",
        "chstone-v0/dfadd",
        "chstone-v0/dfdiv",
        "chstone-v0/dfmul",
        "chstone-v0/dfsin",
        "chstone-v0/mips",
        "chstone-v0/motion",
    ],
}

# Name overlap with the cBench partitions. These CHStone programs are not
# candidates for the cross-family split.
EXCLUSIONS = [
    {
        "benchmark": "chstone-v0/adpcm",
        "reason": (
            "Same program name as training benchmark cbench-v1/adpcm. "
            "A shared name is not an independent cross-family case."
        ),
    },
    {
        "benchmark": "chstone-v0/sha",
        "reason": (
            "Same program name as validation benchmark cbench-v1/sha."
        ),
    },
    {
        "benchmark": "chstone-v0/blowfish",
        "reason": (
            "Same program name as test benchmark cbench-v1/blowfish."
        ),
    },
    {
        "benchmark": "chstone-v0/gsm",
        "reason": (
            "Same program name as the requested cBench test program gsm."
        ),
    },
    {
        "benchmark": "cbench-v1/stringsearch2",
        "reason": (
            "Additional cBench variant of the selected test program "
            "stringsearch, so it is not an independent test program."
        ),
    },
]


def scalar_observation(env, name):
    value = env.observation[name]
    array = np.asarray(value).reshape(-1)
    if array.size != 1:
        raise RuntimeError(f"{name} did not return one value: shape {array.shape}")
    return int(array[0])


def ir_hash(env):
    ir = env.observation["Ir"]
    if isinstance(ir, (list, tuple)):
        text = "\n".join(str(part) for part in ir)
    else:
        text = str(ir)
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def probe(env, benchmark, split):
    record = {
        "benchmark": benchmark,
        "split": split,
        "loaded": False,
    }
    try:
        reset_compat(env, benchmark=benchmark)
        identity = str(getattr(env, "benchmark", benchmark))
        initial = ir_instruction_count(env)
        o0 = scalar_observation(env, "IrInstructionCountO0")
        o3 = scalar_observation(env, "IrInstructionCountO3")
        oz = scalar_observation(env, "IrInstructionCountOz")
        gap = o0 - oz
        record.update(
            {
                "loaded": True,
                "identity": identity,
                "initial_ir_count": initial,
                "ir_instruction_count_o0": o0,
                "ir_instruction_count_o3": o3,
                "ir_instruction_count_oz": oz,
                "oz_gap": gap,
                "oz_denominator_clamped": gap <= 0,
                "initial_matches_o0": initial == o0,
                "ir_sha256": ir_hash(env),
                "error": "",
            }
        )
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/discovery.json")
    env = make_compilergym_env("cbench-v1/qsort")
    try:
        reset_compat(env)
        names = action_names(env)
        dataset_names = [str(dataset.name) for dataset in env.datasets]
        programs = []
        for split, benchmarks in CANDIDATES.items():
            for benchmark in benchmarks:
                print(f"Probing {split}: {benchmark}", flush=True)
                programs.append(probe(env, benchmark, split))

        report = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "compiler_gym_version": env.version,
            "llvm_version": env.compiler_version,
            "action_count": len(names),
            "action_names": names,
            "datasets": dataset_names,
            "programs": programs,
            "exclusions": EXCLUSIONS,
        }
    finally:
        env.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    loaded = sum(1 for program in programs if program["loaded"])
    print(f"Loaded {loaded} of {len(programs)} candidates.")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()


import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np


def _install_arm64_linker_wrapper():
    """Make CompilerGym's x86_64 clang link with the arm64 system ld.

    Apple's current libxcrun is arm64-only, so CompilerGym's bundled clang
    cannot run /usr/bin/ld directly. Clang honors -B for its linker search,
    and an arm64 ld can load libxcrun. The original clang binary is kept as
    clang.real beside the wrapper.
    """
    clang = Path.home() / ".local/share/compiler_gym/llvm-v0/bin/clang"
    if not clang.is_file():
        return

    prefix = Path.home() / ".local/share/compiler_gym/host_ld_prefix"
    prefix.mkdir(parents=True, exist_ok=True)
    linker = prefix / "ld"
    linker.write_text(
        "#!/bin/bash\nexec arch -arm64 /usr/bin/ld \"$@\"\n",
        encoding="utf-8",
    )
    linker.chmod(0o755)

    real = clang.with_name("clang.real")
    if not real.exists():
        clang.chmod(clang.stat().st_mode | 0o200)
        clang.rename(real)
    if clang.exists() and clang.is_file():
        first = clang.read_text(encoding="utf-8", errors="ignore")[:80]
        if "host_ld_prefix" in first or first.startswith("#!"):
            return
        clang.chmod(clang.stat().st_mode | 0o200)
        clang.rename(real)

    wrapper = (
        "#!/bin/bash\n"
        f'REAL="{real}"\n'
        f'PREFIX="{prefix}"\n'
        'for arg in "$@"; do\n'
        '    if [ "$arg" = "-cc1" ]; then\n'
        '        exec "$REAL" "$@"\n'
        "    fi\n"
        "done\n"
        'exec "$REAL" -B "$PREFIX" "$@"\n'
    )
    clang.write_text(wrapper, encoding="utf-8")
    clang.chmod(0o755)


def _rosetta_x86_64_on_darwin():
    """True only for an x86_64 Python process on macOS.

    Native arm64 Python and non-macOS platforms do not get the linker
    wrapper. The wrapper exists so Rosetta can link CompilerGym's bundled
    x86_64 clang when libxcrun is arm64-only.
    """
    return sys.platform == "darwin" and platform.machine().lower() in {
        "x86_64",
        "amd64",
        "i386",
    }


def ensure_host_cxx():
    """Point CompilerGym at a usable system C++ compiler, when needed.

    CompilerGym asks the system compiler for header search paths while it
    imports the cBench dataset. On Apple Silicon, an x86_64 Python process
    can fail that probe because libxcrun is arm64-only. Setting CXX to the
    repository wrapper avoids that failure without changing benchmark code.
    The same machine needs a linker wrapper around CompilerGym's bundled clang.
    """
    if _rosetta_x86_64_on_darwin():
        _install_arm64_linker_wrapper()

    if os.environ.get("CXX") or sys.platform != "darwin":
        return

    probe = subprocess.run(
        ["c++", "-dumpmachine"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if probe.returncode == 0:
        return

    wrapper = Path(__file__).resolve().parents[1] / "scripts" / "host_cxx.sh"
    cc_wrapper = Path(__file__).resolve().parents[1] / "scripts" / "host_cc.sh"
    if wrapper.is_file():
        os.environ["CXX"] = str(wrapper)
    if not os.environ.get("CC") and cc_wrapper.is_file():
        os.environ["CC"] = str(cc_wrapper)


def make_compilergym_env(
    benchmark,
    environment_id="llvm-v0",
    observation_space="Autophase",
    reward_space="IrInstructionCountOz",
):
    """Create a CompilerGym LLVM environment."""
    try:
        ensure_host_cxx()
        import compiler_gym
    except ImportError as exc:
        raise RuntimeError(
            "CompilerGym is not installed. Check the README and "
            "the installed Python version."
        ) from exc

    return compiler_gym.make(
        environment_id,
        benchmark=benchmark,
        observation_space=observation_space,
        reward_space=reward_space,
    )


def reset_compat(env, benchmark=None, seed=None):
    """Normalize old Gym and newer Gymnasium reset results."""
    kwargs = {}

    if benchmark is not None:
        kwargs["benchmark"] = benchmark

    if seed is not None:
        kwargs["seed"] = seed

    result = env.reset(**kwargs)

    if isinstance(result, tuple) and len(result) == 2:
        observation, info = result
    else:
        observation, info = result, {}

    return np.asarray(observation, dtype=np.float32), info


def step_compat(env, action):
    """Normalize four-value and five-value step APIs."""
    result = env.step(int(action))

    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        done = terminated or truncated
    elif len(result) == 4:
        observation, reward, done, info = result
    else:
        raise RuntimeError(
            f"Unexpected env.step() result length: {len(result)}"
        )

    return (
        np.asarray(observation, dtype=np.float32),
        float(reward),
        bool(done),
        info or {},
    )


def action_count(env):
    """Return the number of actions for a discrete action space."""
    count = getattr(env.action_space, "n", None)

    if count is None:
        raise RuntimeError(
            "The environment does not expose a discrete action space "
            "with an .n attribute. Inspect its action-space API."
        )

    return int(count)


def action_names(env):
    """Return the pass name for every discrete action index."""
    space = env.action_space
    names = getattr(space, "flags", None)
    if names is None:
        names = getattr(space, "names", None)
    if names is None:
        return [str(index) for index in range(action_count(env))]
    return [str(name) for name in names]


def ir_instruction_count(env):
    """Return the raw LLVM IR instruction count as an integer."""
    value = env.observation["IrInstructionCount"]
    counts = np.asarray(value).reshape(-1)
    if counts.size != 1:
        raise RuntimeError(
            "IrInstructionCount did not contain a single value: "
            f"shape {np.asarray(value).shape}"
        )
    count = counts[0]
    if not np.isfinite(count):
        raise RuntimeError(f"IrInstructionCount is not finite: {count}")
    return int(count)


def session_failure(info):
    """Return CompilerGym's unrecoverable-session message, if one is present."""
    if not isinstance(info, dict):
        return None
    details = info.get("error_details")
    if not details:
        return None
    error_type = info.get("error_type")
    if error_type:
        return f"{error_type}: {details}"
    return str(details)


class CompilerSessionError(RuntimeError):
    """A compiler session aborted and did not produce a usable transition."""


class CompilerPassEnv(__import__("gymnasium").Env):
    """Gymnasium adapter for a fixed-budget LLVM pass-ordering task.

    The observation has 58 float32 values: log1p of the 56 Autophase
    features, the current raw instruction count divided by the initial
    count, and the remaining pass budget divided by the episode budget.
    Reaching the pass budget sets terminated. truncated stays False unless
    an external caller interrupts the episode.
    """

    def __init__(self, benchmarks, max_steps=20, environment_id="llvm-v0"):
        import gymnasium as gym

        super().__init__()
        if isinstance(benchmarks, (list, tuple)):
            self.benchmarks = [str(benchmark) for benchmark in benchmarks]
        else:
            self.benchmarks = [str(benchmarks)]
        if not self.benchmarks:
            raise ValueError("CompilerPassEnv needs at least one benchmark.")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}.")

        self.max_steps = int(max_steps)
        self.environment_id = environment_id
        self._env = make_compilergym_env(
            benchmark=self.benchmarks[0],
            environment_id=environment_id,
            observation_space="Autophase",
            reward_space="IrInstructionCountOz",
        )
        self.action_names = action_names(self._env)
        self.current_step = 0
        self.benchmark = self.benchmarks[0]
        self.initial_count = None
        self.previous_count = None
        self.np_random = None

        self.action_space = gym.spaces.Discrete(len(self.action_names))
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0e7,
            shape=(58,),
            dtype=np.float32,
        )
        self.metadata = {"render_modes": []}
        self.render_mode = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if options.get("benchmark"):
            benchmark = str(options["benchmark"])
        elif len(self.benchmarks) == 1:
            benchmark = self.benchmarks[0]
        else:
            index = int(self.np_random.integers(0, len(self.benchmarks)))
            benchmark = self.benchmarks[index]

        raw, _info = reset_compat(self._env, benchmark=benchmark)
        self.benchmark = benchmark
        self.current_step = 0
        self.initial_count = ir_instruction_count(self._env)
        if self.initial_count <= 0:
            raise RuntimeError(
                f"invalid initial IR instruction count: {self.initial_count}"
            )
        self.previous_count = self.initial_count
        observation = self._observation(raw)
        info = {
            "benchmark": str(getattr(self._env, "benchmark", benchmark)),
            "configured_benchmark": benchmark,
            "initial_ir_count": self.initial_count,
            "ir_count": self.initial_count,
            "reward_definition": "IrInstructionCountOz",
        }
        return observation, info

    def step(self, action):
        _raw, reward, done, info = step_compat(self._env, action)
        info = dict(info or {})
        failure = session_failure(info)
        if failure:
            raise CompilerSessionError(failure)

        self.current_step += 1
        count = ir_instruction_count(self._env)
        self.previous_count = count
        terminated = self.current_step >= self.max_steps
        if done and not terminated:
            terminated = True
            info["early_termination"] = True
        truncated = False
        observation = self._observation_from_current_state()
        info.update(
            {
                "benchmark": str(getattr(self._env, "benchmark", self.benchmark)),
                "configured_benchmark": self.benchmark,
                "initial_ir_count": self.initial_count,
                "ir_count": count,
                "steps_taken": self.current_step,
                "reward_definition": "IrInstructionCountOz",
                "action": int(action),
                "action_name": self.action_names[int(action)],
            }
        )
        return observation, float(reward), bool(terminated), bool(truncated), info

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None

    def render(self):
        return None

    def _observation_from_current_state(self):
        raw = self._env.observation["Autophase"]
        return self._observation(raw)

    def _observation(self, raw):
        features = np.asarray(raw, dtype=np.float64).reshape(-1)
        if features.size != 56:
            raise RuntimeError(
                f"Autophase observation has {features.size} values, expected 56."
            )
        transformed = np.log1p(np.maximum(features, 0.0))
        count_ratio = float(self.previous_count) / float(self.initial_count)
        remaining = 1.0 - (self.current_step / float(self.max_steps))
        observation = np.concatenate(
            [
                transformed,
                np.array([count_ratio, remaining], dtype=np.float64),
            ]
        ).astype(np.float32)
        if observation.shape != (58,) or not np.isfinite(observation).all():
            raise RuntimeError(
                "Pass-ordering observation is not a finite 58-vector."
            )
        return observation
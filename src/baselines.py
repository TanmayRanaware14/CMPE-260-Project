
import numpy as np

try:
    from .environment import (
        action_count,
        ir_instruction_count,
        reset_compat,
        session_failure,
        step_compat,
    )
except ImportError:
    from environment import (
        action_count,
        ir_instruction_count,
        reset_compat,
        session_failure,
        step_compat,
    )


def _session_failure(info):
    """Return a compiler-session failure message carried in step info."""
    return session_failure(info)


def run_random_episode(env, max_steps=20, seed=0):
    """Apply randomly selected actions for a fixed optimization budget.

    The return value keeps the original keys. "error" is None when every
    applied pass completed, and a message when CompilerGym reported an
    unrecoverable session failure. Reward accounting is unchanged either way.
    """
    rng = np.random.default_rng(seed)
    reset_compat(env)

    total_reward = 0.0
    actions = []
    rewards = []
    error = None
    counts = [ir_instruction_count(env)]

    for _ in range(max_steps):
        action = int(rng.integers(0, env.action_space.n))
        _, reward, done, info = step_compat(env, action)

        actions.append(action)
        rewards.append(reward)
        total_reward += reward

        error = _session_failure(info)
        if error:
            break
        counts.append(ir_instruction_count(env))

        if done:
            break

    return {
        "total_reward": total_reward,
        "steps": len(actions),
        "actions": actions,
        "rewards": rewards,
        "counts": counts,
        "error": error,
    }


def run_greedy_first_action(env, candidate_actions=8, seed=0):
    """Choose the best immediate-reward action from sampled candidates.

    This is a one-step baseline, not a full sequential greedy policy.
    Each candidate is tested from the initial benchmark state.
    """
    rng = np.random.default_rng(seed)
    action_count = env.action_space.n

    candidates = rng.choice(
        action_count,
        size=min(candidate_actions, action_count),
        replace=False,
    )

    best_action = None
    best_reward = -float("inf")

    for action in candidates:
        reset_compat(env)
        _, reward, _, _ = step_compat(env, int(action))

        if reward > best_reward:
            best_reward = reward
            best_action = int(action)

    return {
        "action": best_action,
        "immediate_reward": float(best_reward),
        "candidate_actions": candidates.tolist(),
    }


def _close_quietly(env):
    try:
        env.close()
    except Exception:
        return


def _candidate_from_fork(env, action):
    """Apply one pass on a fork so the committed state stays unchanged."""
    fork = env.fork()
    try:
        _observation, reward, done, info = step_compat(fork, action)
        failure = _session_failure(info)
        if failure:
            return {
                "failed": True,
                "error": failure,
                "count": None,
                "reward": None,
                "replays": 0,
            }
        return {
            "failed": False,
            "error": None,
            "count": ir_instruction_count(fork),
            "reward": float(reward),
            "replays": 0,
            "done": bool(done),
        }
    finally:
        _close_quietly(fork)


def _candidate_by_replay(trial_env, benchmark, prefix, action):
    """Replay the committed prefix, then apply one candidate pass."""
    reset_compat(trial_env, benchmark=benchmark)
    replays = 0
    for committed in prefix:
        _observation, _reward, _done, info = step_compat(trial_env, committed)
        replays += 1
        failure = _session_failure(info)
        if failure:
            return {
                "failed": True,
                "error": f"prefix replay failed: {failure}",
                "count": None,
                "reward": None,
                "replays": replays,
            }
    _observation, reward, done, info = step_compat(trial_env, action)
    replays += 1
    failure = _session_failure(info)
    if failure:
        return {
            "failed": True,
            "error": failure,
            "count": None,
            "reward": None,
            "replays": replays,
        }
    return {
        "failed": False,
        "error": None,
        "count": ir_instruction_count(trial_env),
        "reward": float(reward),
        "replays": replays,
        "done": bool(done),
    }


def run_sequential_greedy(env, max_steps=20, trial_env=None):
    """Commit the pass that most reduces the raw IR instruction count.

    Every candidate is tried from the current committed state. Forks are
    preferred. A failed candidate is discarded and does not replace the
    committed program. Ties keep the lowest action index. Search stops when
    no candidate strictly reduces the count or the pass budget is exhausted.
    Repeated passes are allowed. The final unsuccessful sweep is included in
    the trial count.
    """
    reset_compat(env)
    benchmark = str(getattr(env, "benchmark", ""))
    current = ir_instruction_count(env)
    actions = []
    counts = [current]
    rewards = []
    trials = 0
    failed_trials = 0
    commit_applications = 0
    replay_applications = 0
    search_mode = None
    error = None

    for _step in range(max_steps):
        state_before = ir_instruction_count(env)
        best_action = None
        best_count = state_before

        for action in range(action_count(env)):
            try:
                if search_mode == "replay":
                    outcome = _candidate_by_replay(
                        trial_env, benchmark, actions, action
                    )
                else:
                    try:
                        outcome = _candidate_from_fork(env, action)
                        search_mode = "fork"
                    except Exception as exc:
                        if trial_env is None:
                            raise RuntimeError(
                                "Fork evaluation failed and no replay "
                                f"environment was provided: {exc}"
                            ) from exc
                        search_mode = "replay"
                        outcome = _candidate_by_replay(
                            trial_env, benchmark, actions, action
                        )
            except Exception as exc:
                trials += 1
                failed_trials += 1
                if search_mode == "replay":
                    replay_applications += len(actions) + 1
                error = f"{type(exc).__name__}: {exc}"
                break

            trials += 1
            replay_applications += int(outcome.get("replays", 0))
            if outcome["failed"]:
                failed_trials += 1
                continue
            if outcome["count"] < best_count:
                best_count = outcome["count"]
                best_action = action

        if error:
            break
        if ir_instruction_count(env) != state_before:
            error = (
                "Candidate evaluation changed the committed instruction count "
                f"from {state_before} to {ir_instruction_count(env)}."
            )
            break
        if best_action is None:
            break

        _observation, reward, done, info = step_compat(env, best_action)
        commit_applications += 1
        failure = _session_failure(info)
        if failure:
            error = failure
            break
        current = ir_instruction_count(env)
        actions.append(int(best_action))
        counts.append(current)
        rewards.append(float(reward))
        if done:
            break

    return {
        "steps": len(actions),
        "actions": actions,
        "counts": counts,
        "rewards": rewards,
        "final_count": counts[-1],
        "initial_count": counts[0],
        "trials": trials,
        "failed_trials": failed_trials,
        "commit_applications": commit_applications,
        "replay_applications": replay_applications,
        "search_mode": search_mode,
        "total_reward": float(sum(rewards)),
        "error": error,
    }
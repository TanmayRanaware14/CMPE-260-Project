
def train_ppo(
    env,
    total_timesteps=10_000,
    learning_rate=3e-4,
    n_steps=128,
    batch_size=64,
    seed=7,
    verbose=1,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    policy_kwargs=None,
    device="auto",
    callback=None,
):
    """Train a PPO policy using Stable-Baselines3.

    The default arguments match the original helper. Final experiment runs
    pass the finite-horizon settings explicitly.
    """
    from stable_baselines3 import PPO

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        policy_kwargs=policy_kwargs,
        seed=seed,
        device=device,
        verbose=verbose,
    )

    model.learn(total_timesteps=total_timesteps, callback=callback)
    return model
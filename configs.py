"""Baseline hyper-parameters per environment.

Values shared by all environments are in COMMON; each environment overrides
what its dynamics require (see REPORT.md, section "Design decisions").
The 5 hyper-parameters studied in the assignment are:
    gamma (discount factor), eps_decay (epsilon decay), lr (NN learning rate),
    buffer_size (replay memory size), batch_size (learning batch size).
"""

COMMON = dict(
    hidden=128,            # 2 hidden layers of this width
    eps_start=1.0,         # fully random at the start
    eps_end=0.01,          # small residual exploration
    learning_starts=1_000, # fill memory with random data before learning
    train_freq=1,          # env steps between learning phases
    gradient_steps=1,      # gradient updates per learning phase
    target_update=500,     # env steps between hard target-network copies
    grad_clip=10.0,
    eval_interval=5_000,   # env steps between greedy evaluations
    eval_episodes=10,
    test_episodes=100,
)

ENV_CONFIGS = {
    "CartPole-v1": dict(
        total_steps=60_000,
        gamma=0.99, eps_decay=5_000, lr=1e-3, buffer_size=50_000, batch_size=128,
    ),
    "Acrobot-v1": dict(
        total_steps=100_000,
        gamma=0.99, eps_decay=10_000, lr=1e-3, buffer_size=50_000, batch_size=128,
    ),
    "MountainCar-v0": dict(
        total_steps=120_000,
        gamma=0.98, eps_decay=8_000, lr=1e-3, buffer_size=10_000, batch_size=128,
        hidden=256, eps_end=0.07, target_update=600, train_freq=16, gradient_steps=8,
    ),
}

# One-factor-at-a-time sweep: each hyper-parameter is moved to a lower and a
# higher value while all others stay at the environment's baseline.
ABLATION = {
    "gamma":       {"CartPole-v1": [0.9, 0.999],    "Acrobot-v1": [0.9, 0.999],    "MountainCar-v0": [0.95, 0.999]},
    "eps_decay":   {"CartPole-v1": [1_000, 20_000], "Acrobot-v1": [2_000, 40_000], "MountainCar-v0": [2_000, 30_000]},
    "lr":          {"CartPole-v1": [1e-4, 1e-2],    "Acrobot-v1": [1e-4, 1e-2],    "MountainCar-v0": [1e-4, 1e-2]},
    "buffer_size": {"CartPole-v1": [2_000, 200_000], "Acrobot-v1": [2_000, 200_000], "MountainCar-v0": [2_000, 100_000]},
    "batch_size":  {"CartPole-v1": [32, 512],       "Acrobot-v1": [32, 512],       "MountainCar-v0": [32, 512]},
}


def get_config(env_id: str, algo: str, **overrides) -> dict:
    cfg = {**COMMON, **ENV_CONFIGS[env_id], "env_id": env_id, "algo": algo}
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg

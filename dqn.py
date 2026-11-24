"""DQN and Double-DQN (DDQN) in PyTorch.

The two algorithms share *everything* (network, replay memory, exploration,
optimiser, target network) except the single line that builds the TD target,
so any difference we measure between them is caused by that line alone.

    DQN  target:  y = r + gamma * (1 - terminated) * max_a Q_target(s', a)
    DDQN target:  y = r + gamma * (1 - terminated) * Q_target(s', argmax_a Q_online(s', a))
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """MLP mapping a state vector to one Q-value per discrete action."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayMemory:
    """Fixed-size circular experience-replay buffer stored in pre-allocated numpy arrays.

    Pre-allocation makes sampling a single fancy-index per field (fast) instead of
    zipping a list of Python tuples as in the PyTorch tutorial.
    """

    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, obs, action, reward, next_obs, terminated):
        self.obs[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_obs[self.pos] = next_obs
        self.terminated[self.pos] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity  # overwrite oldest when full
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        idx = rng.integers(0, self.size, size=batch_size)  # uniform sampling
        as_t = lambda a: torch.as_tensor(a[idx], device=device)
        return (as_t(self.obs), as_t(self.actions), as_t(self.rewards),
                as_t(self.next_obs), as_t(self.terminated))

    def __len__(self):
        return self.size


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: dict, device: torch.device, seed: int):
        self.cfg = cfg
        self.double = cfg["algo"] == "ddqn"
        self.n_actions = n_actions
        self.device = device
        self.rng = np.random.default_rng(seed)

        self.policy_net = QNetwork(obs_dim, n_actions, cfg["hidden"]).to(device)
        self.target_net = QNetwork(obs_dim, n_actions, cfg["hidden"]).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # never trained directly, only copied into

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=cfg["lr"])
        self.memory = ReplayMemory(cfg["buffer_size"], obs_dim)

    # ---------------------------------------------------------------- acting
    def epsilon(self, step: int) -> float:
        """Exponential epsilon schedule (same form as the PyTorch DQN tutorial).

        eps(t) = eps_end + (eps_start - eps_end) * exp(-t / eps_decay)
        `eps_decay` is the decay *time constant* in environment steps: after
        eps_decay steps ~63% of the way from eps_start to eps_end is covered.
        Smaller value => faster decay (higher decay rate).
        """
        c = self.cfg
        return c["eps_end"] + (c["eps_start"] - c["eps_end"]) * math.exp(-step / c["eps_decay"])

    @torch.no_grad()
    def greedy_action(self, obs: np.ndarray) -> int:
        q = self.policy_net(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def act(self, obs: np.ndarray, step: int) -> tuple[int, float]:
        eps = self.epsilon(step)
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions)), eps
        return self.greedy_action(obs), eps

    # -------------------------------------------------------------- learning
    def update(self) -> tuple[float, float]:
        c = self.cfg
        obs, actions, rewards, next_obs, terminated = self.memory.sample(c["batch_size"], self.rng, self.device)

        # Q(s, a) for the actions that were actually taken
        q_sa = self.policy_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double:
                # DDQN: online net SELECTS the action, target net EVALUATES it.
                next_a = self.policy_net(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_obs).gather(1, next_a).squeeze(1)
            else:
                # DQN: target net both selects and evaluates (max) -> overestimation bias.
                next_q = self.target_net(next_obs).max(dim=1).values
            # Only true terminal states cut the bootstrap; time-limit truncation does NOT.
            target = rewards + c["gamma"] * (1.0 - terminated) * next_q

        loss = F.smooth_l1_loss(q_sa, target)  # Huber loss: robust to large TD errors
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), c["grad_clip"])
        self.optimizer.step()
        return loss.item(), q_sa.mean().item()

    def sync_target(self):
        """Hard update: copy online weights into the target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))

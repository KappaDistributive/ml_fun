import math

import gymnasium as gym
import numpy as np
import torch
from torch import nn


class GaussianPolicy(nn.Module):
    """pi(a|s) = N(mean(s), diag(std^2)), with a state-independent std"""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        self.mean = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """a = mean(s) + std * eps, eps ~ N(0, I)"""
        mean = self.mean(obs)
        if deterministic:
            return mean
        return mean + self.log_std.exp() * torch.randn_like(mean)

    def log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """log N(a; mean(s), diag(std^2)) = sum_i [-z_i^2 / 2 - log std_i - log(2 pi) / 2]"""
        z = (actions - self.mean(obs)) / self.log_std.exp()
        log_probs = -0.5 * z**2 - self.log_std - 0.5 * math.log(2 * math.pi)
        return log_probs.sum(-1)  # diagonal covariance: sum over action dims


def run_episode(
    env: gym.Env, policy: GaussianPolicy, deterministic: bool = False
) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    observations, actions, rewards = [], [], []
    obs, _ = env.reset()
    done = False

    while not done:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            action = (
                policy.mean(obs_t) if deterministic else policy.sample(obs_t)
            ).numpy()
        observations.append(obs)
        actions.append(action)
        assert isinstance(env.action_space, gym.spaces.Box)
        clipped = np.clip(action, env.action_space.low, env.action_space.high)
        obs, reward, terminated, truncated, _ = env.step(clipped)
        rewards.append(float(reward))
        done = terminated or truncated

    return observations, actions, rewards


def rewards_to_go(rewards: list[float], gamma: float) -> list[float]:
    returns, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        returns.append(g)
    return returns[::-1]


def train(
    env: gym.Env,
    policy: GaussianPolicy,
    updates: int,
    episodes_per_update: int = 10,
    gamma: float = 0.99,
    lr: float = 3e-3,
) -> None:
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    for update in range(1, updates + 1):
        batch_obs, batch_actions, batch_returns, episode_returns = [], [], [], []
        for _ in range(episodes_per_update):
            observations, actions, rewards = run_episode(env, policy)
            batch_obs += observations
            batch_actions += actions
            batch_returns += rewards_to_go(rewards, gamma)
            episode_returns.append(sum(rewards))
        obs = torch.as_tensor(np.array(batch_obs), dtype=torch.float32)
        actions = torch.as_tensor(np.array(batch_actions), dtype=torch.float32)
        returns = torch.as_tensor(batch_returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        loss = -(policy.log_prob(obs, actions) * returns).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(
            f"update {update:4d} | return {np.mean(episode_returns):7.1f} | "
            f"std {policy.log_std.exp().detach().numpy().round(3)}"
        )


def evaluate(
    env_name: str, policy: GaussianPolicy
) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    env = gym.make(env_name, render_mode="human")
    observations, actions, rewards = run_episode(env, policy, deterministic=True)
    env.close()
    return observations, actions, rewards


def main() -> None:
    torch.manual_seed(42)
    env_name = "InvertedPendulum-v5"
    env = gym.make(env_name)
    env.reset(seed=42)
    assert env.observation_space.shape is not None
    assert env.action_space.shape is not None
    policy = GaussianPolicy(env.observation_space.shape[0], env.action_space.shape[0])
    train(env, policy, 200)
    evaluate(env_name, policy)
    env.close()


if __name__ == "__main__":
    main()

"""Proximal Policy Optimization (PPO-Clip) for continuous actions.

An on-policy actor-critic. It collects a batch with the current policy, then reuses that batch for
several gradient epochs, while a clipped objective removes the incentive to move the policy far from
the one that collected the data.

1. Collect `n_steps` transitions with the current policy.
2. Compute advantages with GAE(lambda), and the critic's targets as advantage + value.
3. For `n_epochs` passes over the batch, in minibatches, minimise

       actor loss  = - mean[ min( ratio * A,  clip(ratio, 1 - eps, 1 + eps) * A ) ]
       critic loss = mean[ (V(x_t) - target_t)^2 ]
       loss        = actor loss + vf_coef * critic loss - ent_coef * entropy

   where ratio = pi_new(u_t | x_t) / pi_old(u_t | x_t).

The critic evaluates the current policy: its fixed point is that of the operator T^pi, with no max.
"""

import numpy as np
import torch
import torch.nn.functional as F

from utils.networks import GaussianPolicy, mlp


def gae_advantages(rewards, values, next_values, terminated, episode_over, gamma, lam):
    """GAE(lambda) advantages over one rollout. All inputs are float tensors of shape (T,).

    `terminated` is 1 where the state is truly terminal, so nothing is bootstrapped from it.
    `episode_over` is 1 where an episode ended for any reason, so the sum stops there.
    """
    advantages = torch.zeros_like(rewards)
    delta_t = rewards + gamma * next_values * (1 - terminated) - values
    next_advantage = 0.0  # A_{t+1}; zero after the last step of the rollout
    for t in reversed(range(len(rewards))):  # backwards, so A_{t+1} is ready before A_t
        advantages[t] = delta_t[t] + gamma * lam * (1 - episode_over[t]) * next_advantage
        next_advantage = advantages[t]

    # ===== YOUR CODE HERE (≈5 lines) ==========================
    # Goal: delta_t = r_t + gamma V(x_{t+1}) - V(x_t) and A_t = delta_t + gamma lambda A_{t+1}, backwards in t.
    # Hint: Week 10 deck, the GAE(lambda) frame. Use (1 - terminated) on the bootstrap and (1 - episode_over) on the sum.
    # ==========================================================
    return advantages


def clipped_actor_loss(ratio, advantages, clip_eps):
    """The PPO objective, as a loss to minimise. ratio and advantages have shape (N,)."""
    A = advantages
    clipped_ratio = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    min_clip = torch.min(ratio * A, clipped_ratio * A)
    mean_min_clip = min_clip.mean()
    # ===== YOUR CODE HERE (≈3 lines) ==========================
    # Goal: minus the mean of min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A).
    # Hint: Week 10 deck, the frame on PPO. torch.clamp does the clipping and torch.min the minimum.
    return mean_min_clip * -1
    # ==========================================================


class PPOAgent:
    def __init__(self, obs_dim, act_dim, act_low, act_high, device,
                 *, hidden_sizes, lr, gamma, gae_lambda, clip_eps,
                 n_steps, n_epochs, batch_size, vf_coef, ent_coef, max_grad_norm, reward_scale):
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.n_steps = n_steps
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.reward_scale = reward_scale

        self.actor = GaussianPolicy(obs_dim, act_dim, hidden_sizes).to(device)
        self.critic = mlp(obs_dim, 1, hidden_sizes).to(device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr
        )
        self.rollout = []  # (x, u, r, next x, terminated, episode_over), cleared after every update

    def _tensor(self, values):
        return torch.as_tensor(np.array(values), dtype=torch.float32, device=self.device)

    def select_action(self, obs, deterministic=False):
        x = self._tensor(obs)
        with torch.no_grad():
            dist = self.actor(x)
            u = dist.mean if deterministic else dist.sample()
        return u.cpu().numpy()

    def update(self, obs, action, reward, next_obs, terminated, truncated):
        self.rollout.append((obs, action, reward, next_obs, terminated, terminated or truncated))
        if len(self.rollout) >= self.n_steps:
            self._learn()
            self.rollout = []

    def _learn(self):
        x, u, rewards, next_x, terminated, episode_over = zip(*self.rollout)
        x, u, next_x = self._tensor(x), self._tensor(u), self._tensor(next_x)
        rewards = self._tensor(rewards) * self.reward_scale     # keeps the critic's targets near 1
        terminated = self._tensor(terminated)
        episode_over = self._tensor(episode_over)
        T = len(rewards)

        # The policy has not changed since the data was collected, so compute these now, without gradients.
        with torch.no_grad():
            values = self.critic(x).squeeze(-1)
            next_values = self.critic(next_x).squeeze(-1)
            old_log_probs = self.actor(x).log_prob(u).sum(dim=-1)
            advantages = gae_advantages(rewards, values, next_values, terminated, episode_over,
                                        self.gamma, self.gae_lambda)
        targets = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.n_epochs):
            permutation = torch.randperm(T, device=self.device)
            for start in range(0, T, self.batch_size):
                index = permutation[start:start + self.batch_size]

                dist = self.actor(x[index])
                new_log_probs = dist.log_prob(u[index]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                ratio = torch.exp(new_log_probs - old_log_probs[index])
                actor_loss = clipped_actor_loss(ratio, advantages[index], self.clip_eps)
                critic_loss = F.mse_loss(self.critic(x[index]).squeeze(-1), targets[index])
                loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                # Clipped apart: the critic's gradient is far larger and would starve the actor.
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])


ALGO = "PPO"
DEFAULTS = dict(
    hidden_sizes=(64, 64),
    lr=3e-4,
    gamma=0.99,
    gae_lambda=0.95,    # lambda of GAE: 0 is the one-step critic, 1 the Monte-Carlo return
    clip_eps=0.2,       # PPO clipping range
    n_steps=2048,       # environment steps collected before each update
    n_epochs=10,        # passes over each batch of data
    batch_size=64,      # minibatch size
    vf_coef=0.5,        # weight of the critic loss
    ent_coef=0.01,      # weight of the entropy bonus
    max_grad_norm=0.5,  # gradient clipping
    reward_scale=0.1,   # multiplies the rewards the critic sees
)
AGENT_CLASS = PPOAgent

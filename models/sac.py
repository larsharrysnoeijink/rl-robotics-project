"""Soft Actor-Critic (SAC). Ships complete: the Week 10 deck gives its objective and its place on the
design-space diagram, and leaves the rest to this file.

An off-policy actor-critic that is paid to keep the policy's entropy up:

    J = E[ sum_t gamma^t * ( r_t + eta * H(pi(. | x_t)) ) ]

so it needs no external exploration noise.

  * actor:   a Gaussian squashed by tanh into the action bounds.
  * critics: twin Q-networks with target copies. The smaller of the two is used, against the
             maximisation bias of Week 7. `twin_critics=False` uses one, to see what that does.
  * eta:     the entropy weight, tuned so that the policy's entropy stays near `target_entropy`.
             `tune_eta=False` holds it at `init_eta`.

Critic target, a softened maximisation:
    y = r + gamma * (1 - done) * ( min(Q1', Q2')(x', u') - eta * log pi(u' | x') ),  u' ~ pi(. | x')
Actor loss:
    mean[ eta * log pi(u | x) - min(Q1, Q2)(x, u) ],  u ~ pi(. | x), reparameterised
Entropy-weight loss:
    mean[ -log_eta * (log pi(u | x) + target_entropy) ]
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.networks import mlp, soft_update
from utils.replay_buffer import ReplayBuffer

LOG_STD_MIN, LOG_STD_MAX = -20, 2


class Actor(nn.Module):
    """obs -> (action, log_prob) with a tanh-squashed Gaussian policy."""

    def __init__(self, obs_dim, act_dim, hidden_sizes, act_scale, act_bias):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden_sizes)  # outputs mean and log_std
        self.register_buffer("act_scale", act_scale)
        self.register_buffer("act_bias", act_bias)

    def forward(self, obs, deterministic=False):
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        dist = torch.distributions.Normal(mean, log_std.exp())

        # rsample() = reparameterisation trick: u = mean + std * noise,
        # so gradients can flow from the Q-value back into the actor.
        u = mean if deterministic else dist.rsample()
        action = torch.tanh(u) * self.act_scale + self.act_bias

        # log-probability of the squashed action (change of variables for tanh;
        # this is the numerically stable form of log(1 - tanh(u)^2)).
        log_prob = dist.log_prob(u).sum(dim=-1)
        log_prob -= (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(dim=-1)
        log_prob -= torch.log(self.act_scale).sum()  # rescaling to env bounds
        return action, log_prob


class TwinCritic(nn.Module):
    """Two independent Q-networks: (obs, action) -> (Q1, Q2)."""

    def __init__(self, obs_dim, act_dim, hidden_sizes):
        super().__init__()
        self.q1_net = mlp(obs_dim + act_dim, 1, hidden_sizes)
        self.q2_net = mlp(obs_dim + act_dim, 1, hidden_sizes)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1_net(x).squeeze(-1), self.q2_net(x).squeeze(-1)


class SACAgent:
    def __init__(self, obs_dim, act_dim, act_low, act_high, device,
                 *, hidden_sizes, actor_lr, critic_lr, eta_lr, gamma, tau,
                 init_eta, buffer_size, batch_size, start_steps, tune_eta, twin_critics):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.start_steps = start_steps
        self.tune_eta = tune_eta
        self.twin_critics = twin_critics

        self.act_low = np.asarray(act_low, dtype=np.float32)
        self.act_high = np.asarray(act_high, dtype=np.float32)
        act_scale = torch.as_tensor((self.act_high - self.act_low) / 2, device=device)
        act_bias = torch.as_tensor((self.act_high + self.act_low) / 2, device=device)

        self.actor = Actor(obs_dim, act_dim, hidden_sizes, act_scale, act_bias).to(device)
        self.critic = TwinCritic(obs_dim, act_dim, hidden_sizes).to(device)
        self.critic_target = TwinCritic(obs_dim, act_dim, hidden_sizes).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        # Automatic entropy tuning: we learn log(eta) so eta stays positive.
        self.log_eta = torch.tensor(math.log(init_eta), device=device, requires_grad=True)
        self.eta_optimizer = torch.optim.Adam([self.log_eta], lr=eta_lr)
        self.target_entropy = -float(act_dim)

        self.buffer = ReplayBuffer(obs_dim, act_dim, buffer_size)
        self.total_steps = 0

    def _smallest(self, q1, q2):
        return torch.min(q1, q2) if self.twin_critics else q1

    # ------------------------------------------------------------------
    def select_action(self, obs, deterministic=False):
        if not deterministic and self.total_steps < self.start_steps:
            return np.random.uniform(self.act_low, self.act_high).astype(np.float32)

        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action, _ = self.actor(obs, deterministic=deterministic)
        return action.cpu().numpy()

    # ------------------------------------------------------------------
    def update(self, obs, action, reward, next_obs, terminated, truncated):
        self.buffer.add(obs, action, reward, next_obs, float(terminated))
        self.total_steps += 1

        if self.total_steps < self.start_steps or len(self.buffer) < self.batch_size:
            return

        obs, act, rew, next_obs, done = self.buffer.sample(self.batch_size, self.device)
        eta = self.log_eta.exp().detach()

        # --- Critic update ---
        with torch.no_grad():
            next_act, next_log_prob = self.actor(next_obs)
            target_q1, target_q2 = self.critic_target(next_obs, next_act)
            soft_value = self._smallest(target_q1, target_q2) - eta * next_log_prob
            target_q = rew + self.gamma * (1.0 - done) * soft_value

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + (F.mse_loss(q2, target_q) if self.twin_critics else 0.0)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # --- Actor update ---
        new_act, log_prob = self.actor(obs)
        q1_new, q2_new = self.critic(obs, new_act)
        actor_loss = (eta * log_prob - self._smallest(q1_new, q2_new)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # --- Entropy weight update ---
        eta_loss = -(self.log_eta * (log_prob.detach() + self.target_entropy)).mean()

        if self.tune_eta:
            self.eta_optimizer.zero_grad()
            eta_loss.backward()
            self.eta_optimizer.step()

        # --- Slowly move the target critics ---
        soft_update(self.critic_target, self.critic, self.tau)

    # ------------------------------------------------------------------
    def save(self, path):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "log_eta": self.log_eta.detach().cpu(),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.log_eta.data.copy_(checkpoint["log_eta"].to(self.device))


ALGO = "SAC"
DEFAULTS = dict(
    hidden_sizes=(256, 256),
    actor_lr=3e-4,
    critic_lr=3e-4,
    eta_lr=3e-4,
    gamma=0.99,
    tau=0.005,
    init_eta=0.2,       # initial entropy weight (then tuned automatically)
    buffer_size=100_000,
    batch_size=128,
    start_steps=1_000,
    tune_eta=True,      # False holds the entropy weight at init_eta
    twin_critics=True,  # False uses a single critic
)
AGENT_CLASS = SACAgent

"""Replay buffer for off-policy algorithms (DDPG, TD3, SAC)."""

import numpy as np
import torch


class ReplayBuffer:
    """Fixed-size circular buffer storing (s, a, r, s', done) transitions.

    `done` must be 1.0 only for TRUE terminal states (terminated), not for
    time-limit truncations, so that we keep bootstrapping in the latter case.
    """

    def __init__(self, obs_dim, act_dim, capacity):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(self.capacity, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0   # where the next transition will be written
        self.size = 0  # how many transitions are currently stored

    def add(self, obs, act, rew, next_obs, done):
        self.obs[self.ptr] = obs
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew
        self.next_obs[self.ptr] = next_obs
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity  # overwrite oldest when full
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        """Return a random minibatch as tensors on `device`."""
        idx = np.random.randint(0, self.size, size=batch_size)
        as_tensor = lambda x: torch.as_tensor(x[idx], device=device)
        return (
            as_tensor(self.obs),
            as_tensor(self.act),
            as_tensor(self.rew),
            as_tensor(self.next_obs),
            as_tensor(self.done),
        )

    def __len__(self):
        return self.size
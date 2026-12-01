"""Homework C2: the two blanked functions of models/ppo.py, checked against values worked out by hand.

    python -m unittest tests.test_c2_ppo
"""

import unittest

import gymnasium as gym
import torch

import envs  # noqa: F401
from harness.registry import build_agent
from models.ppo import clipped_actor_loss, gae_advantages


def t(*values):
    return torch.tensor(values, dtype=torch.float32)


class TestGAE(unittest.TestCase):
    def test_hand_trace(self):
        # gamma = lambda = 0.5. delta_1 = 1 + 0.5 * 2 - 0 = 2 and delta_0 = 1 + 0 - 0 = 1.
        # A_1 = 2 and A_0 = 1 + 0.25 * 2 = 1.5.
        advantages = gae_advantages(t(1, 1), t(0, 0), t(0, 2), t(0, 0), t(0, 0), 0.5, 0.5)
        self.assertEqual(advantages.tolist(), [1.5, 2.0])

    def test_lambda_zero_is_the_one_step_error(self):
        advantages = gae_advantages(t(1, 1), t(0, 0), t(0, 2), t(0, 0), t(0, 0), 0.5, 0.0)
        self.assertEqual(advantages.tolist(), [1.0, 2.0])

    def test_lambda_one_is_return_minus_value(self):
        # gamma = 0.5, no value at the end: A_0 = 1 + 0.5 * 1 - V(x_0) = 1.5 - 1 = 0.5.
        # The values cancel along the way, which is what makes lambda = 1 the Monte-Carlo end.
        advantages = gae_advantages(t(1, 1), t(1, 0), t(0, 0), t(0, 0), t(0, 0), 0.5, 1.0)
        self.assertEqual(advantages.tolist(), [0.5, 1.0])

    def test_nothing_is_bootstrapped_from_a_terminal_state(self):
        advantages = gae_advantages(t(1.0), t(0.0), t(5.0), t(1.0), t(1.0), 0.5, 0.5)
        self.assertEqual(advantages.tolist(), [1.0])

    def test_a_time_limit_still_bootstraps_but_stops_the_sum(self):
        # Step 0 ends an episode by time limit. It bootstraps (1 + 0.5 * 2) and ignores step 1.
        advantages = gae_advantages(t(1, 7), t(0, 0), t(2, 0), t(0, 0), t(1, 0), 0.5, 0.5)
        self.assertEqual(advantages.tolist(), [2.0, 7.0])


class TestClip(unittest.TestCase):
    def test_hand_trace(self):
        # ratio 1.5, A = 1:  min(1.5, 1.2) = 1.2     the gain is capped
        # ratio 1.5, A = -1: min(-1.5, -1.2) = -1.5  the loss is not
        # ratio 0.5, A = 1:  min(0.5, 0.8) = 0.5     the loss is not
        ratio, advantages = t(1.5, 1.5, 0.5), t(1.0, -1.0, 1.0)
        loss = clipped_actor_loss(ratio, advantages, 0.2)
        self.assertAlmostEqual(loss.item(), -(1.2 - 1.5 + 0.5) / 3, places=5)

    def test_no_incentive_beyond_the_clip(self):
        ratio = torch.tensor([1.5], requires_grad=True)
        clipped_actor_loss(ratio, t(1.0), 0.2).backward()
        self.assertEqual(ratio.grad.item(), 0.0)


class TestAgent(unittest.TestCase):
    def test_one_update_moves_both_networks(self):
        env = gym.make("PlanarArm-v0")
        agent, _ = build_agent("PPO", env, {"n_steps": 64, "batch_size": 32, "n_epochs": 1})
        actor = [p.clone() for p in agent.actor.parameters()]
        critic = [p.clone() for p in agent.critic.parameters()]
        obs, _ = env.reset(seed=0)
        for _ in range(64):
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated, truncated)
            obs = next_obs
        env.close()
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(actor, agent.actor.parameters())))
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(critic, agent.critic.parameters())))


if __name__ == "__main__":
    unittest.main()

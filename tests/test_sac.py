"""SAC ships complete: this checks it runs, and that its two options do what they say."""

import unittest

import gymnasium as gym
import torch

import envs  # noqa: F401
from harness.registry import build_agent


def run_steps(agent, env, n):
    obs, _ = env.reset(seed=0)
    for _ in range(n):
        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        agent.update(obs, action, reward, next_obs, terminated, truncated)
        obs = next_obs


class TestSAC(unittest.TestCase):
    def setUp(self):
        self.env = gym.make("PlanarArm-v0")
        self.quick = {"hidden_sizes": (16,), "start_steps": 50, "batch_size": 16}

    def tearDown(self):
        self.env.close()

    def test_learning_moves_actor_and_entropy_weight(self):
        agent, _ = build_agent("SAC", self.env, self.quick)
        actor = [p.clone() for p in agent.actor.parameters()]
        eta = agent.log_eta.item()
        run_steps(agent, self.env, 80)
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(actor, agent.actor.parameters())))
        self.assertNotEqual(agent.log_eta.item(), eta)

    def test_fixed_entropy_weight_stays_fixed(self):
        agent, _ = build_agent("SAC", self.env, {**self.quick, "tune_eta": False})
        eta = agent.log_eta.item()
        run_steps(agent, self.env, 80)
        self.assertEqual(agent.log_eta.item(), eta)

    def test_single_critic_leaves_the_second_untouched(self):
        agent, _ = build_agent("SAC", self.env, {**self.quick, "twin_critics": False})
        second = [p.clone() for p in agent.critic.q2_net.parameters()]
        run_steps(agent, self.env, 80)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(second, agent.critic.q2_net.parameters())))

    def test_stays_inside_the_action_bounds(self):
        agent, _ = build_agent("SAC", self.env, self.quick)
        obs, _ = self.env.reset(seed=0)
        self.assertLessEqual(abs(agent.select_action(obs, deterministic=True)).max(), 1.0)


if __name__ == "__main__":
    unittest.main()

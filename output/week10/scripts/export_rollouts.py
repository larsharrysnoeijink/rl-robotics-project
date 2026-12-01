"""Record one evaluation episode per policy on the arm, for the animations in the report page.

    python output/week10/scripts/export_rollouts.py        # writes output/week10/rollouts.json

Each episode starts from the hanging pose with evaluation seed 1000 (the first of harness.evaluation's
EVAL_SEEDS) and uses the policy's mean action, exactly as watch.py --path does. Per step it stores the
joint angles, the normalised torques, the fingertip and the reward.

"final" holds the final policy of every run we report. "progress" holds the snapshots of the two
re-runs saved with --checkpoint-every (PPO seed 81 and SAC seed 80, variation "ckpt"), if present.
"""

import ast
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import envs  # noqa: E402,F401  (registers the project environments)
from envs import planar_arm as arm  # noqa: E402
from harness.evaluation import EVAL_SEEDS  # noqa: E402
from harness.registry import build_agent, is_trainable  # noqa: E402
from harness.results import load_run  # noqa: E402

OUT = ROOT / "output" / "week10" / "rollouts.json"
RUNS = ROOT / "runs"
CKPT = ROOT / "output" / "week10" / "part6_visual" / "checkpoints"
FINAL = [  # (id, label, algo, run folder or None)
    ("lqr", "LQR", "LQR", None),
    ("ppo80", "PPO seed 80", "PPO", "PlanarArm-v0_PPO_base_seed80"),
    ("ppo81", "PPO seed 81", "PPO", "PlanarArm-v0_PPO_base_seed81"),
    ("ppo82", "PPO seed 82", "PPO", "PlanarArm-v0_PPO_base_seed82"),
    ("sac80", "SAC seed 80", "SAC", "PlanarArm-v0_SAC_base_seed80"),
    ("sac81", "SAC seed 81", "SAC", "PlanarArm-v0_SAC_base_seed81"),
    ("lam080", "PPO lam0 seed 80", "PPO", "PlanarArm-v0_PPO_lam0_seed80"),
    ("lam081", "PPO lam0 seed 81", "PPO", "PlanarArm-v0_PPO_lam0_seed81"),
    ("ent080", "PPO ent0 seed 80", "PPO", "PlanarArm-v0_PPO_ent0_seed80"),
    ("ent081", "PPO ent0 seed 81", "PPO", "PlanarArm-v0_PPO_ent0_seed81"),
]
PROGRESS = {"PPO": "PlanarArm-v0_PPO_ckpt_seed81", "SAC": "PlanarArm-v0_SAC_ckpt_seed80"}


def make_agent(algo, run_dir, env):
    overrides = None
    if run_dir is not None:
        stored = load_run(run_dir)["config"]["hyperparameters"]
        overrides = {k: ast.literal_eval(v) if v[:1] not in "\"'" else v.strip("'\"") for k, v in stored.items()}
    agent, _ = build_agent(algo, env, overrides)
    return agent


def rollout(agent, env):
    obs, _ = env.reset(seed=EVAL_SEEDS[0])
    if hasattr(agent, "reset"):
        agent.reset()
    q, u, tip, rew = [obs[:2].tolist()], [], [], []
    tip.append(arm.fingertip_position(obs[:2]).tolist())
    total, info = 0.0, {}
    for _ in range(200):
        action = np.asarray(agent.select_action(obs, deterministic=True), dtype=float)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        q.append(obs[:2].tolist())
        u.append(np.clip(action, -1, 1).tolist())
        tip.append(info["fingertip"].tolist())
        rew.append(float(reward))
        if terminated or truncated:
            break
    r3 = lambda rows: [[round(float(v), 3) for v in row] for row in rows]
    return {"q": r3(q), "u": r3(u), "tip": r3(tip), "reward": [round(v, 3) for v in rew],
            "return": round(total, 2), "final_distance": round(float(info["distance"]), 4)}


def main():
    torch.set_num_threads(1)
    env = gym.make("PlanarArm-v0")
    data = {"arm": {"link": arm.LINK_LENGTH, "target": arm.TARGET.tolist(),
                    "obstacle": {"centre": arm.OBSTACLE_CENTRE.tolist(), "radius": arm.OBSTACLE_RADIUS},
                    "dt": arm.SUBSTEP * arm.FRAME_SKIP, "torque_limits": arm.TORQUE_LIMITS.tolist(),
                    "reached_radius": arm.REACHED_RADIUS, "eval_seed": EVAL_SEEDS[0]},
            "final": [], "progress": {}}
    for key, label, algo, folder in FINAL:
        run_dir = RUNS / folder if folder else None
        if run_dir is not None and not (run_dir / "final.pt").exists():
            continue
        agent = make_agent(algo, run_dir, env)
        if is_trainable(algo):
            agent.load(run_dir / "final.pt")
        data["final"].append({"id": key, "label": label, "algo": algo, **rollout(agent, env)})
    for algo, folder in PROGRESS.items():
        run_dir = next((d for d in (CKPT / folder, RUNS / folder) if d.exists()), None)
        if run_dir is None:
            continue
        snaps = sorted(run_dir.glob("step_*.pt"))
        frames = []
        for path in snaps:
            agent = make_agent(algo, run_dir, env)
            agent.load(path)
            frames.append({"step": int(path.stem.split("_")[1]), **rollout(agent, env)})
        data["progress"][algo] = frames
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"{len(data['final'])} final policies, progress: "
          f"{ {k: len(v) for k, v in data['progress'].items()} } -> {OUT.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()

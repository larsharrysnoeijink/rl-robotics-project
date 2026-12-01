"""Collect the PlanarArm runs of Homework 2 into one JSON file for the explorer page.

For PPO runs that have finished, it also reads the policy's final spread sigma from final.pt.

    python output/week10/scripts/export_runs.py            # writes output/week10/runs.json

Reads our runs in runs/ (seeds 80 to 82, plus the LQR baseline) and the course's reference runs in
reference/w11/ for the same experiments. A run still training is exported as far as it has got.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output" / "week10" / "runs.json"
KEEP = {"PPO_base", "PPO_lam0", "PPO_ent0", "SAC_base", "LQR_base"}
FIELDS = ["eval_steps", "eval_wall_clock", "eval_return", "eval_cost", "eval_distance"]


def export(folder, source):
    path = folder / "results.npz"
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    config = json.loads(str(data["config"]))
    key = f"{config['algo']}_{config['variation']}"
    if config["env"] != "PlanarArm-v0" or key not in KEEP:
        return None
    if source == "ours" and config["algo"] != "LQR" and config["seed"] not in (80, 81, 82):
        return None
    run = {"source": source, "algo": config["algo"], "variation": config["variation"],
           "seed": config["seed"], "budget": config["steps"]}
    for field in FIELDS:
        run[field.removeprefix("eval_")] = [round(float(v), 4) for v in data[field]]
    run["paused_s"] = remove_pauses(run)
    run["sigma"] = final_sigma(folder) if config["algo"] == "PPO" else None
    return run


def final_sigma(folder):
    """The PPO policy's spread sigma per action dimension at the end of training, from final.pt."""
    path = folder / "final.pt"
    if not path.exists():
        return None
    import torch
    actor = torch.load(path, map_location="cpu")["actor"]
    return [round(float(v), 4) for v in actor["log_std"].exp()]


def remove_pauses(run):
    """Take a laptop sleep out of the training time, in place. Returns the seconds removed.

    An interval between two evaluations that is over 10 times the median interval is a pause, not
    training; it is replaced by the median interval.
    """
    clock = run["wall_clock"]
    steps = np.diff([0.0] + clock)
    if len(steps) < 3:
        return 0.0
    typical = float(np.median(steps))
    removed = 0.0
    for i, dt in enumerate(steps):
        if dt > 10 * typical:
            removed += dt - typical
            steps[i] = typical
    run["wall_clock"] = [round(float(v), 4) for v in np.cumsum(steps)]
    return round(removed, 1)


def main():
    runs = []
    for source, base in (("ours", ROOT / "runs"), ("reference", ROOT / "reference" / "w11")):
        for folder in sorted(base.glob("PlanarArm-v0_*")):
            run = export(folder, source)
            if run:
                runs.append(run)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    asof = datetime.now().strftime("%d %b %Y, %H:%M")
    OUT.write_text(json.dumps({"asof": asof, "runs": runs}, separators=(",", ":")), encoding="utf-8")
    print(f"{len(runs)} runs -> {OUT.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()

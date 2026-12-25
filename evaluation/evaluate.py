import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent
from evaluation.reporting import save_evaluation_report
from training.train import evaluate_agent
from training.utils import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-count", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=9000)
    parser.add_argument(
        "--output-dir",
        default="outputs/evaluation",
        help="Directory for per-seed CSV and summary JSON reports.",
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.seed_count < 1:
        parser.error("--episodes and --seed-count must be positive")

    data = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = data["config"]
    algorithm = data["algorithm"]
    env_cfg = cfg["environment"]
    agent_cfg = {**cfg["agent"], "seed": cfg["seed"]}
    device = get_device(cfg.get("device", "auto"))
    grid_size = env_cfg["grid_size"]
    state_dim = 4 + grid_size * grid_size

    if algorithm == "dqn":
        agent = DQNAgent(state_dim, 4, agent_cfg, device)
    elif algorithm == "double_dqn":
        agent = DoubleDQNAgent(state_dim, 4, agent_cfg, device)
    elif algorithm == "ppo":
        agent = PPOAgent(state_dim, 4, agent_cfg, device)
    else:
        raise ValueError(f"Unsupported checkpoint algorithm: {algorithm}")
    agent.load_state_dict(data["agent"])

    runs = []
    for index in range(args.seed_count):
        seed = args.seed_start + index * 10000
        metrics = evaluate_agent(
            agent, env_cfg, algorithm, device, args.episodes, seed=seed
        )
        runs.append({"seed": seed, **metrics})

    metric_names = [
        key for key in runs[0]
        if key != "seed" and isinstance(runs[0][key], (int, float))
    ]
    summary = {}
    for name in metric_names:
        values = np.asarray([run[name] for run in runs], dtype=float)
        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }

    report = {
        "checkpoint": args.checkpoint,
        "algorithm": algorithm,
        "episodes_per_seed": args.episodes,
        "seed_count": args.seed_count,
        "per_seed": runs,
        "summary": summary,
    }
    json_path, csv_path = save_evaluation_report(report, args.output_dir)
    print(json.dumps(report, indent=2))
    print(f"Saved JSON report: {json_path}")
    print(f"Saved per-seed CSV: {csv_path}")


if __name__ == "__main__":
    main()

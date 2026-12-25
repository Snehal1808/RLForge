"""Paired, reproducible sampled-policy comparison for saved checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent
from evaluation.statistical_analysis import mean_confidence_interval
from training.train import evaluate_agent
from training.utils import get_device


METRICS = {
    "success_rate": "stochastic_success_rate",
    "collision_rate": "stochastic_collision_rate",
    "avg_path_length": "stochastic_avg_path_length",
    "eval_reward": "stochastic_eval_reward",
}


def load_agent(checkpoint_path):
    data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg, algorithm = data["config"], data["algorithm"]
    env_cfg = cfg["environment"]
    grid_size = env_cfg["grid_size"]
    state_dim = 4 + grid_size * grid_size
    agent_cfg = {**cfg["agent"], "seed": cfg["seed"]}
    device = get_device(cfg.get("device", "auto"))
    if algorithm == "dqn":
        agent = DQNAgent(state_dim, 4, agent_cfg, device)
    elif algorithm == "double_dqn":
        agent = DoubleDQNAgent(state_dim, 4, agent_cfg, device)
    elif algorithm == "ppo":
        agent = PPOAgent(state_dim, 4, agent_cfg, device)
    else:
        raise ValueError(f"Unsupported checkpoint algorithm: {algorithm}")
    agent.load_state_dict(data["agent"])
    return agent, cfg, algorithm, device


def run_comparison(checkpoints, episodes=100, map_seed_start=9000,
                   map_seed_count=5, action_replicates=5, action_seed_start=50000):
    if len(checkpoints) < 2:
        raise ValueError("Provide at least two checkpoints; the first is the reference.")
    if min(episodes, map_seed_count, action_replicates) < 1:
        raise ValueError("Episode, map-seed, and action-replicate counts must be positive.")

    loaded = []
    for label, path in checkpoints:
        agent, cfg, algorithm, device = load_agent(path)
        if algorithm != "ppo":
            raise ValueError("Phase 6.2 paired sampled-action comparison currently supports PPO checkpoints only.")
        loaded.append({"label": label, "path": path, "agent": agent,
                       "env_cfg": cfg["environment"], "algorithm": algorithm,
                       "device": device})

    # Reward terms may intentionally differ between controlled experiments.
    # Map generation and episode horizon must remain identical for pairing.
    map_keys = ("grid_size", "obstacle_density", "max_steps", "random_map",
                "ensure_path", "randomize_endpoints")
    reference_map = {key: reference_env_value for key, reference_env_value
                     in ((key, loaded[0]["env_cfg"].get(key)) for key in map_keys)}
    for item in loaded[1:]:
        candidate_map = {key: item["env_cfg"].get(key) for key in map_keys}
        if candidate_map != reference_map:
            raise ValueError(
                "Checkpoints must share map-generation settings and max_steps. "
                "Reward settings may differ for controlled reward experiments."
            )

    records = []
    for replicate in range(action_replicates):
        replicate_action_seed = action_seed_start + replicate * 1_000_000
        for map_index in range(map_seed_count):
            map_seed = map_seed_start + map_index * 10000
            episode_action_seed = replicate_action_seed + map_index * episodes
            for item in loaded:
                metrics = evaluate_agent(
                    item["agent"], item["env_cfg"], "ppo", item["device"],
                    episodes=episodes, seed=map_seed, action_seed=episode_action_seed,
                )
                records.append({
                    "checkpoint": item["label"], "checkpoint_path": item["path"],
                    "map_seed": map_seed, "action_replicate": replicate,
                    "action_seed": episode_action_seed, "episodes": episodes,
                    **{name: float(metrics[key]) for name, key in METRICS.items()},
                })

    summary = {}
    for item in loaded:
        rows = [r for r in records if r["checkpoint"] == item["label"]]
        summary[item["label"]] = {
            metric: mean_confidence_interval([r[metric] for r in rows])
            for metric in METRICS
        }

    reference_label = loaded[0]["label"]
    paired = {}
    for item in loaded[1:]:
        label = item["label"]
        paired[label] = {}
        for metric in METRICS:
            deltas = []
            for replicate in range(action_replicates):
                for map_index in range(map_seed_count):
                    map_seed = map_seed_start + map_index * 10000
                    ref_row = next(r for r in records if r["checkpoint"] == reference_label
                                   and r["map_seed"] == map_seed
                                   and r["action_replicate"] == replicate)
                    candidate_row = next(r for r in records if r["checkpoint"] == label
                                         and r["map_seed"] == map_seed
                                         and r["action_replicate"] == replicate)
                    deltas.append(candidate_row[metric] - ref_row[metric])
            paired[label][metric] = mean_confidence_interval(deltas)

    return {
        "method": "paired sampled PPO evaluation with independent per-episode torch.Generator streams",
        "episodes_per_map_seed_per_action_replicate": episodes,
        "map_seed_start": map_seed_start, "map_seed_count": map_seed_count,
        "action_seed_start": action_seed_start, "action_replicates": action_replicates,
        "reference_checkpoint": reference_label,
        "metric_direction": {
            "success_rate": "higher_is_better", "collision_rate": "lower_is_better",
            "avg_path_length": "lower_is_better", "eval_reward": "higher_is_better",
        },
        "summary": summary, "paired_differences_vs_reference": paired,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="Checkpoint as LABEL=PATH. First checkpoint is the reference; repeat this option.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--map-seed-start", type=int, default=9000)
    parser.add_argument("--map-seed-count", type=int, default=5)
    parser.add_argument("--action-replicates", type=int, default=5)
    parser.add_argument("--action-seed-start", type=int, default=50000)
    parser.add_argument("--output", default="outputs/evaluation/phase6_2_paired_comparison.json")
    args = parser.parse_args()
    checkpoints = []
    for value in args.checkpoint:
        if "=" not in value:
            parser.error("Each --checkpoint must use LABEL=PATH")
        label, path = value.split("=", 1)
        if not label.strip() or not path.strip():
            parser.error("Checkpoint labels and paths cannot be empty")
        checkpoints.append((label.strip(), path.strip()))

    report = run_comparison(
        checkpoints, args.episodes, args.map_seed_start, args.map_seed_count,
        args.action_replicates, args.action_seed_start,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    fields = list(report["records"][0])
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["records"])
    print(json.dumps({"summary": report["summary"],
                      "paired_differences_vs_reference": report["paired_differences_vs_reference"],
                      "json": str(output), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()

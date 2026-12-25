import argparse
import json
from collections import Counter

import numpy as np
import torch
from torch.distributions import Categorical

from agents.ppo import PPOAgent
from training.utils import get_device, make_env


def diagnose_ppo_policy(agent, env_cfg, episodes=20, seed=19000):
    """Inspect greedy PPO rollouts for action certainty and position cycles."""
    env = make_env(env_cfg)
    action_counts = Counter()
    entropies, max_probabilities = [], []
    episode_rows = []
    total_steps = total_collisions = total_successes = 0
    total_revisits = total_cycle_steps = 0

    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        visited = {}
        recent_positions = []
        collisions = steps = revisits = cycle_steps = 0
        done = False
        while not done:
            state_tensor = torch.as_tensor(
                state, dtype=torch.float32, device=agent.device
            ).unsqueeze(0)
            with torch.no_grad():
                logits, _ = agent.model(state_tensor)
                distribution = Categorical(logits=logits)
                probabilities = distribution.probs.squeeze(0).cpu().numpy()
                action = int(torch.argmax(logits, dim=-1).item())
                entropy = float(distribution.entropy().item())
            position_before = tuple(env.agent_pos)
            action_counts[action] += 1
            entropies.append(entropy)
            max_probabilities.append(float(np.max(probabilities)))
            next_state, _, terminated, truncated, info = env.step(action)
            position_after = tuple(info["agent_pos"])
            collisions += int(info["collision"])
            steps += 1
            visited[position_after] = visited.get(position_after, 0) + 1
            if visited[position_after] > 1:
                revisits += 1
            recent_positions.append(position_after)
            if len(recent_positions) >= 4:
                if recent_positions[-1] == recent_positions[-3] and recent_positions[-2] == recent_positions[-4]:
                    cycle_steps += 2
            state = next_state
            done = terminated or truncated
        success = int(info.get("success", False))
        total_steps += steps
        total_collisions += collisions
        total_successes += success
        total_revisits += revisits
        total_cycle_steps += cycle_steps
        episode_rows.append({
            "episode": episode + 1,
            "seed": seed + episode,
            "success": success,
            "steps": steps,
            "collisions": collisions,
            "unique_positions": len(visited),
            "position_revisits": revisits,
            "two_position_cycle_steps": cycle_steps,
        })

    env.close()
    action_total = max(1, sum(action_counts.values()))
    return {
        "episodes": episodes,
        "greedy_success_rate": total_successes / max(1, episodes),
        "mean_policy_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "mean_max_action_probability": float(np.mean(max_probabilities)) if max_probabilities else 0.0,
        "action_frequencies": {
            str(action): action_counts[action] / action_total for action in range(4)
        },
        "collision_rate": total_collisions / max(1, total_steps),
        "mean_position_revisits_per_episode": total_revisits / max(1, episodes),
        "mean_two_position_cycle_steps_per_episode": total_cycle_steps / max(1, episodes),
        "per_episode": episode_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Diagnose greedy PPO policy behavior.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=19000)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    data = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if data.get("algorithm") != "ppo":
        parser.error("Policy diagnostics currently support PPO checkpoints only.")
    cfg = data["config"]
    env_cfg = cfg["environment"]
    device = get_device(cfg.get("device", "auto"))
    state_dim = 4 + env_cfg["grid_size"] ** 2
    agent = PPOAgent(state_dim, 4, {**cfg["agent"], "seed": cfg["seed"]}, device)
    agent.load_state_dict(data["agent"])
    report = {
        "checkpoint": args.checkpoint,
        "algorithm": "ppo",
        "policy_mode": "greedy_argmax",
        **diagnose_ppo_policy(agent, env_cfg, args.episodes, args.seed),
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        from pathlib import Path
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        print(f"Saved policy diagnostics: {output}")
    print(rendered)


if __name__ == "__main__":
    main()

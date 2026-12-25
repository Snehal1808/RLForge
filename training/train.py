import argparse, csv, os
import numpy as np
import torch
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent
from buffers.rollout_buffer import RolloutBuffer
from training.utils import load_config, seed_everything, make_env, get_device, save_checkpoint, restore_rng


def _evaluate_policy(agent, env_cfg, algorithm, episodes, seed, deterministic=True, action_seed=None):
    env = make_env({**env_cfg, "random_map": True})
    rewards, lengths, successes, collision_counts = [], [], [], []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total, collisions, info = 0.0, 0, {}
        action_generator = None
        if algorithm == "ppo" and not deterministic and action_seed is not None:
            action_generator = torch.Generator(device=agent.device)
            action_generator.manual_seed(int(action_seed) + ep)
        for t in range(env.max_steps):
            if algorithm == "ppo":
                action = agent.act(
                    state, deterministic=deterministic, generator=action_generator
                )[0]
            else:
                action = agent.act(state, explore=False)
            state, reward, terminated, truncated, info = env.step(action)
            total += reward
            collisions += int(info["collision"])
            if terminated or truncated:
                break
        rewards.append(total)
        lengths.append(t + 1)
        successes.append(int(info.get("success", False)))
        collision_counts.append(collisions)
    env.close()
    total_steps = max(1, sum(lengths))
    return {
        "eval_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)),
        "avg_path_length": float(np.mean(lengths)),
        "collision_rate": float(sum(collision_counts) / total_steps),
    }


def evaluate_agent(agent, env_cfg, algorithm, device, episodes=20, seed=9000, action_seed=None):
    """For PPO, report deterministic and sampled-policy performance separately."""
    deterministic = _evaluate_policy(agent, env_cfg, algorithm, episodes, seed, deterministic=True)
    if algorithm != "ppo":
        return deterministic
    stochastic = _evaluate_policy(
        agent, env_cfg, algorithm, episodes, seed,
        deterministic=False, action_seed=action_seed,
    )
    return {
        **deterministic,
        "stochastic_eval_reward": stochastic["eval_reward"],
        "stochastic_success_rate": stochastic["success_rate"],
        "stochastic_avg_path_length": stochastic["avg_path_length"],
        "stochastic_collision_rate": stochastic["collision_rate"],
    }


def apply_training_curriculum(env, cfg, episode):
    """Set training map difficulty for the next reset; evaluation config is untouched."""
    curriculum = cfg.get("curriculum", {})
    if not curriculum.get("enabled", False):
        return None
    phases = curriculum.get("phases", [])
    for phase in phases:
        if episode < int(phase["until_episode"]):
            density = float(phase["obstacle_density"])
            env.obstacle_density = density
            return density
    if phases:
        density = float(phases[-1]["obstacle_density"])
        env.obstacle_density = density
        return density
    return None


def _checkpoint_score(metrics, algorithm):
    # Prefer success; use reward to distinguish checkpoints when success rates tie.
    if algorithm == "ppo":
        success, reward = metrics["stochastic_success_rate"], metrics["stochastic_eval_reward"]
    else:
        success, reward = metrics["success_rate"], metrics["eval_reward"]
    return float(success * 1_000_000 + reward)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algorithm", choices=["dqn", "double_dqn", "ppo"], required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--resume", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    alg, seed = args.algorithm, cfg["seed"]
    seed_everything(seed)
    env_cfg = cfg["environment"]
    env = make_env(env_cfg)
    device = get_device(cfg.get("device", "auto"))
    acfg = {**cfg["agent"], "seed": seed}
    dim, actions = env.observation_space.shape[0], env.action_space.n
    if alg == "dqn":
        agent = DQNAgent(dim, actions, acfg, device)
    elif alg == "double_dqn":
        agent = DoubleDQNAgent(dim, actions, acfg, device)
    else:
        agent = PPOAgent(dim, actions, acfg, device)

    start_episode, best = 0, -float("inf")
    if args.resume:
        data = torch.load(args.resume, map_location=device, weights_only=False)
        agent.load_state_dict(data["agent"])
        start_episode = int(data["episode"])
        best = float(data.get("best_score", best))
        # Older checkpoints stored only success_rate (0..1), not the composite score.
        if best <= 1.0:
            best = -float("inf")
        restore_rng(data)

    os.makedirs("outputs/logs", exist_ok=True)
    os.makedirs("outputs/checkpoints", exist_ok=True)
    run = cfg.get("run_name", alg)
    log_path = f"outputs/logs/{run}.csv"
    fields = [
        "episode", "algorithm", "reward", "steps", "success", "collisions",
        "loss", "epsilon", "eval_reward", "success_rate", "avg_path_length",
        "collision_rate", "stochastic_eval_reward", "stochastic_success_rate",
        "stochastic_avg_path_length", "stochastic_collision_rate",
        "ppo_policy_loss", "ppo_value_loss", "ppo_entropy", "ppo_approx_kl",
        "ppo_clip_fraction", "ppo_early_stopped",
    ]
    mode = "a" if args.resume and os.path.exists(log_path) else "w"
    with open(log_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if mode == "w":
            writer.writeheader()
        episode = start_episode
        apply_training_curriculum(env, cfg, episode)
        state, _ = env.reset(seed=seed + episode)
        ep_reward = 0.0
        ep_steps = ep_collisions = 0
        ep_losses = []
        rollout = RolloutBuffer() if alg == "ppo" else None
        rollout_steps = int(acfg.get("rollout_steps", 1024))
        last_ppo_loss = ""
        while episode < cfg["episodes"]:
            if alg == "ppo":
                action, logp, value = agent.act(state)
            else:
                action = agent.act(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            episode_end = terminated or truncated
            ep_reward += reward
            ep_steps += 1
            ep_collisions += int(info["collision"])
            if alg == "ppo":
                next_value = 0.0 if terminated else agent.value(next_state)
                rollout.add(state, action, logp, reward, terminated, episode_end, value, next_value)
            else:
                agent.observe(state, action, reward, next_state, terminated, truncated)
                loss = agent.update()
                if loss is not None:
                    ep_losses.append(loss)
            state = next_state
            if episode_end:
                episode += 1
                row = {
                    "episode": episode, "algorithm": alg, "reward": ep_reward,
                    "steps": ep_steps, "success": int(info["success"]),
                    "collisions": ep_collisions,
                    "loss": float(np.mean(ep_losses)) if ep_losses else last_ppo_loss,
                    "epsilon": getattr(agent, "epsilon", ""),
                    "ppo_policy_loss": getattr(agent, "last_update_stats", {}).get("policy_loss", ""),
                    "ppo_value_loss": getattr(agent, "last_update_stats", {}).get("value_loss", ""),
                    "ppo_entropy": getattr(agent, "last_update_stats", {}).get("entropy", ""),
                    "ppo_approx_kl": getattr(agent, "last_update_stats", {}).get("approx_kl", ""),
                    "ppo_clip_fraction": getattr(agent, "last_update_stats", {}).get("clip_fraction", ""),
                    "ppo_early_stopped": getattr(agent, "last_update_stats", {}).get("early_stopped", ""),
                }
                if episode % cfg["eval_interval"] == 0 or episode == cfg["episodes"]:
                    metrics = evaluate_agent(
                        agent, env_cfg, alg, device, cfg["eval_episodes"],
                        seed=100000 + episode * 100,
                    )
                    row.update(metrics)
                    score = _checkpoint_score(metrics, alg)
                    if score > best:
                        best = score
                        save_checkpoint(
                            f"outputs/checkpoints/{run}_best.pt",
                            agent, alg, episode, cfg, best,
                        )
                    if alg == "ppo":
                        print(
                            f"[{alg}] episode {episode}/{cfg['episodes']} | "
                            f"det_success={metrics['success_rate']:.3f} | "
                            f"sampled_success={metrics['stochastic_success_rate']:.3f} | "
                            f"sampled_reward={metrics['stochastic_eval_reward']:.2f}"
                        )
                    else:
                        print(
                            f"[{alg}] episode {episode}/{cfg['episodes']} | "
                            f"success={metrics['success_rate']:.3f} | "
                            f"eval_reward={metrics['eval_reward']:.2f}"
                        )
                save_checkpoint(
                    f"outputs/checkpoints/{run}_latest.pt",
                    agent, alg, episode, cfg, best,
                )
                writer.writerow(row)
                f.flush()
                ep_reward = 0.0
                ep_steps = ep_collisions = 0
                ep_losses = []
                apply_training_curriculum(env, cfg, episode)
                state, _ = env.reset(seed=seed + episode)
            if alg == "ppo" and len(rollout) >= rollout_steps:
                data = rollout.tensors(device, acfg["gamma"], acfg["gae_lambda"])
                last_ppo_loss = agent.update(data)
                rollout.clear()
        if alg == "ppo" and len(rollout):
            data = rollout.tensors(device, acfg["gamma"], acfg["gae_lambda"])
            agent.update(data)
        save_checkpoint(
            f"outputs/checkpoints/{run}_latest.pt",
            agent, alg, episode, cfg, best,
        )
    env.close()
    print("Training complete:", log_path)


if __name__ == "__main__":
    main()

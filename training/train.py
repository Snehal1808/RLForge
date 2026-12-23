import argparse, csv, os
import numpy as np
import torch
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent
from buffers.rollout_buffer import RolloutBuffer
from training.utils import load_config, seed_everything, make_env, get_device, save_checkpoint, load_checkpoint

def evaluate_agent(agent, env_cfg, algorithm, device, episodes=20, seed=9000):
    env = make_env({**env_cfg, "random_map": True})
    rewards, lengths, successes, collisions = [], [], [], []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total, collision_count, info = 0.0, 0, {"success": False}
        for t in range(env.max_steps):
            if algorithm == "ppo":
                action = agent.act(state, deterministic=True)[0]
            else:
                action = agent.act(state, explore=False)
            state, reward, terminated, truncated, info = env.step(action)
            total += reward
            collision_count += int(info["collision"])
            if terminated or truncated:
                break
        rewards.append(total)
        lengths.append(t + 1)
        successes.append(int(info["success"]))
        collisions.append(collision_count)
    env.close()
    return {"eval_reward": float(np.mean(rewards)), "success_rate": float(np.mean(successes)),
            "avg_path_length": float(np.mean(lengths)),
            "collision_rate": float(np.sum(collisions) / max(1, np.sum(lengths)))}

def make_agent(algorithm, env, cfg, device):
    acfg = {**cfg["agent"], "seed": cfg["seed"]}
    state_dim = env.observation_space.shape[0]
    if algorithm == "dqn":
        return DQNAgent(state_dim, env.action_space.n, acfg, device)
    if algorithm == "double_dqn":
        return DoubleDQNAgent(state_dim, env.action_space.n, acfg, device)
    return PPOAgent(state_dim, env.action_space.n, acfg, device)

def evaluate_and_save(agent, env_cfg, algorithm, device, cfg, episode, best, run):
    metrics = evaluate_agent(agent, env_cfg, algorithm, device, cfg["eval_episodes"],
                             seed=100000 + episode * 100)
    if metrics["success_rate"] > best:
        best = metrics["success_rate"]
        save_checkpoint(f"outputs/checkpoints/{run}_best.pt", agent, algorithm, episode, cfg, best)
    print(f"[{algorithm}] episode {episode}/{cfg['episodes']} | "
          f"success={metrics['success_rate']:.3f} | reward={metrics['eval_reward']:.2f}")
    return metrics, best

def train_off_policy(agent, env, cfg, algorithm, run, start_episode=0, best=-float("inf")):
    env_cfg = cfg["environment"]
    path = f"outputs/logs/{run}.csv"
    fields = ["episode","algorithm","reward","steps","success","collisions","loss","epsilon",
              "eval_reward","success_rate","avg_path_length","collision_rate"]
    with open(path, "a" if start_episode else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for ep in range(start_episode, cfg["episodes"]):
            state, _ = env.reset(seed=cfg["seed"] + ep)
            total, collisions, losses, info = 0.0, 0, [], {"success": False}
            for t in range(env.max_steps):
                action = agent.act(state, explore=True)
                next_state, reward, terminated, truncated, info = env.step(action)
                episode_end = terminated or truncated
                total += reward
                collisions += int(info["collision"])
                agent.observe(state, action, reward, next_state, terminated)
                if agent.steps % max(1, cfg["agent"].get("train_frequency", 1)) == 0:
                    loss = agent.update()
                    if loss is not None:
                        losses.append(loss)
                state = next_state
                if episode_end:
                    break
            row = {"episode": ep+1, "algorithm": algorithm, "reward": total, "steps": t+1,
                   "success": int(info["success"]), "collisions": collisions,
                   "loss": float(np.mean(losses)) if losses else "", "epsilon": agent.epsilon}
            if (ep+1) % cfg["eval_interval"] == 0 or ep == cfg["episodes"]-1:
                metrics, best = evaluate_and_save(agent, env_cfg, algorithm, agent.device,
                                                   cfg, ep+1, best, run)
                row.update(metrics)
            writer.writerow(row)
            f.flush()
            if (ep+1) % cfg["eval_interval"] == 0:
                save_checkpoint(f"outputs/checkpoints/{run}_latest.pt", agent, algorithm,
                                ep+1, cfg, best)
    save_checkpoint(f"outputs/checkpoints/{run}_latest.pt", agent, algorithm,
                    cfg["episodes"], cfg, best)

def train_ppo(agent, env, cfg, run, start_episode=0, best=-float("inf")):
    env_cfg, acfg = cfg["environment"], cfg["agent"]
    rollout_steps = int(acfg["rollout_steps"])
    if rollout_steps < 1:
        raise ValueError("agent.rollout_steps must be >= 1")
    path = f"outputs/logs/{run}.csv"
    fields = ["episode","algorithm","reward","steps","success","collisions","loss","epsilon",
              "eval_reward","success_rate","avg_path_length","collision_rate"]
    state, _ = env.reset(seed=cfg["seed"] + start_episode)
    episode = start_episode
    ep_reward, ep_steps, ep_collisions = 0.0, 0, 0
    buffer = RolloutBuffer()
    with open(path, "a" if start_episode else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        while episode < cfg["episodes"]:
            buffer.clear()
            for _ in range(rollout_steps):
                action, log_prob, value = agent.act(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                episode_end = terminated or truncated
                next_value = 0.0 if terminated else agent.value(next_state)
                buffer.add(state, action, log_prob, reward, terminated, episode_end, value, next_value)
                ep_reward += reward
                ep_steps += 1
                ep_collisions += int(info["collision"])
                state = next_state
                if episode_end:
                    episode += 1
                    row = {"episode": episode, "algorithm": "ppo", "reward": ep_reward,
                           "steps": ep_steps, "success": int(info["success"]),
                           "collisions": ep_collisions, "loss": ""}
                    if episode % cfg["eval_interval"] == 0 or episode == cfg["episodes"]:
                        metrics, best = evaluate_and_save(agent, env_cfg, "ppo", agent.device,
                                                           cfg, episode, best, run)
                        row.update(metrics)
                    writer.writerow(row)
                    f.flush()
                    ep_reward, ep_steps, ep_collisions = 0.0, 0, 0
                    if episode < cfg["episodes"]:
                        state, _ = env.reset(seed=cfg["seed"] + episode)
                    if episode >= cfg["episodes"]:
                        break
            if len(buffer):
                data = buffer.tensors(agent.device, acfg["gamma"], acfg["gae_lambda"])
                loss = agent.update(data)
                # Attach the latest rollout loss to the most recent completed episode row
                # via a dedicated update event in the console; CSV episode rewards remain raw.
                print(f"[ppo] rollout update | transitions={len(buffer)} | loss={loss:.5f}")
            if episode and episode % cfg["eval_interval"] == 0:
                save_checkpoint(f"outputs/checkpoints/{run}_latest.pt", agent, "ppo",
                                episode, cfg, best)
    save_checkpoint(f"outputs/checkpoints/{run}_latest.pt", agent, "ppo",
                    cfg["episodes"], cfg, best)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["dqn","double_dqn","ppo"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    algorithm = args.algorithm
    seed_everything(cfg["seed"])
    env = make_env(cfg["environment"])
    device = get_device(cfg.get("device", "auto"))
    agent = make_agent(algorithm, env, cfg, device)
    start_episode, best = 0, -float("inf")
    if args.resume:
        saved = load_checkpoint(args.resume, agent, device)
        start_episode = int(saved["episode"])
        best = float(saved.get("best_score", best))
        print(f"Resuming {algorithm} from episode {start_episode}")
    os.makedirs("outputs/logs", exist_ok=True)
    os.makedirs("outputs/checkpoints", exist_ok=True)
    run = cfg.get("run_name", algorithm)
    if algorithm == "ppo":
        train_ppo(agent, env, cfg, run, start_episode, best)
    else:
        train_off_policy(agent, env, cfg, algorithm, run, start_episode, best)
    env.close()
    print("Training complete. Outputs are under outputs/")

if __name__ == "__main__":
    main()

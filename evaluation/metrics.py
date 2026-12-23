import numpy as np


def summarize_episodes(rewards, lengths, successes, collisions):
    rewards = np.asarray(rewards, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    successes = np.asarray(successes, dtype=float)
    collisions = np.asarray(collisions, dtype=float)
    return {
        "mean_reward": float(rewards.mean()) if rewards.size else float("nan"),
        "std_reward": float(rewards.std()) if rewards.size else float("nan"),
        "success_rate": float(successes.mean()) if successes.size else float("nan"),
        "mean_path_length": float(lengths.mean()) if lengths.size else float("nan"),
        "collision_rate": float(collisions.sum() / max(1.0, lengths.sum())),
    }

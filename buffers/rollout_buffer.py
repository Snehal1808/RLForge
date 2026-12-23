import numpy as np
import torch

class RolloutBuffer:
    """Fixed-horizon on-policy buffer with separate bootstrap and trace masks."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.terminated = []
        self.episode_ends = []
        self.values = []
        self.next_values = []

    def add(self, state, action, log_prob, reward, terminated, episode_end, value, next_value):
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.terminated.append(float(terminated))
        self.episode_ends.append(float(episode_end))
        self.values.append(float(value))
        self.next_values.append(float(next_value))

    def __len__(self):
        return len(self.rewards)

    def tensors(self, device, gamma, gae_lambda):
        rewards = np.asarray(self.rewards, dtype=np.float32)
        terminated = np.asarray(self.terminated, dtype=np.float32)
        episode_ends = np.asarray(self.episode_ends, dtype=np.float32)
        values = np.asarray(self.values, dtype=np.float32)
        next_values = np.asarray(self.next_values, dtype=np.float32)
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            # Bootstrap through time-limit truncations, but not true MDP terminations.
            delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
            # Do not propagate GAE across an episode boundary.
            gae = delta + gamma * gae_lambda * (1.0 - episode_ends[t]) * gae
            advantages[t] = gae
        returns = advantages + values
        return {
            "states": torch.as_tensor(np.asarray(self.states), device=device, dtype=torch.float32),
            "actions": torch.as_tensor(self.actions, device=device, dtype=torch.long),
            "old_log_probs": torch.as_tensor(self.log_probs, device=device, dtype=torch.float32),
            "advantages": torch.as_tensor(advantages, device=device, dtype=torch.float32),
            "returns": torch.as_tensor(returns, device=device, dtype=torch.float32),
        }

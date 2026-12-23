from collections import deque
import random
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity, state_dim):
        self.capacity = int(capacity)
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        i = self.pos
        self.states[i] = state; self.actions[i] = action
        self.rewards[i] = reward; self.next_states[i] = next_state
        self.dones[i] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng=None):
        idx = (rng or np.random.default_rng()).choice(self.size, batch_size, replace=False)
        return (self.states[idx], self.actions[idx], self.rewards[idx],
                self.next_states[idx], self.dones[idx])

    def state_dict(self):
        return {"capacity": self.capacity, "states": self.states, "next_states": self.next_states,
                "actions": self.actions, "rewards": self.rewards, "dones": self.dones,
                "pos": self.pos, "size": self.size}

    def load_state_dict(self, d):
        for k in ["states","next_states","actions","rewards","dones","pos","size"]:
            setattr(self, k, d[k])

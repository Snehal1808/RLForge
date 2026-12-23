import numpy as np
import torch
import torch.nn.functional as F
from networks.q_network import QNetwork
from buffers.replay_buffer import ReplayBuffer

class DQNAgent:
    def __init__(self, state_dim, action_dim, cfg, device):
        self.device = device
        self.action_dim = action_dim
        self.cfg = cfg
        h = cfg.get("hidden_dim", 128)
        self.online = QNetwork(state_dim, action_dim, h).to(device)
        self.target = QNetwork(state_dim, action_dim, h).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg["learning_rate"])
        self.buffer = ReplayBuffer(cfg["replay_capacity"], state_dim)
        self.gamma = cfg["gamma"]
        self.batch_size = cfg["batch_size"]
        self.steps = 0
        self.epsilon = cfg["epsilon_start"]
        self.rng = np.random.default_rng(cfg.get("seed", 42))

    def act(self, state, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_dim))
        with torch.no_grad():
            x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online(x).argmax(dim=1).item())

    def observe(self, state, action, reward, next_state, terminated):
        self.buffer.add(state, action, reward, next_state, terminated)
        self.steps += 1
        start = self.cfg["learning_starts"]
        if self.steps > start:
            frac = min(1.0, (self.steps - start) / max(1, self.cfg["epsilon_decay_steps"]))
            self.epsilon = self.cfg["epsilon_start"] + frac * (self.cfg["epsilon_end"] - self.cfg["epsilon_start"])

    def update(self):
        if self.buffer.size < max(self.batch_size, self.cfg["learning_starts"]):
            return None
        s, a, r, ns, terminated = self.buffer.sample(self.batch_size, self.rng)
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        r = torch.as_tensor(r, device=self.device)
        ns = torch.as_tensor(ns, device=self.device)
        terminated = torch.as_tensor(terminated, device=self.device)
        q = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target = r + self.gamma * (1 - terminated) * self.target(ns).max(1).values
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.get("gradient_clip", 10.0))
        self.optimizer.step()
        if self.steps % self.cfg["target_update_interval"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def state_dict(self):
        return {"online": self.online.state_dict(), "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(), "buffer": self.buffer.state_dict(),
                "steps": self.steps, "epsilon": self.epsilon,
                "numpy_rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, data):
        self.online.load_state_dict(data["online"])
        self.target.load_state_dict(data["target"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.buffer.load_state_dict(data["buffer"])
        self.steps = data["steps"]
        self.epsilon = data["epsilon"]
        if "numpy_rng_state" in data:
            self.rng.bit_generator.state = data["numpy_rng_state"]

import torch
import torch.nn.functional as F
from agents.dqn import DQNAgent

class DoubleDQNAgent(DQNAgent):
    """Online network selects the next action; target network evaluates it."""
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
            next_actions = self.online(ns).argmax(dim=1)
            next_q = self.target(ns).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = r + self.gamma * (1 - terminated) * next_q
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.get("gradient_clip", 10.0))
        self.optimizer.step()
        if self.steps % self.cfg["target_update_interval"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

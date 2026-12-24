import torch
import torch.nn.functional as F
from agents.dqn import DQNAgent


class DoubleDQNAgent(DQNAgent):
    """Double DQN: online network selects; target network evaluates."""
    def update(self):
        if self.buffer.size < max(self.batch_size, self.cfg["learning_starts"]):
            return None
        train_frequency = max(1, int(self.cfg.get("train_frequency", 1)))
        if self.steps % train_frequency != 0:
            return None

        states, actions, rewards, next_states, terminated = self.buffer.sample(
            self.batch_size, self.rng
        )
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device)
        rewards = torch.as_tensor(rewards, device=self.device)
        next_states = torch.as_tensor(next_states, device=self.device)
        terminated = torch.as_tensor(terminated, device=self.device)

        q_values = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = self.online(next_states).argmax(1)
            next_q = self.target(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            targets = rewards + self.gamma * (1 - terminated) * next_q

        loss = F.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.online.parameters(), self.cfg.get("gradient_clip", 10.0)
        )
        self.optimizer.step()
        self.gradient_steps += 1

        target_interval = max(1, int(self.cfg["target_update_interval"]))
        if self.gradient_steps % target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

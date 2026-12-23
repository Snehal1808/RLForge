import numpy as np
import torch

class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.states=[]; self.actions=[]; self.log_probs=[]; self.rewards=[]
        self.dones=[]; self.values=[]; self.next_values=[]

    def add(self, state, action, log_prob, reward, done, value, next_value):
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(int(action)); self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward)); self.dones.append(float(done))
        self.values.append(float(value)); self.next_values.append(float(next_value))

    def tensors(self, device, gamma, gae_lambda):
        rewards=np.asarray(self.rewards, np.float32)
        dones=np.asarray(self.dones, np.float32)
        values=np.asarray(self.values, np.float32)
        next_values=np.asarray(self.next_values, np.float32)
        advantages=np.zeros_like(rewards); gae=0.0
        for t in reversed(range(len(rewards))):
            nonterminal=1.0-dones[t]
            delta=rewards[t]+gamma*next_values[t]*nonterminal-values[t]
            gae=delta+gamma*gae_lambda*nonterminal*gae
            advantages[t]=gae
        returns=advantages+values
        return {
            "states":torch.as_tensor(np.asarray(self.states),device=device),
            "actions":torch.as_tensor(self.actions,device=device,dtype=torch.long),
            "old_log_probs":torch.as_tensor(self.log_probs,device=device,dtype=torch.float32),
            "advantages":torch.as_tensor(advantages,device=device),
            "returns":torch.as_tensor(returns,device=device)
        }

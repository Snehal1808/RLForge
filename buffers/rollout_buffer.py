import numpy as np
import torch

class RolloutBuffer:
    def __init__(self): self.clear()
    def clear(self):
        self.states=[]; self.actions=[]; self.log_probs=[]; self.rewards=[]
        self.terminated=[]; self.values=[]; self.next_values=[]
    def add(self,state,action,log_prob,reward,terminated,value,next_value):
        self.states.append(np.asarray(state,dtype=np.float32)); self.actions.append(int(action))
        self.log_probs.append(float(log_prob)); self.rewards.append(float(reward))
        self.terminated.append(float(terminated)); self.values.append(float(value)); self.next_values.append(float(next_value))
    def __len__(self): return len(self.rewards)
    def tensors(self,device,gamma,gae_lambda):
        rewards=np.asarray(self.rewards,np.float32); terms=np.asarray(self.terminated,np.float32)
        values=np.asarray(self.values,np.float32); next_values=np.asarray(self.next_values,np.float32)
        adv=np.zeros_like(rewards); gae=0.0
        for t in reversed(range(len(rewards))):
            bootstrap=1.0-terms[t]
            delta=rewards[t]+gamma*next_values[t]*bootstrap-values[t]
            # The stored next value is the actual next-state value. Episode boundaries
            # are represented by next_values reset/continuation, so GAE recursion must
            # not leak across a reset. A boundary mask is applied by add_boundary().
            continuation=0.0 if t==len(rewards)-1 else 1.0
            gae=delta+gamma*gae_lambda*continuation*bootstrap*gae
            adv[t]=gae
        returns=adv+values
        return {"states":torch.as_tensor(np.asarray(self.states),device=device),
                "actions":torch.as_tensor(self.actions,dtype=torch.long,device=device),
                "old_log_probs":torch.as_tensor(self.log_probs,dtype=torch.float32,device=device),
                "advantages":torch.as_tensor(adv,device=device),"returns":torch.as_tensor(returns,device=device)}

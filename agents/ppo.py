import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from networks.actor_critic import ActorCritic

class PPOAgent:
    def __init__(self,state_dim,action_dim,cfg,device):
        self.device=device; self.cfg=cfg
        self.model=ActorCritic(state_dim,action_dim,cfg.get("hidden_dim",128)).to(device)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=cfg["learning_rate"])

    @torch.no_grad()
    def act(self,state,deterministic=False):
        x=torch.as_tensor(state,dtype=torch.float32,device=self.device).unsqueeze(0)
        logits,value=self.model(x); dist=Categorical(logits=logits)
        action=logits.argmax(-1) if deterministic else dist.sample()
        return int(action.item()),float(dist.log_prob(action).item()),float(value.item())

    @torch.no_grad()
    def value(self,state):
        x=torch.as_tensor(state,dtype=torch.float32,device=self.device).unsqueeze(0)
        return float(self.model(x)[1].item())

    def update(self,data):
        adv=data["advantages"]
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        n=len(adv); mb=min(self.cfg["minibatch_size"],n); losses=[]
        for _ in range(self.cfg["update_epochs"]):
            idx=torch.randperm(n,device=self.device)
            for start in range(0,n,mb):
                b=idx[start:start+mb]
                logits,values=self.model(data["states"][b])
                dist=Categorical(logits=logits); logp=dist.log_prob(data["actions"][b])
                ratio=(logp-data["old_log_probs"][b]).exp()
                policy=-torch.minimum(ratio*adv[b],torch.clamp(ratio,1-self.cfg["clip_coef"],1+self.cfg["clip_coef"])*adv[b]).mean()
                value_loss=F.mse_loss(values,data["returns"][b]); entropy=dist.entropy().mean()
                loss=policy+self.cfg["value_coef"]*value_loss-self.cfg["entropy_coef"]*entropy
                self.optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.cfg.get("gradient_clip",0.5))
                self.optimizer.step(); losses.append(float(loss.item()))
        return float(sum(losses)/max(1,len(losses)))

    def state_dict(self): return {"model":self.model.state_dict(),"optimizer":self.optimizer.state_dict()}
    def load_state_dict(self,d):
        self.model.load_state_dict(d["model"]); self.optimizer.load_state_dict(d["optimizer"])

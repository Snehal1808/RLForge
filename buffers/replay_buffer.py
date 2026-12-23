import numpy as np

class ReplayBuffer:
    """Replay memory that distinguishes MDP termination from time-limit truncation."""
    def __init__(self, capacity, state_dim):
        self.capacity=int(capacity)
        self.states=np.zeros((capacity,state_dim),np.float32)
        self.next_states=np.zeros((capacity,state_dim),np.float32)
        self.actions=np.zeros(capacity,np.int64)
        self.rewards=np.zeros(capacity,np.float32)
        self.terminated=np.zeros(capacity,np.float32)
        self.pos=0; self.size=0

    def add(self,state,action,reward,next_state,terminated):
        i=self.pos
        self.states[i]=state; self.actions[i]=action; self.rewards[i]=reward
        self.next_states[i]=next_state; self.terminated[i]=float(terminated)
        self.pos=(i+1)%self.capacity; self.size=min(self.size+1,self.capacity)

    def sample(self,batch_size,rng=None):
        if self.size<batch_size: raise ValueError("Not enough samples in replay buffer")
        idx=(rng or np.random.default_rng()).choice(self.size,batch_size,replace=False)
        return self.states[idx],self.actions[idx],self.rewards[idx],self.next_states[idx],self.terminated[idx]

    def state_dict(self):
        return {k:getattr(self,k) for k in ("capacity","states","next_states","actions","rewards","terminated","pos","size")}

    def load_state_dict(self,d):
        if int(d["capacity"])!=self.capacity: raise ValueError("Replay buffer capacity mismatch")
        for k in ("states","next_states","actions","rewards","terminated","pos","size"): setattr(self,k,d[k])

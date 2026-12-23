import torch
from agents.ppo import PPOAgent
from buffers.rollout_buffer import RolloutBuffer

def test_ppo_deterministic_action_is_repeatable():
    cfg={"learning_rate":3e-4,"hidden_dim":32,"minibatch_size":4,"update_epochs":1,
         "clip_coef":0.2,"value_coef":0.5,"entropy_coef":0.01}
    agent=PPOAgent(8,4,cfg,torch.device("cpu"))
    state=[0.0]*8
    assert agent.act(state,deterministic=True)[0] == agent.act(state,deterministic=True)[0]

def test_ppo_rollout_shapes_and_update():
    cfg={"learning_rate":3e-4,"hidden_dim":32,"minibatch_size":4,"update_epochs":1,
         "clip_coef":0.2,"value_coef":0.5,"entropy_coef":0.01,"gradient_clip":0.5}
    agent=PPOAgent(8,4,cfg,torch.device("cpu"))
    buffer=RolloutBuffer()
    for i in range(8):
        state=[float(i)]*8
        action,logp,value=agent.act(state)
        buffer.add(state,action,logp,1.0,False,False,value,0.5)
    batch=buffer.tensors(torch.device("cpu"),0.99,0.95)
    assert batch["states"].shape==(8,8)
    assert batch["actions"].shape==(8,)
    assert isinstance(agent.update(batch),float)

import os, random
import numpy as np
import torch
import yaml
from environments.gridworld import GridWorldEnv

def load_config(path):
    with open(path,encoding="utf-8") as f: return yaml.safe_load(f)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def make_env(cfg):
    return GridWorldEnv(**cfg)

def get_device(name):
    if name=="auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

def save_checkpoint(path,agent,algorithm,episode,config,best_score):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    payload={"algorithm":algorithm,"episode":episode,"config":config,"best_score":best_score,
             "agent":agent.state_dict()}
    torch.save(payload,path)

def load_checkpoint(path,agent,map_location):
    data=torch.load(path,map_location=map_location,weights_only=False)
    agent.load_state_dict(data["agent"])
    return data

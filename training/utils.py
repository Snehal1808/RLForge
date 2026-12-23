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

def make_env(cfg): return GridWorldEnv(**cfg)

def get_device(name):
    if name=="auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

def save_checkpoint(path,agent,algorithm,episode,config,best_score):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    payload={"algorithm":algorithm,"episode":episode,"config":config,"best_score":best_score,
             "agent":agent.state_dict(),"python_rng":random.getstate(),
             "numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),
             "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    torch.save(payload,path)

def restore_rng(data):
    if "python_rng" in data: random.setstate(data["python_rng"])
    if "numpy_rng" in data: np.random.set_state(data["numpy_rng"])
    if "torch_rng" in data: torch.set_rng_state(data["torch_rng"])
    if torch.cuda.is_available() and data.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(data["cuda_rng"])

def load_checkpoint(path,agent,map_location):
    data=torch.load(path,map_location=map_location,weights_only=False)
    agent.load_state_dict(data["agent"]); restore_rng(data)
    return data

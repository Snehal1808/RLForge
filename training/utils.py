import os, random
import numpy as np
import torch
import yaml
from environments.gridworld import GridWorldEnv

def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_env(cfg):
    return GridWorldEnv(**cfg)

def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

def rng_state(agent=None):
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if agent is not None and hasattr(agent, "rng"):
        state["agent_numpy"] = agent.rng.bit_generator.state
    return state

def restore_rng_state(state, agent=None):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    if agent is not None and hasattr(agent, "rng") and "agent_numpy" in state:
        agent.rng.bit_generator.state = state["agent_numpy"]

def save_checkpoint(path, agent, algorithm, episode, config, best_score):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"algorithm": algorithm, "episode": episode, "config": config,
                "best_score": best_score, "agent": agent.state_dict(),
                "rng_state": rng_state(agent)}, path)

def load_checkpoint(path, agent, map_location):
    data = torch.load(path, map_location=map_location, weights_only=False)
    agent.load_state_dict(data["agent"])
    restore_rng_state(data.get("rng_state"), agent)
    return data

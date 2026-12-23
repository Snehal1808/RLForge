import argparse, torch, json
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent
from training.train import evaluate_agent
from training.utils import get_device

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--episodes",type=int,default=200)
    args=p.parse_args()
    data=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    cfg=data["config"]; alg=data["algorithm"]; env_cfg=cfg["environment"]; acfg={**cfg["agent"],"seed":cfg["seed"]}
    device=get_device(cfg.get("device","auto")); n=env_cfg["grid_size"]; state_dim=4+n*n
    if alg=="dqn": agent=DQNAgent(state_dim,4,acfg,device)
    elif alg=="double_dqn": agent=DoubleDQNAgent(state_dim,4,acfg,device)
    else: agent=PPOAgent(state_dim,4,acfg,device)
    agent.load_state_dict(data["agent"])
    print(json.dumps(evaluate_agent(agent,env_cfg,alg,device,args.episodes),indent=2))
if __name__=="__main__": main()

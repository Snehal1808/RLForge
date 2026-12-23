import argparse, csv, os
import numpy as np
import torch
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent
from buffers.rollout_buffer import RolloutBuffer
from training.utils import load_config, seed_everything, make_env, get_device, save_checkpoint

def evaluate_agent(agent, env_cfg, algorithm, device, episodes=20, seed=9000):
    env=make_env({**env_cfg,"random_map":True})
    rewards=[]; lengths=[]; successes=[]; collisions=[]
    for ep in range(episodes):
        state,_=env.reset(seed=seed+ep); total=0; col=0
        for t in range(env.max_steps):
            if algorithm=="ppo": action=agent.act(state)[0]
            else: action=agent.act(state,explore=False)
            state,r,term,trunc,info=env.step(action); total+=r; col+=int(info["collision"])
            if term or trunc: break
        rewards.append(total); lengths.append(t+1); successes.append(int(info["success"])); collisions.append(col)
    env.close()
    return {"eval_reward":float(np.mean(rewards)),"success_rate":float(np.mean(successes)),
            "avg_path_length":float(np.mean(lengths)),"collision_rate":float(np.sum(collisions)/max(1,np.sum(lengths)))}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--algorithm",choices=["dqn","double_dqn","ppo"],required=True)
    p.add_argument("--config",required=True); p.add_argument("--resume",default=None)
    args=p.parse_args()
    cfg=load_config(args.config); alg=args.algorithm
    seed=cfg["seed"]; seed_everything(seed)
    env_cfg=cfg["environment"]; env=make_env(env_cfg)
    device=get_device(cfg.get("device","auto"))
    acfg={**cfg["agent"],"seed":seed}
    if alg=="dqn": agent=DQNAgent(env.observation_space.shape[0],env.action_space.n,acfg,device)
    elif alg=="double_dqn": agent=DoubleDQNAgent(env.observation_space.shape[0],env.action_space.n,acfg,device)
    else: agent=PPOAgent(env.observation_space.shape[0],env.action_space.n,acfg,device)
    start_episode=0; best=-float("inf")
    if args.resume:
        data=torch.load(args.resume,map_location=device,weights_only=False)
        agent.load_state_dict(data["agent"]); start_episode=int(data["episode"]); best=float(data.get("best_score",best))
    os.makedirs("outputs/logs",exist_ok=True); os.makedirs("outputs/checkpoints",exist_ok=True)
    run=cfg.get("run_name",alg); log_path=f"outputs/logs/{run}.csv"
    write_header=not os.path.exists(log_path) or not args.resume
    with open(log_path,"a" if args.resume else "w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["episode","algorithm","reward","steps","success","collisions","loss","epsilon","eval_reward","success_rate","avg_path_length","collision_rate"])
        if write_header: writer.writeheader()
        for ep in range(start_episode,cfg["episodes"]):
            state,_=env.reset(seed=seed+ep); total=0; losses=[]; collisions=0
            if alg=="ppo": buf=RolloutBuffer()
            for t in range(env.max_steps):
                if alg=="ppo":
                    action,logp,value=agent.act(state)
                else: action=agent.act(state,explore=True)
                ns,reward,terminated,truncated,info=env.step(action)
                done=terminated or truncated; total+=reward; collisions+=int(info["collision"])
                if alg=="ppo":
                    with torch.no_grad():
                        x=torch.as_tensor(ns,dtype=torch.float32,device=device).unsqueeze(0)
                        _,nv=agent.model(x); next_value=float(nv.item()) if not done else 0.0
                    buf.add(state,action,logp,reward,done,value,next_value)
                else:
                    agent.observe(state,action,reward,ns,done)
                    loss=agent.update()
                    if loss is not None: losses.append(loss)
                state=ns
                if done: break
            if alg=="ppo" and len(buf.rewards):
                data=buf.tensors(device,acfg["gamma"],acfg["gae_lambda"])
                losses.append(agent.update(data))
            row={"episode":ep+1,"algorithm":alg,"reward":total,"steps":t+1,
                 "success":int(info["success"]),"collisions":collisions,
                 "loss":float(np.mean(losses)) if losses else "",
                 "epsilon":getattr(agent,"epsilon","")}
            if (ep+1)%cfg["eval_interval"]==0 or ep==cfg["episodes"]-1:
                metrics=evaluate_agent(agent,env_cfg,alg,device,cfg["eval_episodes"],seed=100000+ep*100)
                row.update(metrics)
                if metrics["success_rate"]>best:
                    best=metrics["success_rate"]
                    save_checkpoint(f"outputs/checkpoints/{run}_best.pt",agent,alg,ep+1,cfg,best)
                print(f"[{alg}] episode {ep+1}/{cfg['episodes']} | success={metrics['success_rate']:.3f} | reward={metrics['eval_reward']:.2f}")
            writer.writerow(row); f.flush()
            if (ep+1)%cfg["eval_interval"]==0:
                save_checkpoint(f"outputs/checkpoints/{run}_latest.pt",agent,alg,ep+1,cfg,best)
    save_checkpoint(f"outputs/checkpoints/{run}_latest.pt",agent,alg,cfg["episodes"],cfg,best)
    env.close()
    print("Training complete. Logs:",log_path)

if __name__=="__main__": main()

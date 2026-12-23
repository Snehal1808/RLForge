import argparse, csv, os
import numpy as np
import torch
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent
from buffers.rollout_buffer import RolloutBuffer
from training.utils import load_config, seed_everything, make_env, get_device, save_checkpoint, restore_rng

def evaluate_agent(agent,env_cfg,algorithm,device,episodes=20,seed=9000):
    env=make_env({**env_cfg,"random_map":True})
    rewards=[]; lengths=[]; successes=[]; collision_counts=[]; steps_total=0
    for ep in range(episodes):
        state,_=env.reset(seed=seed+ep); total=0; collisions=0; info={}
        for t in range(env.max_steps):
            action=agent.act(state,explore=False) if algorithm!="ppo" else agent.act(state,deterministic=True)[0]
            state,r,term,trunc,info=env.step(action); total+=r; collisions+=int(info["collision"])
            if term or trunc: break
        rewards.append(total); lengths.append(t+1); successes.append(int(info.get("success",False)))
        collision_counts.append(collisions); steps_total+=t+1
    env.close()
    return {"eval_reward":float(np.mean(rewards)),"success_rate":float(np.mean(successes)),
            "avg_path_length":float(np.mean(lengths)),
            "collision_rate":float(np.sum(collision_counts)/max(1,steps_total))}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--algorithm",choices=["dqn","double_dqn","ppo"],required=True)
    p.add_argument("--config",required=True); p.add_argument("--resume",default=None)
    args=p.parse_args()
    cfg=load_config(args.config); alg=args.algorithm; seed=cfg["seed"]
    seed_everything(seed); env_cfg=cfg["environment"]; env=make_env(env_cfg)
    device=get_device(cfg.get("device","auto")); acfg={**cfg["agent"],"seed":seed}
    dim=env.observation_space.shape[0]; actions=env.action_space.n
    if alg=="dqn": agent=DQNAgent(dim,actions,acfg,device)
    elif alg=="double_dqn": agent=DoubleDQNAgent(dim,actions,acfg,device)
    else: agent=PPOAgent(dim,actions,acfg,device)
    start_episode=0; best=-float("inf")
    if args.resume:
        data=torch.load(args.resume,map_location=device,weights_only=False)
        agent.load_state_dict(data["agent"]); start_episode=int(data["episode"]); best=float(data.get("best_score",best))
        restore_rng(data)
    os.makedirs("outputs/logs",exist_ok=True); os.makedirs("outputs/checkpoints",exist_ok=True)
    run=cfg.get("run_name",alg); log_path=f"outputs/logs/{run}.csv"
    fields=["episode","algorithm","reward","steps","success","collisions","loss","epsilon",
            "eval_reward","success_rate","avg_path_length","collision_rate"]
    mode="a" if args.resume and os.path.exists(log_path) else "w"
    with open(log_path,mode,newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if mode=="w": writer.writeheader()
        episode=start_episode; state,_=env.reset(seed=seed+episode); ep_reward=0.; ep_steps=0; ep_collisions=0
        ep_losses=[]; rollout=RolloutBuffer() if alg=="ppo" else None
        total_steps=0; rollout_steps=int(acfg.get("rollout_steps",1024))
        while episode<cfg["episodes"]:
            if alg=="ppo":
                action,logp,value=agent.act(state)
            else: action=agent.act(state,explore=True)
            next_state,reward,terminated,truncated,info=env.step(action)
            episode_end=terminated or truncated
            ep_reward+=reward; ep_steps+=1; ep_collisions+=int(info["collision"]); total_steps+=1
            if alg=="ppo":
                next_value=0.0 if terminated else agent.value(next_state)
                rollout.add(state,action,logp,reward,terminated,episode_end,value,next_value)
            else:
                agent.observe(state,action,reward,next_state,terminated,truncated)
                loss=agent.update()
                if loss is not None: ep_losses.append(loss)
            state=next_state
            if episode_end:
                episode+=1
                row={"episode":episode,"algorithm":alg,"reward":ep_reward,"steps":ep_steps,
                     "success":int(info["success"]),"collisions":ep_collisions,
                     "loss":float(np.mean(ep_losses)) if ep_losses else "",
                     "epsilon":getattr(agent,"epsilon","")}
                if episode%cfg["eval_interval"]==0 or episode==cfg["episodes"]:
                    metrics=evaluate_agent(agent,env_cfg,alg,device,cfg["eval_episodes"],seed=100000+episode*100)
                    row.update(metrics)
                    if metrics["success_rate"]>best:
                        best=metrics["success_rate"]
                        save_checkpoint(f"outputs/checkpoints/{run}_best.pt",agent,alg,episode,cfg,best)
                    print(f"[{alg}] episode {episode}/{cfg['episodes']} | success={metrics['success_rate']:.3f} | eval_reward={metrics['eval_reward']:.2f}")
                writer.writerow(row); f.flush()
                ep_reward=0.; ep_steps=0; ep_collisions=0; ep_losses=[]
                state,_=env.reset(seed=seed+episode)
            if alg=="ppo" and len(rollout)>=rollout_steps:
                data=rollout.tensors(device,acfg["gamma"],acfg["gae_lambda"])
                loss=agent.update(data); rollout.clear()
                if episode>0: ep_losses.append(loss)
            if alg!="ppo" and episode>0 and episode%cfg["eval_interval"]==0 and ep_steps==0:
                save_checkpoint(f"outputs/checkpoints/{run}_latest.pt",agent,alg,episode,cfg,best)
        if alg=="ppo" and len(rollout):
            data=rollout.tensors(device,acfg["gamma"],acfg["gae_lambda"])
            agent.update(data)
        save_checkpoint(f"outputs/checkpoints/{run}_latest.pt",agent,alg,episode,cfg,best)
    env.close(); print("Training complete:",log_path)

if __name__=="__main__": main()

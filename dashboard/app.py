import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
import torch
import plotly.express as px
from environments.gridworld import GridWorldEnv
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent

st.set_page_config(page_title="RLForge",page_icon="🧭",layout="wide")
st.title("🧭 RLForge")
st.caption("Deep Reinforcement Learning for Autonomous Navigation")
root=Path(__file__).resolve().parents[1]
ckpt_dir=root/"outputs"/"checkpoints"; log_dir=root/"outputs"/"logs"
checkpoints=sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
logs=sorted(log_dir.glob("*.csv")) if log_dir.exists() else []
with st.sidebar:
    st.header("Simulation settings")
    grid_size=st.slider("Grid size",6,20,10)
    density=st.slider("Obstacle density",0.0,0.4,0.18,0.02)
    max_steps=st.slider("Maximum steps",50,500,200,10)
    selected=st.selectbox("Trained checkpoint",[str(p) for p in checkpoints]) if checkpoints else None
    seed=st.number_input("Map seed",min_value=0,value=123,step=1)
tab1,tab2,tab3=st.tabs(["Overview","Agent simulator","Experiment analytics"])
with tab1:
    st.subheader("Research platform")
    st.markdown("Train and compare **DQN**, **Double DQN**, and **PPO** agents in configurable grid-world navigation tasks.")
    a,b,c=st.columns(3); a.metric("Algorithms","3"); b.metric("Saved checkpoints",len(checkpoints)); c.metric("Experiment logs",len(logs))
    st.info("Train in Colab or locally. The dashboard loads saved checkpoints; it does not start training jobs.")
with tab2:
    st.subheader("Run a trained agent")
    if not selected: st.warning("No checkpoints found. Train an agent first and place its checkpoint in outputs/checkpoints/.")
    elif st.button("Run one episode",type="primary"):
        data=torch.load(selected,map_location="cpu",weights_only=False)
        cfg=data["config"]; alg=data["algorithm"]; acfg={**cfg["agent"],"seed":cfg["seed"]}
        expected=cfg["environment"]["grid_size"]
        if grid_size!=expected: st.error(f"This checkpoint expects a {expected}x{expected} grid. Set Grid size to {expected}.")
        else:
            dim=4+grid_size*grid_size
            if alg=="dqn": agent=DQNAgent(dim,4,acfg,torch.device("cpu"))
            elif alg=="double_dqn": agent=DoubleDQNAgent(dim,4,acfg,torch.device("cpu"))
            else: agent=PPOAgent(dim,4,acfg,torch.device("cpu"))
            agent.load_state_dict(data["agent"])
            env=GridWorldEnv(grid_size=grid_size,obstacle_density=density,max_steps=max_steps,
                             random_map=True,ensure_path=True,render_mode="rgb_array")
            state,_=env.reset(seed=int(seed)); frames=[]; total=0; collisions=0; info={}
            for _ in range(max_steps):
                action=agent.act(state,explore=False) if alg!="ppo" else agent.act(state,deterministic=True)[0]
                state,reward,term,trunc,info=env.step(action)
                total+=reward; collisions+=int(info["collision"]); frames.append(env.render())
                if term or trunc: break
            st.image(frames,caption="Agent trajectory",width=420)
            x,y,z=st.columns(3); x.metric("Reward",f"{total:.1f}"); y.metric("Steps",len(frames)); z.metric("Collisions",collisions)
            st.success("Goal reached" if info.get("success") else "Episode ended without reaching the goal")
with tab3:
    st.subheader("Training history")
    if logs:
        chosen=st.selectbox("Select experiment log",[str(p) for p in logs]); df=pd.read_csv(chosen)
        if "episode" in df and "reward" in df: st.plotly_chart(px.line(df,x="episode",y="reward",title="Episode reward"),use_container_width=True)
        if "success_rate" in df:
            ev=df.dropna(subset=["success_rate"])
            if len(ev): st.plotly_chart(px.line(ev,x="episode",y="success_rate",title="Evaluation success rate"),use_container_width=True)
        st.dataframe(df.tail(30),use_container_width=True)
    else: st.info("No CSV logs found in outputs/logs/.")

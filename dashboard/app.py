import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
import numpy as np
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
ckpt_dir=root/"outputs"/"checkpoints"
log_dir=root/"outputs"/"logs"
checkpoints=sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
logs=sorted(log_dir.glob("*.csv")) if log_dir.exists() else []

with st.sidebar:
    st.header("Simulation settings")
    grid_size=st.slider("Grid size",6,20,10)
    density=st.slider("Obstacle density",0.0,0.4,0.18,0.02)
    max_steps=st.slider("Maximum steps",50,500,200,10)
    st.divider()
    selected=st.selectbox("Trained checkpoint",[str(p) for p in checkpoints],index=0) if checkpoints else None
    seed=st.number_input("Map seed",min_value=0,value=123,step=1)

tab1,tab2,tab3=st.tabs(["Overview","Agent simulator","Experiment analytics"])
with tab1:
    st.subheader("Research platform")
    st.markdown("Train and compare **DQN**, **Double DQN**, and **PPO** agents in configurable grid-world navigation tasks.")
    c1,c2,c3=st.columns(3)
    c1.metric("Algorithms","3"); c2.metric("Saved checkpoints",len(checkpoints)); c3.metric("Experiment logs",len(logs))
    st.info("Train in Colab or locally using the scripts in `training/`. The dashboard loads saved checkpoints; it does not start expensive training jobs.")
with tab2:
    st.subheader("Run a trained agent")
    if not selected:
        st.warning("No checkpoints found. Train an agent first, then place its checkpoint in outputs/checkpoints/.")
    else:
        if st.button("Run one episode",type="primary"):
            data=torch.load(selected,map_location="cpu",weights_only=False)
            cfg=data["config"]; alg=data["algorithm"]; acfg={**cfg["agent"],"seed":cfg["seed"]}
            n=grid_size; state_dim=4+n*n
            if alg=="dqn": agent=DQNAgent(state_dim,4,acfg,torch.device("cpu"))
            elif alg=="double_dqn": agent=DoubleDQNAgent(state_dim,4,acfg,torch.device("cpu"))
            else: agent=PPOAgent(state_dim,4,acfg,torch.device("cpu"))
            # A checkpoint's network input size must match the selected grid size.
            saved_n=cfg["environment"]["grid_size"]
            if saved_n!=grid_size:
                st.error(f"This checkpoint expects a {saved_n}x{saved_n} grid. Set Grid size to {saved_n}.")
            else:
                agent.load_state_dict(data["agent"])
                env=GridWorldEnv(grid_size=grid_size,obstacle_density=density,max_steps=max_steps,random_map=True,ensure_path=True,render_mode="rgb_array")
                state,_=env.reset(seed=int(seed)); frames=[]; total=0; collisions=0
                for _ in range(max_steps):
                    action=agent.act(state,explore=False) if alg!="ppo" else agent.act(state,deterministic=True)[0]
                    state,r,term,trunc,info=env.step(action); total+=r; collisions+=int(info["collision"])
                    frames.append(env.render())
                    if term or trunc: break
                st.image(frames,caption="Agent trajectory (frames)",width=420)
                a,b,c=st.columns(3); a.metric("Reward",f"{total:.1f}"); b.metric("Steps",len(frames)); c.metric("Collisions",collisions)
                st.success("Goal reached" if info["success"] else "Episode ended without reaching the goal")
with tab3:
    st.subheader("Training history")
    if logs:
        chosen=st.selectbox("Select experiment log",[str(p) for p in logs])
        df=pd.read_csv(chosen)
        if "episode" in df and "reward" in df:
            st.plotly_chart(px.line(df,x="episode",y="reward",title="Episode reward"),use_container_width=True)
        if "success_rate" in df:
            ev=df.dropna(subset=["success_rate"])
            if len(ev): st.plotly_chart(px.line(ev,x="episode",y="success_rate",title="Evaluation success rate"),use_container_width=True)
        st.dataframe(df.tail(30),use_container_width=True)
    else: st.info("No CSV logs found in outputs/logs/.")

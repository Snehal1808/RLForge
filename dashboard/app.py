import io
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.ppo import PPOAgent
from environments.gridworld import GridWorldEnv
from evaluation.policy_diagnostics import diagnose_ppo_policy
from evaluation.reporting import save_evaluation_report
from training.train import evaluate_agent

st.set_page_config(page_title="RLForge", page_icon="🧭", layout="wide")
st.title("🧭 RLForge")
st.caption("Deep Reinforcement Learning for Autonomous Navigation")

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
LOG_DIR = ROOT / "outputs" / "logs"
EVALUATION_DIR = ROOT / "outputs" / "evaluation"


def load_checkpoint(uploaded_file=None, selected_path=None):
    if uploaded_file is not None:
        uploaded_file.seek(0)
        return torch.load(io.BytesIO(uploaded_file.getvalue()), map_location="cpu", weights_only=False)
    if selected_path:
        return torch.load(selected_path, map_location="cpu", weights_only=False)
    return None


def build_agent(checkpoint):
    cfg = checkpoint["config"]
    algorithm = checkpoint["algorithm"]
    env_cfg = cfg["environment"]
    state_dim = 4 + env_cfg["grid_size"] ** 2
    agent_cfg = {**cfg["agent"], "seed": cfg["seed"]}
    if algorithm == "dqn":
        agent = DQNAgent(state_dim, 4, agent_cfg, torch.device("cpu"))
    elif algorithm == "double_dqn":
        agent = DoubleDQNAgent(state_dim, 4, agent_cfg, torch.device("cpu"))
    elif algorithm == "ppo":
        agent = PPOAgent(state_dim, 4, agent_cfg, torch.device("cpu"))
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    agent.load_state_dict(checkpoint["agent"])
    return agent


def checkpoint_label(checkpoint):
    return f"{checkpoint.get('algorithm', 'unknown').upper()} · episode {checkpoint.get('episode', '?')}"


with st.sidebar:
    st.header("Checkpoint")
    local_checkpoints = sorted(CHECKPOINT_DIR.glob("*.pt")) if CHECKPOINT_DIR.exists() else []
    selected_local = st.selectbox(
        "Saved checkpoint",
        ["— Select a checkpoint —"] + [str(path) for path in local_checkpoints],
    )
    uploaded_checkpoint = st.file_uploader(
        "Or upload a .pt checkpoint",
        type=["pt"],
        help="Use this on Streamlit Cloud when training artifacts are not present in the deployed app.",
    )

checkpoint = None
checkpoint_error = None
try:
    checkpoint = load_checkpoint(
        uploaded_checkpoint,
        selected_local if selected_local != "— Select a checkpoint —" else None,
    )
except Exception as exc:
    checkpoint_error = str(exc)

if checkpoint_error:
    st.error(f"Could not load checkpoint: {checkpoint_error}")

tab_overview, tab_sim, tab_eval, tab_diag, tab_logs = st.tabs(
    ["Overview", "Agent simulator", "Multi-seed evaluation", "PPO diagnostics", "Experiment analytics"]
)

with tab_overview:
    st.subheader("Research platform")
    st.markdown(
        "Train and compare **DQN**, **Double DQN**, and **PPO** agents in configurable "
        "Gymnasium grid-world navigation tasks."
    )
    a, b, c = st.columns(3)
    a.metric("Algorithms", "3")
    b.metric("Local checkpoints", len(local_checkpoints))
    local_logs = sorted(LOG_DIR.glob("*.csv")) if LOG_DIR.exists() else []
    c.metric("Experiment logs", len(local_logs))
    if checkpoint:
        st.success(f"Loaded: {checkpoint_label(checkpoint)}")
        st.caption(f"Checkpoint seed: {checkpoint.get('config', {}).get('seed', 'unknown')}")
    else:
        st.info("Select a saved checkpoint or upload a .pt file in the sidebar to unlock simulation and evaluation.")
    st.warning(
        "Streamlit Cloud has limited CPU, memory, execution time, and ephemeral storage. "
        "Use Colab or a local machine for long training runs; use this dashboard to inspect "
        "checkpoints and run controlled evaluations."
    )

with tab_sim:
    st.subheader("Run a trained agent")
    if not checkpoint:
        st.info("Load a checkpoint from the sidebar first.")
    else:
        cfg = checkpoint["config"]
        base_env = cfg["environment"]
        sim_a, sim_b, sim_c = st.columns(3)
        grid_size = sim_a.number_input("Grid size", min_value=4, max_value=20, value=int(base_env["grid_size"]), step=1)
        density = sim_b.slider("Obstacle density", 0.0, 0.4, float(base_env.get("obstacle_density", 0.18)), 0.02)
        max_steps = sim_c.slider("Maximum steps", 20, 500, int(base_env.get("max_steps", 200)), 10)
        map_seed = st.number_input("Map seed", min_value=0, value=123, step=1)
        deterministic = st.checkbox("Use deterministic actions (PPO argmax)", value=False, help="Disabled by default because the current PPO checkpoint performs substantially better with sampled actions.")
        if checkpoint["algorithm"] == "ppo":
            st.caption("Recommended: stochastic sampling. Enable argmax only when explicitly testing greedy-policy behavior.")
        if grid_size != int(base_env["grid_size"]):
            st.warning(f"This checkpoint expects {base_env['grid_size']}×{base_env['grid_size']} observations. Keep the checkpoint grid size.")
        elif st.button("Run episode", type="primary", key="run_simulation"):
            agent = build_agent(checkpoint)
            env = GridWorldEnv(
                grid_size=int(grid_size), obstacle_density=float(density),
                max_steps=int(max_steps), random_map=True, ensure_path=True,
                distance_reward_scale=float(base_env.get("distance_reward_scale", 0.0)),
                step_reward=float(base_env.get("step_reward", -1.0)),
                goal_reward=float(base_env.get("goal_reward", 100.0)),
                collision_reward=float(base_env.get("collision_reward", -10.0)),
                timeout_reward=float(base_env.get("timeout_reward", -20.0)),
                render_mode="rgb_array",
            )
            state, _ = env.reset(seed=int(map_seed))
            frames, total_reward, collisions, info = [], 0.0, 0, {}
            for _ in range(int(max_steps)):
                if checkpoint["algorithm"] == "ppo":
                    action = agent.act(state, deterministic=deterministic)[0]
                else:
                    action = agent.act(state, explore=False)
                state, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                collisions += int(info["collision"])
                frames.append(env.render())
                if terminated or truncated:
                    break
            env.close()
            # Render a single contact sheet instead of passing a list of NumPy
            # frames to st.image (which is inconsistent across Streamlit versions).
            sample_count = min(len(frames), 12)
            sample_indices = np.linspace(0, len(frames) - 1, sample_count, dtype=int)
            sampled_frames = [frames[index] for index in sample_indices]
            columns = 4
            rows = (len(sampled_frames) + columns - 1) // columns
            frame_h, frame_w, channels = sampled_frames[0].shape
            trajectory = np.full(
                (rows * frame_h, columns * frame_w, channels), 245, dtype=np.uint8
            )
            for index, frame in enumerate(sampled_frames):
                row, column = divmod(index, columns)
                y0, x0 = row * frame_h, column * frame_w
                trajectory[y0:y0 + frame_h, x0:x0 + frame_w] = frame
            st.image(trajectory, caption="Agent trajectory (sampled frames)", width=420)
            x, y, z = st.columns(3)
            x.metric("Reward", f"{total_reward:.1f}")
            y.metric("Steps", len(frames))
            z.metric("Collisions", collisions)
            if info.get("success"):
                st.success("Goal reached.")
            else:
                st.warning("Episode ended without reaching the goal.")

with tab_eval:
    st.subheader("Multi-seed checkpoint evaluation")
    if not checkpoint:
        st.info("Load a checkpoint from the sidebar first.")
    else:
        e1, e2, e3 = st.columns(3)
        episodes = e1.number_input("Episodes per seed", 10, 500, 100, 10)
        seed_count = e2.number_input("Independent map seeds", 1, 20, 5, 1)
        seed_start = e3.number_input("First evaluation seed", 0, 1000000, 9000, 100)
        st.caption("The evaluation uses the environment configuration stored in the checkpoint. Training curriculum settings are not applied to validation.")
        if st.button("Run multi-seed evaluation", type="primary", key="run_multiseed"):
            try:
                with st.spinner("Evaluating checkpoint across independent map seeds..."):
                    agent = build_agent(checkpoint)
                    cfg = checkpoint["config"]
                    algorithm = checkpoint["algorithm"]
                    runs = []
                    progress = st.progress(0)
                    for index in range(int(seed_count)):
                        seed_value = int(seed_start) + index * 10000
                        metrics = evaluate_agent(
                            agent, cfg["environment"], algorithm, torch.device("cpu"),
                            int(episodes), seed=seed_value,
                        )
                        runs.append({"seed": seed_value, **metrics})
                        progress.progress((index + 1) / int(seed_count))
                    metric_names = [
                        key for key in runs[0]
                        if key != "seed" and isinstance(runs[0][key], (int, float))
                    ]
                    summary = {}
                    import numpy as np
                    for name in metric_names:
                        values = np.asarray([row[name] for row in runs], dtype=float)
                        summary[name] = {
                            "mean": float(values.mean()),
                            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                        }
                    report = {
                        "checkpoint": uploaded_checkpoint.name if uploaded_checkpoint else str(selected_local),
                        "algorithm": algorithm,
                        "episodes_per_seed": int(episodes),
                        "seed_count": int(seed_count),
                        "per_seed": runs,
                        "summary": summary,
                    }
                    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
                    json_path, csv_path = save_evaluation_report(report, EVALUATION_DIR)
                st.session_state["rlforge_eval_report"] = report
                st.session_state["rlforge_eval_json"] = json.dumps(report, indent=2)
                st.session_state["rlforge_eval_csv"] = pd.DataFrame(runs).to_csv(index=False)
                st.success(f"Evaluation complete. Reports saved to {json_path} and {csv_path} for this app session.")
            except Exception as exc:
                st.exception(exc)
        report = st.session_state.get("rlforge_eval_report")
        if report:
            st.markdown("#### Policy reliability")
            if report["algorithm"] == "ppo" and "stochastic_success_rate" in report["summary"]:
                sampled_success = report["summary"]["stochastic_success_rate"]
                sampled_collision = report["summary"]["stochastic_collision_rate"]
                if sampled_success["mean"] >= 0.80 and sampled_success["std"] <= 0.05:
                    st.success("Promising sampled-policy reliability across the evaluated seeds.")
                elif sampled_success["mean"] >= 0.60:
                    st.warning("Moderate sampled-policy reliability. More evaluation or training may be needed.")
                else:
                    st.error("Low sampled-policy reliability. Do not treat this checkpoint as deployment-ready.")
                compare_cols = st.columns(3)
                compare_cols[0].metric("Greedy success", f"{report['summary']['success_rate']['mean']:.1%}")
                compare_cols[1].metric("Sampled success", f"{sampled_success['mean']:.1%}", f"± {sampled_success['std']:.1%}")
                compare_cols[2].metric("Sampled collision rate", f"{sampled_collision['mean']:.1%}")
                st.caption("Reliability labels are screening heuristics, not formal guarantees. PPO is evaluated in both argmax and sampled modes on the same seed set.")
            st.markdown("#### Mean performance across seeds")
            metric_cols = st.columns(min(4, len(report["summary"])))
            for index, (name, values) in enumerate(report["summary"].items()):
                metric_cols[index % len(metric_cols)].metric(
                    name.replace("_", " ").title(),
                    f"{values['mean']:.3f}",
                    f"± {values['std']:.3f}",
                )
            st.dataframe(pd.DataFrame(report["per_seed"]), use_container_width=True)
            d1, d2 = st.columns(2)
            d1.download_button("Download JSON report", st.session_state["rlforge_eval_json"], "rlforge_multiseed_report.json", "application/json")
            d2.download_button("Download per-seed CSV", st.session_state["rlforge_eval_csv"], "rlforge_multiseed_report.csv", "text/csv")

with tab_diag:
    st.subheader("PPO greedy-policy diagnostics")
    if not checkpoint:
        st.info("Load a checkpoint from the sidebar first.")
    elif checkpoint.get("algorithm") != "ppo":
        st.info("This diagnostic currently supports PPO checkpoints. Select or upload a PPO checkpoint.")
    else:
        d1, d2 = st.columns(2)
        diag_episodes = d1.number_input("Diagnostic episodes", 5, 100, 20, 5)
        diag_seed = d2.number_input("Diagnostic seed", 0, 1000000, 19000, 100)
        st.caption("Measures greedy argmax behavior: action confidence, entropy, action balance, collisions, revisits and two-position oscillations.")
        if st.button("Run PPO diagnostics", type="primary", key="run_ppo_diagnostics"):
            try:
                with st.spinner("Inspecting PPO greedy rollouts..."):
                    agent = build_agent(checkpoint)
                    report = diagnose_ppo_policy(
                        agent, checkpoint["config"]["environment"],
                        episodes=int(diag_episodes), seed=int(diag_seed),
                    )
                    report = {
                        "checkpoint": uploaded_checkpoint.name if uploaded_checkpoint else str(selected_local),
                        "algorithm": "ppo",
                        "policy_mode": "greedy_argmax",
                        **report,
                    }
                st.session_state["rlforge_ppo_diagnostics"] = report
                st.success("PPO diagnostics complete.")
            except Exception as exc:
                st.exception(exc)
        diagnostic = st.session_state.get("rlforge_ppo_diagnostics")
        if diagnostic:
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Greedy success", f"{diagnostic['greedy_success_rate']:.1%}")
            q2.metric("Mean entropy", f"{diagnostic['mean_policy_entropy']:.3f}")
            q3.metric("Mean max action probability", f"{diagnostic['mean_max_action_probability']:.1%}")
            q4.metric("Collision rate", f"{diagnostic['collision_rate']:.1%}")
            actions = pd.DataFrame([
                {"Action": ["Up", "Down", "Left", "Right"][int(action)], "Frequency": frequency}
                for action, frequency in diagnostic["action_frequencies"].items()
            ])
            sampled_actions = pd.DataFrame([
                {"Action": ["Up", "Down", "Left", "Right"][int(action)], "Frequency": frequency}
                for action, frequency in diagnostic.get("sampled_action_frequencies", {}).items()
            ])
            action_comparison = pd.concat([
                actions.assign(Policy="Greedy argmax"),
                sampled_actions.assign(Policy="Sampled"),
            ], ignore_index=True)
            st.plotly_chart(
                px.bar(action_comparison, x="Action", y="Frequency", color="Policy",
                       barmode="group", title="Action selection: greedy vs sampled"),
                use_container_width=True,
            )
            collision_action_data = [
                {"Action": ["Up", "Down", "Left", "Right"][int(action)], "Frequency": frequency}
                for action, frequency in diagnostic.get("sampled_collision_action_frequencies", {}).items()
            ]
            collision_actions = pd.DataFrame(
                collision_action_data, columns=["Action", "Frequency"]
            )
            if not collision_actions.empty:
                st.plotly_chart(
                    px.bar(collision_actions, x="Action", y="Frequency",
                           title="Sampled-policy action distribution on collision steps"),
                    use_container_width=True,
                )
            else:
                st.info(
                    "Collision-action data is unavailable in this diagnostic report. "
                    "Run PPO diagnostics again to generate the Phase 6 metrics."
                )
            p1, p2, p3 = st.columns(3)
            p1.metric("Greedy success", f"{diagnostic['greedy_success_rate']:.1%}")
            p2.metric("Sampled success", f"{diagnostic.get('sampled_success_rate', 0):.1%}")
            p3.metric("Sampled collision rate", f"{diagnostic.get('sampled_collision_rate', 0):.1%}")
            q5, q6 = st.columns(2)
            q5.metric("Mean position revisits / episode", f"{diagnostic['mean_position_revisits_per_episode']:.1f}")
            q6.metric("Two-position cycle steps / episode", f"{diagnostic['mean_two_position_cycle_steps_per_episode']:.1f}")
            st.dataframe(pd.DataFrame(diagnostic["per_episode"]), use_container_width=True)
            st.download_button(
                "Download PPO diagnostics JSON",
                json.dumps(diagnostic, indent=2),
                "ppo_greedy_diagnostics.json",
                "application/json",
            )

with tab_logs:
    st.subheader("Training history")
    log_files = sorted(LOG_DIR.glob("*.csv")) if LOG_DIR.exists() else []
    uploaded_log = st.file_uploader("Or upload a training CSV", type=["csv"], key="training_log_upload")
    log_options = [str(path) for path in log_files]
    if uploaded_log is not None:
        log_options.append(f"Uploaded: {uploaded_log.name}")
    if log_options:
        selected_log = st.selectbox("Select experiment log", log_options)
        if selected_log.startswith("Uploaded:"):
            uploaded_log.seek(0)
            frame = pd.read_csv(uploaded_log)
        else:
            frame = pd.read_csv(selected_log)
        if "episode" in frame and "reward" in frame:
            st.plotly_chart(px.line(frame, x="episode", y="reward", title="Episode reward"), use_container_width=True)
        if "episode" in frame and "success_rate" in frame:
            eval_frame = frame.dropna(subset=["success_rate"])
            if not eval_frame.empty:
                st.plotly_chart(px.line(eval_frame, x="episode", y="success_rate", title="Deterministic evaluation success rate"), use_container_width=True)
        if "episode" in frame and "stochastic_success_rate" in frame:
            eval_frame = frame.dropna(subset=["stochastic_success_rate"])
            if not eval_frame.empty:
                st.plotly_chart(px.line(eval_frame, x="episode", y="stochastic_success_rate", title="PPO sampled-policy success rate"), use_container_width=True)
        st.dataframe(frame.tail(50), use_container_width=True)
    else:
        st.info("No training CSV logs found in outputs/logs/. Upload or commit experiment outputs to inspect them here.")

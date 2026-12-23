# RLForge — Deep Reinforcement Learning for Autonomous Navigation

RLForge is a research-oriented platform for training and evaluating autonomous navigation agents in configurable Gymnasium grid-world environments. It includes PyTorch implementations of DQN, Double DQN, and PPO, reproducible experiment logging, checkpointing, evaluation utilities, and a Streamlit dashboard.

## Included
- Custom Gymnasium GridWorld with obstacle maps, optional randomized start/goal positions, and reachability checks.
- DQN and Double DQN with replay buffers and target networks.
- PPO with actor-critic, fixed-horizon rollout collection, GAE, clipped policy objective, and deterministic evaluation.
- Training/evaluation scripts, YAML configs, CSV metrics, and resumable checkpoints.
- Streamlit dashboard for inspecting saved runs and running trained agents.
- Google Colab notebook: `notebooks/RLForge_Colab_Training.ipynb`.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q

python -m training.train --algorithm dqn --config configs/dqn.yaml
python -m training.train --algorithm double_dqn --config configs/double_dqn.yaml
python -m training.train --algorithm ppo --config configs/ppo.yaml

python -m evaluation.evaluate --checkpoint outputs/checkpoints/dqn_seed42_best.pt --episodes 200
streamlit run dashboard/app.py
```

## Colab
Open `notebooks/RLForge_Colab_Training.ipynb`. The notebook clones this repository automatically when `/content/RLForge` is not already a valid checkout, verifies required files, installs dependencies, runs tests, trains all algorithms, evaluates checkpoints, and packages the outputs. GPU is optional.

## Algorithm details
- **DQN / Double DQN:** replay-based off-policy learning. The replay buffer masks bootstrapping only on true environment termination; time-limit truncation remains bootstrappable.
- **PPO:** fixed-size rollouts controlled by `agent.rollout_steps`. GAE uses separate masks: true termination disables value bootstrapping, while either termination or truncation stops advantage propagation across episode boundaries.
- **Evaluation:** PPO uses deterministic argmax actions; DQN variants use greedy actions.

## Reproducibility and checkpoints
Set `seed` in each YAML config. Checkpoints include model/optimizer state, counters, configuration, Python/NumPy/PyTorch RNG states, and the DQN replay buffer and exploration RNG state. Resume with:

```bash
python -m training.train --algorithm dqn --config configs/dqn.yaml --resume outputs/checkpoints/dqn_seed42_latest.pt
```

A resumed PPO run restarts at an episode boundary. It does not restore a partially collected rollout or the exact environment state.

## Outputs
- `outputs/logs/<run_name>.csv`
- `outputs/checkpoints/<run_name>_latest.pt`
- `outputs/checkpoints/<run_name>_best.pt`

## Research protocol
- Use separate training, validation, and test seeds/maps. Do not tune on the test set.
- Compare algorithms with equal environment interaction budgets and multiple independent training seeds.
- Report success rate, reward, path length, collision rate, and uncertainty (mean ± standard deviation across seeds).
- For path-efficiency claims, report successful episodes separately; unsuccessful episodes may terminate at the step limit.
- A grid-world benchmark is a controlled simulation, not evidence of real-world robotic safety.

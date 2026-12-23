# RLForge — Deep Reinforcement Learning for Autonomous Navigation

RLForge is a research-oriented platform for training and evaluating autonomous navigation agents in configurable grid-world environments. It includes PyTorch implementations of DQN, Double DQN, and PPO, reproducible experiment logging, checkpointing, evaluation utilities, and a Streamlit dashboard.

## Included
- Custom Gymnasium GridWorld with configurable maps and obstacles.
- DQN and Double DQN with replay buffers and target networks.
- PPO with an actor-critic network, rollout buffer, GAE, and clipped objective.
- Training/evaluation scripts, YAML configs, CSV metrics, and checkpoints.
- Streamlit dashboard for inspecting saved runs and running trained agents.
- Google Colab notebook: `notebooks/RLForge_Colab_Training.ipynb`.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Train one algorithm
python -m training.train --algorithm dqn --config configs/dqn.yaml
python -m training.train --algorithm double_dqn --config configs/double_dqn.yaml
python -m training.train --algorithm ppo --config configs/ppo.yaml

# Evaluate a checkpoint
python -m evaluation.evaluate --checkpoint outputs/checkpoints/dqn_best.pt --episodes 200

# Launch dashboard
streamlit run dashboard/app.py
```

## Observation and action design
The initial observation is a flat float vector containing normalized agent coordinates, normalized goal coordinates, and a local/global occupancy representation. The action space is discrete: up, down, left, right. This keeps the first implementation compact and makes the algorithms easy to compare. The map is included in each observation, so agents can react to different layouts.

## Reward design
Default rewards are configurable in each YAML file:
- Goal reached: +100
- Valid movement: -1
- Obstacle or boundary collision: -10
- Episode truncated by step limit: -20

Reward values are starting settings, not claims of optimality. Change them only through controlled experiments.

## Reproducibility
Set `seed` in the YAML config. Training writes:
- `outputs/logs/<run_name>.csv`
- `outputs/checkpoints/<run_name>_latest.pt`
- `outputs/checkpoints/<run_name>_best.pt`

Checkpoints include model and optimizer states, episode/step counters, configuration, and RNG states. DQN checkpoints also save replay-buffer contents and epsilon state so training can resume more faithfully.

## Colab
Open `notebooks/RLForge_Colab_Training.ipynb`. Upload/extract the project ZIP in Colab or clone your GitHub repository, then set `PROJECT_DIR` in the notebook. The notebook installs dependencies, optionally selects GPU, trains algorithms, evaluates checkpoints, and downloads results.

## Research cautions
- Use separate training, validation, and test seeds/maps. Do not tune on the test set.
- Compare algorithms with equal environment budgets and multiple independent seeds.
- Report success rate, reward, path length, collision rate, and uncertainty (e.g. mean ± standard deviation across seeds).
- A grid-world result is a controlled benchmark, not evidence of real-world robotic safety.

# RLForge — Deep Reinforcement Learning for Autonomous Navigation

RLForge is an engineering-focused research platform for training and evaluating autonomous navigation agents in configurable Gymnasium grid worlds. It provides PyTorch implementations of DQN, Double DQN, and PPO, reproducible experiment logs, resumable checkpoints, evaluation utilities, and a Streamlit dashboard.

## Features

- Custom Gymnasium GridWorld with configurable obstacle density, map size, step limits, and optional randomized start/goal positions.
- DQN and Double DQN with experience replay, target networks, epsilon-greedy exploration, and correct time-limit bootstrapping.
- PPO with actor-critic networks, fixed-horizon rollout collection, generalized advantage estimation, and clipped policy updates. PPO evaluation reports both greedy (argmax) and sampled-policy results so stochastic training performance is not confused with deterministic inference.
- Checkpointing with model/optimizer state, training progress, Python/NumPy/PyTorch RNG state, and DQN replay/exploration state.
- Evaluation metrics: success rate, reward, average episode/path length, and collision rate. PPO additionally logs sampled-policy metrics alongside deterministic metrics. Multi-seed evaluation writes a per-seed CSV and a summary JSON under `outputs/evaluation/`.
- Colab notebook that clones the current GitHub main branch, installs dependencies, runs tests, trains all algorithms, evaluates checkpoints, and packages results.
- Streamlit dashboard for saved experiment logs and trained-agent simulation.

## Repository structure

```text
RLForge/
├── agents/                 # DQN, Double DQN, PPO
├── buffers/                # Replay and PPO rollout buffers
├── configs/                # YAML experiment configurations
├── dashboard/              # Streamlit interface
├── environments/           # GridWorld, map generator, wrappers
├── evaluation/             # Checkpoint evaluation and metrics
├── networks/               # Q-network and actor-critic
├── notebooks/              # Google Colab training notebook
├── tests/                  # Unit tests
├── training/               # Training loop and utilities
├── outputs/                # Generated logs and checkpoints (git-ignored)
├── requirements.txt
└── README.md
```

## Quick start

Python 3.10+ is recommended.

```bash
git clone https://github.com/Snehal1808/RLForge.git
cd RLForge

python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install pytest

# Validate source and environment
python -m compileall -q agents buffers environments evaluation networks training dashboard
python -m pytest -q

# Train algorithms
python -m training.train --algorithm dqn --config configs/dqn.yaml
python -m training.train --algorithm double_dqn --config configs/double_dqn.yaml
python -m training.train --algorithm ppo --config configs/ppo.yaml

# Evaluate a trained checkpoint
python -m evaluation.evaluate --checkpoint outputs/checkpoints/dqn_seed42_best.pt --episodes 200 --seed-count 5

# Diagnose PPO greedy-policy behavior
python -m evaluation.policy_diagnostics --checkpoint outputs/checkpoints/ppo_seed42_best.pt --episodes 50 --output outputs/evaluation/ppo_greedy_diagnostics.json

# Launch dashboard
streamlit run dashboard/app.py
```

## Streamlit dashboard and deployment

Run the dashboard locally from the repository root:

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

To deploy on Streamlit Community Cloud, connect this repository, select the `main` branch, and set the app entry point to `dashboard/app.py`. The dashboard supports:

- Uploading a trained `.pt` checkpoint when the deployed instance does not contain local training outputs.
- Running a seeded GridWorld simulation with the selected checkpoint.
- Running multi-seed evaluation from the interface and downloading the per-seed CSV and summary JSON.
- Running PPO greedy-policy diagnostics and downloading the diagnostic JSON.
- Inspecting local training CSVs, including deterministic and sampled PPO evaluation curves.

**Compute note:** Streamlit Cloud is intended for interactive inference and lightweight evaluation, not long RL training jobs. The dashboard does not launch training jobs. Train models in Google Colab or locally, then upload the resulting checkpoint to the dashboard. Streamlit Cloud's filesystem is ephemeral, so download reports you want to retain. Uploaded checkpoints and reports are not a permanent model store.

## Google Colab

Open [RLForge_Colab_Training.ipynb](notebooks/RLForge_Colab_Training.ipynb). The notebook clones or fast-forwards this repository's `main` branch into `/content/RLForge`, installs dependencies, runs compile and unit tests, trains DQN / Double DQN / PPO, evaluates best checkpoints, plots logs, and downloads a results ZIP.

Run the notebook from top to bottom in a fresh runtime. GPU is optional; the implementation supports CPU training. Start with the supplied episode budgets to verify the pipeline before increasing compute.

## Observation and actions

The observation is a flat float vector containing normalized agent coordinates, normalized goal coordinates, and a flattened binary obstacle map. The action space is discrete: up, down, left, right. The full obstacle layout is observable to the agent.

## Reward design

Default YAML reward values are starting experimental settings:
- Goal reached: +100
- Valid movement: -1
- Obstacle or boundary collision: -10 (in addition to step cost)
- Step-limit truncation: -20

Reward values should be changed only in controlled experiments.

## Reproducibility and outputs

Set the `seed` in each YAML configuration. Training writes:
- `outputs/logs/<run_name>.csv`
- `outputs/checkpoints/<run_name>_latest.pt`
- `outputs/checkpoints/<run_name>_best.pt`

DQN checkpoints include replay memory and epsilon/exploration RNG state. Checkpoints also preserve Python, NumPy, PyTorch, and available CUDA RNG states. Resume training with:

```bash
python -m training.train --algorithm dqn --config configs/dqn.yaml --resume outputs/checkpoints/dqn_seed42_latest.pt
```

For research comparisons, train each algorithm with multiple independent seeds and equal environment-interaction budgets. Keep validation and held-out test map seeds separate. Report mean and standard deviation, not a single best run.

## Research limitations

The grid-world benchmark is a controlled navigation experiment. Results do not establish real-world robotic navigation capability or safety. Generalization to unseen maps, endpoint configurations, obstacle densities, and larger environments must be measured explicitly.

## Project status

The repository provides the implementation and experiment infrastructure. Training performance and algorithm superiority should only be claimed after successful runs, saved artifacts, and reproducible evaluation.

## Training diagnostics and stability controls

The current training configurations include several safeguards for more informative experiments:

- DQN and Double DQN honor `train_frequency`; target-network synchronization is counted in optimizer updates rather than raw environment steps.
- DQN checkpoints preserve the optimizer-step counter so resumed runs keep the target-update schedule consistent.
- The starter DQN configurations use a longer epsilon-decay horizon to maintain exploration for more of the training run.
- PPO uses an optional approximate-KL limit (`target_kl`) to stop an update epoch early when policy movement becomes too large.
- PPO training CSVs include policy loss, value loss, entropy, approximate KL, clip fraction, and whether the KL guard stopped an update.
- Evaluation uses 100 episodes per checkpoint in the starter YAML files. PPO reports deterministic and sampled-policy results separately.
- Checkpoint evaluation supports multiple independent map seeds and persists per-seed metrics to CSV plus mean/std summaries to JSON (`outputs/evaluation/<checkpoint>_multiseed.*`).
- PPO greedy-policy diagnostics report action frequencies, action entropy, maximum action probability, collision rate, revisited positions, and short two-position oscillations.
- DQN and Double DQN use an optional staged obstacle-density curriculum (0.00 → 0.08 → 0.18 over the 3,000-episode starter run). Validation remains at the configured 0.18 density.
- GridWorld supports configurable Manhattan-distance progress shaping. The current starter experiments enable it with scale 0.5; set the scale to 0.0 to recover the original reward function.
- PPO uses a Huber critic loss to reduce sensitivity to large early value-target errors.

These changes improve training control and observability; they do not guarantee that an agent has converged. Compare multiple seeds and inspect held-out evaluation results before claiming success.

### PPO policy reliability (Phase 5)

The Streamlit simulator defaults to **sampled PPO actions**, which match the policy used during PPO training. Enable greedy argmax only when deliberately investigating deterministic behavior.

The PPO diagnostics tab now evaluates both sampled and greedy policies on the same episode seeds and compares:
- Success and collision rates.
- Action frequencies for all four actions.
- Policy entropy and maximum action probability.
- Greedy-policy position revisits and two-position cycles.

Multi-seed PPO evaluation reports deterministic and sampled metrics side by side. The dashboard adds a screening-level reliability label based on sampled success rate and between-seed variation; this is a heuristic, not a deployment guarantee. Keep the checkpoint and downloaded JSON/CSV reports together when comparing future experiments.


### PPO optimization experiments (Phase 6)

The baseline PPO configuration remains unchanged. A separate controlled experiment is provided at `configs/ppo_phase6_collision.yaml`; it changes only the collision penalty from -10 to -15 while retaining the same seed, training budget, optimizer settings, and other environment rewards.

Run it independently:

```bash
python -m training.train --algorithm ppo --config configs/ppo_phase6_collision.yaml
python -m evaluation.evaluate --checkpoint outputs/checkpoints/ppo_phase6_collision_best.pt --episodes 100 --seed-count 5 --seed-start 9000
python -m evaluation.policy_diagnostics --checkpoint outputs/checkpoints/ppo_phase6_collision_best.pt --episodes 50 --seed 19000 --output outputs/evaluation/ppo_phase6_collision_diagnostics.json
```

Compare the baseline and experiment on identical held-out seeds. The PPO diagnostics now also report which actions precede collisions and visualize the sampled policy's action distribution on collision steps. Do not infer that an action is intrinsically bad from aggregate counts: interpret it alongside the map state and policy probabilities.

Keep `ppo_seed42_best.pt` as the baseline. The Phase 6 run writes to a separate checkpoint/log name and does not overwrite it. This is a single-variable experiment, not a claim that a stronger collision penalty will necessarily improve navigation.


### PPO collision-penalty follow-up (Phase 6.1)

The Phase 6 evaluation showed a trade-off: a -15 collision penalty reduced sampled collision rate but also reduced sampled success and increased average path length versus the -10 baseline. Phase 6.1 tests an intermediate collision penalty of **-12**.

The new configuration, `configs/ppo_phase6_1_collision.yaml`, retains the Phase 6 seed, episode budget, evaluation schedule, PPO hyperparameters, and all other environment settings. Only the collision penalty differs. It writes to the separate run name `ppo_phase6_1_collision`, so it does not overwrite either the baseline or Phase 6 artifacts.

Run and evaluate:

```bash
python -m training.train --algorithm ppo --config configs/ppo_phase6_1_collision.yaml
python -m evaluation.evaluate --checkpoint outputs/checkpoints/ppo_phase6_1_collision_best.pt --episodes 100 --seed-count 5 --seed-start 9000
python -m evaluation.policy_diagnostics --checkpoint outputs/checkpoints/ppo_phase6_1_collision_best.pt --episodes 50 --seed 19000 --output outputs/evaluation/ppo_phase6_1_collision_diagnostics.json
```

Compare all three checkpoints (baseline -10, Phase 6 -15, Phase 6.1 -12) on the same held-out seed groups. Prioritize sampled success rate, collision rate, and path length together; do not select a checkpoint on reward or collision rate alone. Keep the original `ppo_seed42_best.pt` unchanged until the matched-seed comparison supports a promotion.



### Reproducible paired PPO evaluation (Phase 6.2)

Phase 6.2 adds a separate evaluation-only workflow to compare PPO checkpoints without changing training rewards or model weights. Sampled actions now accept an optional dedicated PyTorch random-number generator. The paired comparison tool assigns the same map-seed groups and action-sampling seed streams to every checkpoint, then repeats the comparison with independent action-sampling replicates.

Run from the repository root after training and keeping the baseline checkpoint intact:

```bash
python -m evaluation.compare_checkpoints \
  --checkpoint baseline=outputs/checkpoints/ppo_seed42_best.pt \
  --checkpoint phase6=outputs/checkpoints/ppo_phase6_collision_best.pt \
  --checkpoint phase6_1=outputs/checkpoints/ppo_phase6_1_collision_best.pt \
  --episodes 100 --map-seed-start 9000 --map-seed-count 5 \
  --action-replicates 5 --action-seed-start 50000 \
  --output outputs/evaluation/phase6_2_paired_comparison.json
```

The first checkpoint is the reference. The tool writes a JSON report and a row-level CSV containing one record per checkpoint, map-seed group, and action replicate. It reports 95% normal-approximation confidence intervals for checkpoint means and paired candidate-minus-reference differences. Positive paired differences indicate improvement for success rate and reward; negative differences indicate improvement for collision rate and path length. Treat intervals as screening estimates, and use more map seeds/replicates for stronger statistical conclusions.

For strict pairing, checkpoints must share the same map-generation settings and episode horizon (`grid_size`, `obstacle_density`, `max_steps`, `random_map`, `ensure_path`, and `randomize_endpoints`). Reward settings may differ, which permits controlled reward-only experiments. The tool currently compares PPO checkpoints only. The standard `evaluation.evaluate` workflow remains available and backward-compatible; its stochastic evaluation can also be given a fixed action seed through the updated evaluation API.

#### Phase 6.2 paired evaluation results

The completed reference comparison used 100 episodes per map-seed/action-replicate block, five map-seed groups (starting at 9000), and five action-sampling replicates (25 paired blocks per checkpoint; 2,500 episodes per checkpoint). Results below are sampled-policy means across those 25 blocks:

| Checkpoint | Success rate | Collision rate | Average path length | Evaluation reward* |
|---|---:|---:|---:|---:|
| Baseline (-10) | 84.64% | 44.36% | 96.47 | -434.82 |
| Phase 6 (-15) | 83.08% | 36.45% | 109.37 | -619.84 |
| Phase 6.1 (-12) | 84.60% | 48.74% | 85.33 | -495.17 |

Paired candidate-minus-baseline differences (95% normal-approximation intervals):

| Candidate | Success-rate difference | Collision-rate difference | Path-length difference |
|---|---:|---:|---:|
| Phase 6 (-15) | -1.56 pp [-3.23, +0.11] | -7.91 pp [-8.56, -7.26] | +12.90 [+10.22, +15.58] |
| Phase 6.1 (-12) | -0.04 pp [-1.32, +1.24] | +4.38 pp [+3.76, +5.00] | -11.14 [-13.42, -8.86] |

The comparison confirms a trade-off rather than a universally superior reward setting: Phase 6 reduces collisions but lengthens paths; Phase 6.1 shortens paths but increases collisions. Success-rate differences from baseline are small and their paired intervals include zero. Keep `ppo_seed42_best.pt` as the official baseline; retain the two penalty variants as experimental checkpoints. Do not compare evaluation reward directly across these checkpoints as their reward functions differ.

*Evaluation reward is included for within-configuration diagnostics, not as a fair cross-reward ranking metric. Confidence intervals are screening-level normal approximations over 25 paired blocks, not a substitute for broader held-out evaluation.

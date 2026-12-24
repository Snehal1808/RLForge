import numpy as np
import pytest
import torch

from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent


@pytest.mark.parametrize("agent_type", [DQNAgent, DoubleDQNAgent])
def test_dqn_respects_train_frequency_and_counts_gradient_steps(agent_type):
    cfg = {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "batch_size": 4,
        "replay_capacity": 16,
        "learning_starts": 4,
        "train_frequency": 2,
        "target_update_interval": 1,
        "epsilon_start": 1.0,
        "epsilon_end": 0.1,
        "epsilon_decay_steps": 100,
        "hidden_dim": 16,
        "seed": 7,
    }
    agent = agent_type(3, 2, cfg, torch.device("cpu"))
    for i in range(4):
        state = np.full(3, i / 10, dtype=np.float32)
        next_state = np.full(3, (i + 1) / 10, dtype=np.float32)
        agent.buffer.add(state, i % 2, 1.0, next_state, False)

    agent.steps = 5
    assert agent.update() is None
    assert agent.gradient_steps == 0

    agent.steps = 6
    loss = agent.update()
    assert loss is not None
    assert np.isfinite(loss)
    assert agent.gradient_steps == 1


def test_dqn_checkpoint_restores_gradient_step_counter():
    cfg = {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "batch_size": 2,
        "replay_capacity": 8,
        "learning_starts": 2,
        "train_frequency": 1,
        "target_update_interval": 2,
        "epsilon_start": 1.0,
        "epsilon_end": 0.1,
        "epsilon_decay_steps": 100,
        "hidden_dim": 16,
        "seed": 7,
    }
    agent = DQNAgent(3, 2, cfg, torch.device("cpu"))
    agent.gradient_steps = 9
    restored = DQNAgent(3, 2, cfg, torch.device("cpu"))
    restored.load_state_dict(agent.state_dict())
    assert restored.gradient_steps == 9

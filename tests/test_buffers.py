import numpy as np
import torch
from buffers.replay_buffer import ReplayBuffer
from buffers.rollout_buffer import RolloutBuffer

def test_replay_buffer_sample_and_termination_mask():
    b = ReplayBuffer(10, 5)
    for i in range(8):
        b.add(np.ones(5)*i, i%4, 1, np.ones(5)*(i+1), i == 7)
    batch = b.sample(4, np.random.default_rng(1))
    assert batch[0].shape == (4, 5)
    assert batch[4].dtype == np.float32

def test_gae_bootstraps_truncation_but_stops_trace():
    b = RolloutBuffer()
    # Truncated transition: terminated=False, episode_end=True; next V=5.
    b.add(np.zeros(2), 0, 0.0, 1.0, False, True, 2.0, 5.0)
    out = b.tensors(torch.device("cpu"), gamma=0.9, gae_lambda=0.95)
    assert torch.isclose(out["returns"][0], torch.tensor(5.5), atol=1e-5)

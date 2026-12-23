import numpy as np
from buffers.replay_buffer import ReplayBuffer

def test_replay_buffer_sample():
    b=ReplayBuffer(10,5)
    for i in range(8): b.add(np.ones(5)*i,i%4,1,np.ones(5)*(i+1),False)
    batch=b.sample(4,np.random.default_rng(1))
    assert batch[0].shape==(4,5)

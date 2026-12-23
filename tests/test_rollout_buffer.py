import torch
from buffers.rollout_buffer import RolloutBuffer

def test_rollout_buffer_shapes_and_returns():
    buf=RolloutBuffer()
    buf.add([0.0,1.0],0,-0.2,1.0,False,False,0.5,0.6)
    buf.add([1.0,0.0],1,-0.3,2.0,True,True,0.6,0.0)
    data=buf.tensors(torch.device("cpu"),gamma=0.99,gae_lambda=0.95)
    assert data["states"].shape==(2,2)
    assert data["actions"].tolist()==[0,1]
    assert torch.isfinite(data["advantages"]).all()
    assert torch.isfinite(data["returns"]).all()

def test_truncation_bootstraps_but_stops_gae_across_reset():
    buf=RolloutBuffer()
    # A truncated transition is not terminated: its delta includes next-state value.
    buf.add([0.0],0,0.0,1.0,False,True,0.5,2.0)
    data=buf.tensors(torch.device("cpu"),gamma=0.9,gae_lambda=0.95)
    assert abs(float(data["returns"][0])-(1.0+0.9*2.0))<1e-5

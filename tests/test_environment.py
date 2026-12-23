from environments.gridworld import GridWorldEnv

def test_env_api_and_observation():
    env=GridWorldEnv(grid_size=8,obstacle_density=0.1)
    obs,info=env.reset(seed=7)
    assert env.observation_space.contains(obs)
    obs,r,term,trunc,info=env.step(3)
    assert env.observation_space.contains(obs)
    assert isinstance(r,float)
    assert isinstance(term,bool) and isinstance(trunc,bool)

def test_fixed_map_goal():
    env=GridWorldEnv(grid_size=5,random_map=False,max_steps=20)
    env.reset(seed=1)
    # From (0,0), move right four and down four.
    for a in [3,3,3,3,1,1,1,1]:
        obs,r,term,trunc,info=env.step(a)
    assert term
    assert info["success"]

from environments.gridworld import GridWorldEnv

def test_env_api_and_observation():
    env=GridWorldEnv(grid_size=8,obstacle_density=0.1)
    obs,info=env.reset(seed=7)
    assert env.observation_space.contains(obs)
    obs,r,term,trunc,info=env.step(3)
    assert env.observation_space.contains(obs)
    assert isinstance(r,float) and isinstance(term,bool) and isinstance(trunc,bool)

def test_fixed_map_goal():
    env=GridWorldEnv(grid_size=5,random_map=False,max_steps=20)
    env.reset(seed=1)
    assert env.obstacles == set()
    for action in [3,3,3,3,1,1,1,1]:
        obs,r,term,trunc,info=env.step(action)
    assert term and info["success"]

def test_randomized_endpoints_are_valid_and_reproducible():
    env=GridWorldEnv(grid_size=8,obstacle_density=0.2,randomize_endpoints=True)
    _,a=env.reset(seed=123); _,b=env.reset(seed=123)
    assert a==b
    assert a["agent_pos"]!=a["goal_pos"]
    assert a["agent_pos"] not in env.obstacles
    assert a["goal_pos"] not in env.obstacles
    assert env._reachable(a["agent_pos"],a["goal_pos"],env.obstacles)

def test_truncation_is_not_termination():
    env=GridWorldEnv(grid_size=5,random_map=False,max_steps=1)
    env.reset(seed=0)
    _,_,terminated,truncated,_=env.step(0)
    assert not terminated and truncated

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
    for action in [3,3,3,3,1,1,1,1]:
        obs,reward,terminated,truncated,info=env.step(action)
    assert terminated and info["success"]

def test_randomized_start_goal_are_distinct_and_reachable():
    env=GridWorldEnv(grid_size=8,randomize_start_goal=True,obstacle_density=0.25)
    for seed in range(20):
        obs,info=env.reset(seed=seed)
        assert info["agent_pos"] != info["goal_pos"]
        assert env._reachable(info["agent_pos"],info["goal_pos"],env.obstacles)
        assert env.observation_space.contains(obs)

def test_truncation_is_not_termination():
    env=GridWorldEnv(grid_size=5,random_map=False,max_steps=1)
    env.reset(seed=0)
    _,_,terminated,truncated,_=env.step(0)
    assert not terminated and truncated

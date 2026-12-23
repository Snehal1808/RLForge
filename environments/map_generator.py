from environments.gridworld import GridWorldEnv


def generate_map(grid_size=10, obstacle_density=0.18, seed=42, ensure_path=True):
    """Generate and return a reproducible obstacle set, start, and goal."""
    env = GridWorldEnv(grid_size=grid_size, obstacle_density=obstacle_density,
                       random_map=True, ensure_path=ensure_path)
    env.reset(seed=seed)
    result = {"obstacles": sorted(env.obstacles), "start": env.agent_pos,
              "goal": env.goal_pos, "grid_size": grid_size}
    env.close()
    return result

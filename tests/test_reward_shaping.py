import pytest

from environments.gridworld import GridWorldEnv


def test_distance_progress_reward_rewards_moving_toward_goal():
    env = GridWorldEnv(
        grid_size=5,
        random_map=False,
        distance_reward_scale=0.5,
        max_steps=20,
    )
    env.reset(seed=1)
    _, reward, terminated, truncated, info = env.step(3)  # right
    assert reward == pytest.approx(-0.5)
    assert not terminated
    assert not truncated
    assert info["agent_pos"] == (1, 0)
    env.close()


def test_distance_progress_reward_penalizes_moving_away():
    env = GridWorldEnv(
        grid_size=5,
        random_map=False,
        distance_reward_scale=0.5,
        max_steps=20,
    )
    env.reset(seed=1, options={"start": (1, 0), "goal": (4, 4), "obstacles": set()})
    _, reward, _, _, info = env.step(2)  # left, away from the goal
    assert reward == pytest.approx(-1.5)
    assert info["agent_pos"] == (0, 0)
    env.close()


def test_zero_distance_reward_scale_preserves_original_step_reward():
    env = GridWorldEnv(grid_size=5, random_map=False, distance_reward_scale=0.0)
    env.reset(seed=1)
    _, reward, _, _, _ = env.step(3)
    assert reward == pytest.approx(-1.0)
    env.close()

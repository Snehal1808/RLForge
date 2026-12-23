import gymnasium as gym


class EpisodeStatsWrapper(gym.Wrapper):
    """Attach episode return/length summaries to terminal info dictionaries."""
    def __init__(self, env):
        super().__init__(env)
        self.episode_return = 0.0
        self.episode_length = 0

    def reset(self, **kwargs):
        self.episode_return = 0.0
        self.episode_length = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_return += float(reward)
        self.episode_length += 1
        if terminated or truncated:
            info = dict(info)
            info["episode_return"] = self.episode_return
            info["episode_length"] = self.episode_length
        return obs, reward, terminated, truncated, info

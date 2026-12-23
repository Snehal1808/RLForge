from training.train import evaluate_agent


def evaluate_across_difficulties(agent, algorithm, device, base_env_config, settings, episodes=100):
    """Evaluate one fixed policy over a list of environment setting dictionaries."""
    results = []
    for index, setting in enumerate(settings):
        env_cfg = {**base_env_config, **setting, "random_map": True, "ensure_path": True}
        metrics = evaluate_agent(agent, env_cfg, algorithm, device, episodes, seed=70000 + index * 10000)
        results.append({"setting": dict(setting), **metrics})
    return results

from training.train import evaluate_agent

def evaluate_across_difficulties(agent,algorithm,device,base_env_config,settings,episodes=100):
    """Evaluate a fixed policy on held-out obstacle/map/endpoint configurations."""
    results=[]
    for index,setting in enumerate(settings):
        env_cfg={**base_env_config,**setting,"random_map":True,"ensure_path":True}
        metrics=evaluate_agent(agent,env_cfg,algorithm,device,episodes,seed=70000+index*10000)
        results.append({"setting":dict(setting),"episodes":episodes,**metrics})
    return results

DEFAULT_ROBUSTNESS_SETTINGS=[
    {"grid_size":10,"obstacle_density":0.10,"randomize_endpoints":True},
    {"grid_size":10,"obstacle_density":0.25,"randomize_endpoints":True},
    {"grid_size":10,"obstacle_density":0.35,"randomize_endpoints":True},
    {"grid_size":12,"obstacle_density":0.18,"randomize_endpoints":True},
    {"grid_size":15,"obstacle_density":0.18,"randomize_endpoints":True},
]

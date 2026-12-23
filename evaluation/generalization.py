from training.train import evaluate_agent

def evaluate_across_difficulties(agent,algorithm,device,base_env_config,settings,episodes=100):
    """Evaluate a fixed observation-size policy on held-out map configurations."""
    base_size=base_env_config["grid_size"]
    results=[]
    for index,setting in enumerate(settings):
        env_cfg={**base_env_config,**setting,"random_map":True,"ensure_path":True}
        if env_cfg["grid_size"]!=base_size:
            raise ValueError("Current flat-observation policy requires the trained grid_size; size transfer needs a variable-size encoder.")
        metrics=evaluate_agent(agent,env_cfg,algorithm,device,episodes,seed=70000+index*10000)
        results.append({"setting":dict(setting),"episodes":episodes,**metrics})
    return results

# Hold grid size constant because the current MLP input dimension is fixed.
DEFAULT_ROBUSTNESS_SETTINGS=[
    {"grid_size":10,"obstacle_density":0.10,"randomize_endpoints":True},
    {"grid_size":10,"obstacle_density":0.25,"randomize_endpoints":True},
    {"grid_size":10,"obstacle_density":0.35,"randomize_endpoints":True},
    {"grid_size":10,"obstacle_density":0.18,"randomize_endpoints":True},
]

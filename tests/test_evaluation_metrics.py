from training.train import _checkpoint_score


def test_ppo_checkpoint_score_uses_sampled_policy_metrics():
    metrics = {
        "success_rate": 0.0,
        "eval_reward": -200.0,
        "stochastic_success_rate": 0.6,
        "stochastic_eval_reward": -80.0,
    }
    assert _checkpoint_score(metrics, "ppo") == 599920.0


def test_dqn_checkpoint_score_uses_greedy_metrics():
    metrics = {"success_rate": 0.2, "eval_reward": -50.0}
    assert _checkpoint_score(metrics, "dqn") == 199950.0


def test_checkpoint_score_uses_reward_when_success_ties():
    low_reward = {"success_rate": 0.0, "eval_reward": -100.0}
    high_reward = {"success_rate": 0.0, "eval_reward": -40.0}
    assert _checkpoint_score(high_reward, "dqn") > _checkpoint_score(low_reward, "dqn")


from training.train import apply_training_curriculum


class DummyEnv:
    obstacle_density = 0.18


def test_curriculum_changes_density_by_episode():
    env = DummyEnv()
    cfg = {
        "curriculum": {
            "enabled": True,
            "phases": [
                {"until_episode": 10, "obstacle_density": 0.0},
                {"until_episode": 20, "obstacle_density": 0.08},
                {"until_episode": 30, "obstacle_density": 0.18},
            ],
        }
    }
    assert apply_training_curriculum(env, cfg, 0) == 0.0
    assert env.obstacle_density == 0.0
    assert apply_training_curriculum(env, cfg, 10) == 0.08
    assert apply_training_curriculum(env, cfg, 20) == 0.18
    assert apply_training_curriculum(env, cfg, 50) == 0.18


def test_disabled_curriculum_leaves_environment_unchanged():
    env = DummyEnv()
    assert apply_training_curriculum(env, {"curriculum": {"enabled": False}}, 0) is None
    assert env.obstacle_density == 0.18


from evaluation.policy_diagnostics import diagnose_ppo_policy
import torch


class FixedLogitModel(torch.nn.Module):
    def forward(self, states):
        logits = torch.tensor([[2.0, 1.0, 0.5, 0.0]], device=states.device).repeat(states.shape[0], 1)
        values = torch.zeros((states.shape[0], 1), device=states.device)
        return logits, values


class FixedPolicyAgent:
    device = torch.device("cpu")
    model = FixedLogitModel()


def test_ppo_diagnostics_compare_greedy_and_sampled_policies():
    report = diagnose_ppo_policy(
        FixedPolicyAgent(),
        {
            "grid_size": 4,
            "obstacle_density": 0.0,
            "max_steps": 5,
            "random_map": True,
            "ensure_path": True,
            "step_reward": -1.0,
            "goal_reward": 10.0,
            "collision_reward": -2.0,
            "timeout_reward": -5.0,
        },
        episodes=2,
        seed=123,
    )
    assert report["episodes"] == 2
    assert "greedy_success_rate" in report
    assert "sampled_success_rate" in report
    assert set(report["action_frequencies"]) == {"0", "1", "2", "3"}
    assert set(report["sampled_action_frequencies"]) == {"0", "1", "2", "3"}
    assert abs(sum(report["action_frequencies"].values()) - 1.0) < 1e-9
    assert abs(sum(report["sampled_action_frequencies"].values()) - 1.0) < 1e-9
    assert len(report["sampled_per_episode"]) == 2



def test_ppo_action_generator_reproduces_sampled_actions():
    import torch
    from agents.ppo import PPOAgent

    cfg = {"learning_rate": 1e-3, "hidden_dim": 16, "minibatch_size": 4,
           "update_epochs": 1, "clip_coef": 0.2, "value_coef": 0.5,
           "entropy_coef": 0.01}
    agent = PPOAgent(8, 4, cfg, torch.device("cpu"))
    state = [0.0] * 8
    first = torch.Generator(device="cpu").manual_seed(1234)
    second = torch.Generator(device="cpu").manual_seed(1234)
    actions_a = [agent.act(state, generator=first)[0] for _ in range(20)]
    actions_b = [agent.act(state, generator=second)[0] for _ in range(20)]
    assert actions_a == actions_b


def test_ppo_action_generator_streams_are_independent():
    import torch
    from agents.ppo import PPOAgent

    cfg = {"learning_rate": 1e-3, "hidden_dim": 16, "minibatch_size": 4,
           "update_epochs": 1, "clip_coef": 0.2, "value_coef": 0.5,
           "entropy_coef": 0.01}
    agent = PPOAgent(8, 4, cfg, torch.device("cpu"))
    state = [0.0] * 8
    first = torch.Generator(device="cpu").manual_seed(1234)
    repeated = torch.Generator(device="cpu").manual_seed(1234)
    different = torch.Generator(device="cpu").manual_seed(4321)
    actions_a = [agent.act(state, generator=first)[0] for _ in range(30)]
    actions_b = [agent.act(state, generator=repeated)[0] for _ in range(30)]
    actions_c = [agent.act(state, generator=different)[0] for _ in range(30)]
    assert actions_a == actions_b
    assert actions_a != actions_c

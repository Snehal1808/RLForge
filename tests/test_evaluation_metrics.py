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

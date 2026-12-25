import json

from evaluation.reporting import save_evaluation_report


def test_evaluation_report_writes_json_and_per_seed_csv(tmp_path):
    report = {
        "checkpoint": "outputs/checkpoints/ppo_seed42_best.pt",
        "algorithm": "ppo",
        "episodes_per_seed": 10,
        "seed_count": 2,
        "per_seed": [
            {"seed": 9000, "success_rate": 0.7, "eval_reward": -20.0},
            {"seed": 19000, "success_rate": 0.8, "eval_reward": -10.0},
        ],
        "summary": {"success_rate": {"mean": 0.75, "std": 0.0707}},
    }
    json_path, csv_path = save_evaluation_report(report, tmp_path)
    saved = json.loads(open(json_path, encoding="utf-8").read())
    assert saved["seed_count"] == 2
    assert "seed,success_rate,eval_reward" in open(csv_path, encoding="utf-8").read()

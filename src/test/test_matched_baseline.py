import json

import pytest
import torch

from training import matchedBaseline as matched


def test_reference_split():
    rows, validation = matched.reference()
    assert sum(row[1] for row in rows[: matched.PRETRAIN]) == 283352
    assert sum(row[1] for row in rows[matched.PRETRAIN :]) == 1708455
    assert len(validation) == 10


@pytest.mark.parametrize("method", ["dqn", "sac"])
@pytest.mark.parametrize("num_envs", [1, 2])
def test_two_phases(method, num_envs, tmp_path, monkeypatch, capsys):
    rows = [(1, 4, 0), (2, 3, 1), (3, 5, 2), (4, 4, 3)]
    _, validation = matched.reference()
    monkeypatch.setattr(matched, "reference", lambda: (rows, validation[:1]))
    monkeypatch.setattr(matched, "PRETRAIN", 2)
    load_config = matched.load_algorithm_config
    evaluate = matched.evaluate_policy

    def config(path):
        values = load_config(path)
        if "evaluation_seeds" in values:
            values.update(evaluation_seeds=[10001], evaluation_interval_episodes=2)
        else:
            values.update(batch_size=2)
        return values

    def short_eval(*args, **kwargs):
        return evaluate(*args, **dict(kwargs, max_steps=2))

    monkeypatch.setattr(matched, "load_algorithm_config", config)
    monkeypatch.setattr(matched, "evaluate_policy", short_eval)
    for phase in ("pretrain", "train"):
        matched.train(method, phase, tmp_path, "cpu", num_envs)
        logs = (tmp_path / f"{phase}.jsonl").read_text().splitlines()
        assert logs[-1] in capsys.readouterr().out
        assert json.loads(logs[-1])["steps"] == (7 if phase == "pretrain" else 16)
        events = [json.loads(line) for line in logs]
        if phase == "pretrain" and num_envs == 1:
            branch = tmp_path / "warm"
            matched.train(method, "train", branch, "cpu", 1, tmp_path / f"{method}.best.pt")
            resumed = [
                json.loads(line) for line in (branch / "train.jsonl").read_text().splitlines()
            ]
            assert [item["slot"] for item in resumed if item["event"] == "scenario"] == [3, 4]
            assert resumed[-1]["steps"] == 16
        assert sum(event["quota"] for event in events if event["event"] == "scenario") == (
            7 if phase == "pretrain" else 9
        )
        assert [event["episode"] for event in events if event["event"] == "validation"] == (
            [2] if phase == "pretrain" else [4]
        )
    state = torch.load(tmp_path / f"{method}.best.pt", weights_only=False)
    assert state["agent"]["algorithm"] == method
    assert state["metadata"]["episode"] in (2, 4)

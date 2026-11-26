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
def test_two_phases(method, tmp_path, monkeypatch, capsys):
    rows = [(1, 4, 0), (2, 4, 1)]
    _, validation = matched.reference()
    monkeypatch.setattr(matched, "reference", lambda: (rows, validation[:1]))
    monkeypatch.setattr(matched, "PRETRAIN", 1)
    load_config = matched.load_algorithm_config
    evaluate = matched.evaluate_policy

    def config(path):
        values = load_config(path)
        if "evaluation_seeds" in values:
            values.update(evaluation_seeds=[10001], evaluation_interval_episodes=1)
        else:
            values.update(batch_size=2)
        return values

    def short_eval(*args, **kwargs):
        return evaluate(*args, **dict(kwargs, max_steps=2))

    monkeypatch.setattr(matched, "load_algorithm_config", config)
    monkeypatch.setattr(matched, "evaluate_policy", short_eval)
    for phase in ("pretrain", "train"):
        matched.train(method, phase, tmp_path, "cpu")
        logs = (tmp_path / f"{phase}.jsonl").read_text().splitlines()
        assert logs[-1] in capsys.readouterr().out
        assert json.loads(logs[-1])["steps"] == (4 if phase == "pretrain" else 8)
    state = torch.load(tmp_path / f"{method}.best.pt", weights_only=False)
    assert state["agent"]["algorithm"] == method
    assert state["metadata"]["episode"] in (1, 2)

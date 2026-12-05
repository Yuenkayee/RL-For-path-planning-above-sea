import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from experiment import planning_batch
from experiment.planning_batch import FACTORS, METHODS, REFERENCE, cases, parameters, save_npz
from experiment.planning_report import interval


def test_formal_schedule_matches_thesis():
    formal = cases(False)
    assert len(formal) == len(set(formal)) == 2700
    assert len(formal) * len(METHODS) == 13500
    assert {seed for _, seed in formal}.isdisjoint(seed for _, seed in cases(True))
    assert FACTORS[REFERENCE - 1] == (1, 12, 16)
    for condition, factors in enumerate(FACTORS, 1):
        assert sum(number == condition for number, _ in formal) == 100
        p = parameters(condition, 842000)
        assert (
            p.weather.storm_area_scale,
            p.weather.maximum_storm_count,
            p.weather.storm_motion_speed_knots,
        ) == factors
        assert p.weather.storm_area_scale_range == (factors[0], factors[0])
        assert p.weather.initial_storm_count == 8
        assert p.weather.storm_motion_direction_deg == 135


def test_pairwise_bootstrap_and_atomic_archive():
    rng = np.random.default_rng(42)
    assert interval([2.5, 2.5, 2.5], rng) == pytest.approx([2.5] * 3)
    assert np.isnan(interval([], rng)).all()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "结果.npz"
        save_npz(path, 动作=[0, 3])
        assert list(path.parent.iterdir()) == [path]
        with np.load(path) as archive:
            assert archive["动作"].tolist() == [0, 3]


def test_pairing_replanning_and_restart(tmp_path, monkeypatch):
    class FollowReference:
        def predict(self, obs, deterministic=True):
            return (3 if obs["action_mask"][3] else 0), {}

        def action_for_plan(self, obs, plan):
            return self.predict(obs)

    monkeypatch.setattr(planning_batch, "policy", lambda *args: FollowReference())
    args = (tmp_path, REFERENCE, 841000, 12)
    planning_batch.run_scene(*args)
    folder = planning_batch.folder_for(*args[:3])
    stamps = {p: p.stat().st_mtime_ns for p in folder.glob("*.npz")}
    assert len(stamps) == 6
    for method in METHODS:
        with np.load(folder / f"{method}.npz") as data:
            trace = data["逐步记录"]
            assert json.loads(data["摘要"].item())["结局"] == "试运行截断"
            assert trace["天气帧"].tolist() == [0] * 9 + [1] * 3
            assert trace["重规划"].tolist() == [True, False] * 6
            assert np.all(trace["决策纳秒"] > 0)
    planning_batch.run_scene(*args)
    assert all(path.stat().st_mtime_ns == stamp for path, stamp in stamps.items())

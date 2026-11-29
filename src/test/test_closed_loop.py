import json
from pathlib import Path

import numpy as np
import pytest

from closed_loop.flight import check_initial_feedback, correction, scenarios
from closed_loop.report import report
from env.returnEnv import ReturnEnv

ROOT = Path(__file__).resolve().parents[2]


def test_scaled_velocity_contract():
    cfg = json.loads((ROOT / "config/closedLoopConfig.json").read_text())
    row = np.zeros(10)
    row[7] = 30.0
    check_initial_feedback(row, cfg)
    for component, channel in [(1, "planning"), (7, "physical")]:
        invalid = row.copy()
        invalid[component] += 1.0
        with pytest.raises(ValueError, match=channel):
            check_initial_feedback(invalid, cfg)


def test_design_and_slew():
    cfg = json.loads((ROOT / "config/closedLoopConfig.json").read_text())
    cases = scenarios(cfg["seed"])
    assert len({row["seed"] for row in cases}) == 243
    raw, sent = correction(
        np.array([1000.0, -100.0, 12]), np.zeros(3), np.array([50.0, 0, 0]), np.zeros(3), cfg, 2.0
    )
    assert raw[0] > 50 and np.linalg.norm(sent) <= 6.000001


def test_feedback_replaces_ideal_motion():
    env = ReturnEnv()
    env.reset(seed=1)
    point = (env.helicopter.x_nm, env.helicopter.y_nm)
    _, _, _, _, info = env.step(3, measured_motion=(point, 1, 90, 2, "storm_collision"))
    assert info["elapsed_seconds"] == 2 and info["helicopter_position_nm"] == point
    assert info["outcome"] == "storm_collision" and env.helicopter.speed_knots == 1


def test_incomplete_report(tmp_path):
    cfg = json.loads((ROOT / "config/closedLoopConfig.json").read_text())
    cases = scenarios(cfg["seed"])
    (tmp_path / "manifest.json").write_text(json.dumps(dict(config=cfg, cases=cases)))
    report(tmp_path)
    folder = tmp_path / "reports"
    assert (
        len(list(folder.glob("fig4-*.png"))) == 10 and len(list(folder.glob("table4-*.csv"))) == 4
    )

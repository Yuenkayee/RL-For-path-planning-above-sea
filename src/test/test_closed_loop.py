import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from closed_loop.animation import render_pair
from closed_loop.flight import (
    check_initial_feedback,
    correction,
    pretest_cases,
    scenarios,
    weather_for_case,
)
from closed_loop.report import report
from env.returnEnv import ReturnEnv
from model.weatherSystem import SimulationParameters
from training.curriculum import DEFAULT_CURRICULUM, parameters_for_stage

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("case", pretest_cases(730001))
def test_pretest_matches_ppo_weather(case):
    stage = next(stage for stage in DEFAULT_CURRICULUM if stage.name == case["curriculum_stage"])
    expected = parameters_for_stage(SimulationParameters.from_json(), stage)
    actual = weather_for_case(case)
    assert actual == expected
    options = {"minimum_route_conflicts": case["minimum_route_conflicts"]}
    env, reference = ReturnEnv(weather_parameters=actual), ReturnEnv(weather_parameters=expected)
    try:
        _, info = env.reset(seed=case["seed"], options=options)
        _, baseline = reference.reset(seed=case["seed"], options=options)
        assert info == baseline
        assert (
            info["episode_config"]["route_conflict_regions"] >= options["minimum_route_conflicts"]
        )
        for _ in range(3):
            assert (
                env.weather_map.global_grid.to_rows() == reference.weather_map.global_grid.to_rows()
            )
            env.weather_system.step()
            reference.weather_system.step()
    finally:
        env.close()
        reference.close()


def test_paired_gif_unequal_durations(tmp_path):
    for mode, length in (("closed", 3), ("kinematic", 5)):
        times = np.arange(length)
        np.savez_compressed(
            tmp_path / f"1-{mode}.npz",
            time=times,
            e=times * 500,
            n=times * 700,
            ship_e=times * 200,
            ship_n=times * 800,
            frame=times % 2,
            weather=np.array([[128], [64]], dtype="u1"),
            shape=[2, 3],
            map_size_nm=[4, 4],
        )
        (tmp_path / f"1-{mode}.json").write_text(json.dumps({"outcome": "success"}))
    with Image.open(render_pair(tmp_path, 1)) as image:
        assert image.n_frames >= 3
        image.seek(image.n_frames - 1)
        assert image.width > image.height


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
    assert {case["curriculum_stage"] for case in cases + pretest_cases(cfg["seed"])} == {
        "full_dynamic_weather"
    }
    assert {case["minimum_route_conflicts"] for case in cases} == {0, 1, 2}
    assert all(3001 <= case["reference_episode"] <= 5000 for case in cases)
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

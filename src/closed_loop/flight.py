"""Paired approach flights. SI/NED internally, knots only at the Simulink boundary."""

import gzip
import json
import math
from pathlib import Path

import numpy as np

from algorithm.ppo import PPOAgent
from env.actionMask import heading_for_residual_action, segment_is_clear
from env.returnEnv import ReturnEnv
from env.termination import inside_map
from model.weatherSystem import SimulationParameters
from training.checkpoint import load_checkpoint
from training.curriculum import (
    DEFAULT_CURRICULUM,
    parameters_for_stage,
    route_conflict_requirement,
    stage_for_episode,
)

KNOT = 0.514444
FIELDS = "time n e d vn ve vd phi theta psi raw_n raw_e raw_d cmd_n cmd_e cmd_d ref_n ref_e ref_d ship_n ship_e action course clearance physical_vn physical_ve physical_vd edge frame".split()


def scenarios(seed):
    config_dir = Path(__file__).resolve().parents[2] / "config"
    config = json.loads((config_dir / "ppoConfig.json").read_text())
    with (config_dir / "ppoReference.csv").open() as reference:
        total = sum(1 for line in reference if line.strip()) - 1
    first_dynamic = next(
        index for index in range(total) if stage_for_episode(index, total).moving_weather
    )
    full_slots = [
        index
        for index in range(total)
        if stage_for_episode(index, total).name == "full_dynamic_weather"
    ]
    cases = []
    for index in range(243):
        slot = full_slots[(2 * index + 1) * len(full_slots) // (2 * 243)]
        stage = stage_for_episode(slot, total)
        conflicts = (
            route_conflict_requirement(
                slot - first_dynamic,
                config["dynamic_route_conflict_probability"],
                config["dynamic_multi_route_conflict_probability"],
            )
            if stage.moving_weather
            else 0
        )
        cases.append(
            dict(
                seed=seed + index,
                curriculum_stage=stage.name,
                minimum_route_conflicts=conflicts,
                reference_episode=slot + 1,
            )
        )
    return cases


def pretest_cases(seed):
    return [
        dict(curriculum_stage=stage, seed=seed - offset, minimum_route_conflicts=required)
        for offset, (stage, required) in enumerate(
            (("full_dynamic_weather", 1), ("full_dynamic_weather", 1), ("full_dynamic_weather", 2)),
            1,
        )
    ]


def check_initial_feedback(row, cfg):
    for name, measured, key in (
        ("planning", row[1:4], "planning_initial_north_knots"),
        ("physical", row[7:10], "trim_north_knots"),
    ):
        expected = np.array([cfg[key], 0, 0])
        if not np.linalg.norm(measured - expected) <= 0.05:
            raise ValueError(f"Initial {name} NED velocity {measured} kn; expected {expected} kn")


def correction(reference, position, feed, previous, cfg, duration):
    raw = feed + 2 / np.pi * np.asarray(cfg["correction_limit_mps"]) * np.arctan(
        (reference - position) / cfg["correction_length_m"]
    )
    limited = raw.copy()
    limited[:2] *= min(1, cfg["horizontal_limit_mps"] / max(1e-12, np.linalg.norm(raw[:2])))
    limited[2] = np.clip(raw[2], -cfg["vertical_limit_mps"], cfg["vertical_limit_mps"])
    delta = limited - previous
    return raw, previous + delta * min(
        1, cfg["slew_mps2"] * duration / max(1e-12, np.linalg.norm(delta))
    )


def weather_for_case(case):
    params = SimulationParameters.from_json()
    stage = next(stage for stage in DEFAULT_CURRICULUM if stage.name == case["curriculum_stage"])
    return parameters_for_stage(params, stage)


def flight(case, cfg, checkpoint, folder, mode, backend=None, limit=1200):
    params = weather_for_case(case)
    env = ReturnEnv(weather_parameters=params)
    obs, initial = env.reset(
        seed=case["seed"],
        options={"minimum_route_conflicts": case.get("minimum_route_conflicts", 0)},
    )
    env.helicopter.speed_knots = cfg["planning_initial_north_knots"]
    env.helicopter.heading_deg = 0.0
    obs = env._observation()
    policy = PPOAgent(
        env.action_count,
        obs,
        seed=0,
        residual_heading_offsets_deg=env.config.residual_heading_offsets_deg,
    )
    load_checkpoint(policy, checkpoint)
    position = np.array(
        [env.helicopter.y_nm * 1852, env.helicopter.x_nm * 1852, -float(cfg["height_m"])]
    )
    altitude = position[2]
    initial_velocity = np.array([cfg["planning_initial_north_knots"] * KNOT, 0.0, 0.0])
    previous = initial_velocity.copy()
    hold = None
    elapsed = 0.0
    steps = []
    frames = []
    samples = []
    event = None
    horizon = env.config.control_step_seconds
    period = cfg["guidance_period_s"]
    sample = cfg["sample_period_s"]
    if (
        not math.isclose(round(horizon / period) * period, horizon)
        or not math.isclose(round(sample / 0.02) * 0.02, sample)
        or sample < 0.02
        or not math.isclose(round(period / sample) * sample, period)
    ):
        raise ValueError("Invalid sampling clocks")
    stem = folder / f"{case['seed']}-{mode}"
    with gzip.open(str(stem) + ".decisions.jsonl.gz", "wt") as decisions:
        for index in range(limit):
            if index % round(env.config.weather_step_seconds / horizon) == 0:
                frames.append(
                    np.packbits(np.array(env.weather_map.global_grid.to_rows(), dtype="u1"))
                )
            action, _ = policy.predict(obs, deterministic=True)
            angle = heading_for_residual_action(
                action, env._reference_heading_deg(), env.config.residual_heading_offsets_deg
            )
            course = np.deg2rad(env.helicopter.heading_deg if angle is None else angle)
            feed = (
                np.array([np.cos(course), np.sin(course), 0]) * env.config.flight_speed_knots * KNOT
                if action
                else np.zeros(3)
            )
            start = position.copy()
            hold = (start.copy() if hold is None else hold) if not action else None
            anchor = start if action else hold
            anchor = anchor.copy()
            anchor[2] = altitude
            plan = env._guidance_plan
            decisions.write(
                json.dumps(
                    dict(
                        t=elapsed,
                        action=action,
                        mask=obs["action_mask"].tolist(),
                        lookahead=env._lookahead_point(),
                        reference_deg=env._reference_heading_deg(),
                        route=[(w.x_nm, w.y_nm, w.time_step) for w in plan.waypoints]
                        if plan
                        else [],
                    )
                )
                + "\n"
            )
            tick_start = elapsed
            event = None
            for _ in range(round(horizon / period)):
                raw, cmd = correction(
                    anchor + feed * (elapsed - tick_start), position, feed, previous, cfg, period
                )
                previous = cmd
                if mode == "kinematic":
                    raw = cmd = feed
                    times = np.linspace(elapsed, elapsed + period, 1 + round(period / sample))
                    vel = np.tile(feed, (len(times), 1))
                    att = np.full_like(vel, np.nan)
                    physical = np.full_like(vel, np.nan)
                else:
                    trace = backend(elapsed, period, cmd / KNOT)
                    times = trace[:, 0]
                    vel = trace[:, 1:4] * KNOT
                    att = trace[:, 4:7]
                    physical = trace[:, 7:10] * KNOT
                    if not samples:
                        check_initial_feedback(trace[0], cfg)
                origin = position.copy()
                displacements = np.cumsum(
                    (vel[1:] + vel[:-1]) * np.diff(times)[:, None] / 2, axis=0
                )
                if not samples:
                    samples.append(
                        [
                            elapsed,
                            *position,
                            *(initial_velocity if mode == "kinematic" else vel[0]),
                            *att[0],
                            *raw,
                            *cmd,
                            *anchor,
                            env.frigate.y_nm * 1852,
                            env.frigate.x_nm * 1852,
                            action,
                            course,
                            np.nan,
                            *physical[0],
                            0,
                            len(frames) - 1,
                        ]
                    )
                for offset in range(1, len(times)):
                    time = float(times[offset])
                    xy0 = position[[1, 0]] / 1852
                    position = origin + displacements[offset - 1]
                    xy = position[[1, 0]] / 1852
                    ship = env.frigate.position_after(time - tick_start)
                    if not inside_map(xy, env.weather_map.area_size_nm):
                        event = "out_of_bounds"
                    elif not segment_is_clear(env.weather_map, xy0, xy):
                        event = "storm_collision"
                    elif (
                        inside_map(ship, env.weather_map.area_size_nm)
                        and math.dist(ship, xy) <= env.config.success_distance_nm
                    ):
                        event = "success"
                    keep = event or math.isclose(
                        (time - tick_start) / sample,
                        round((time - tick_start) / sample),
                        abs_tol=1e-6,
                    )
                    if keep:
                        clearance = (
                            env.weather_system.minimum_storm_clearance_nm(xy)
                            if env.weather_system.cells
                            else np.nan
                        )
                        samples.append(
                            [
                                time,
                                *position,
                                *vel[offset],
                                *att[offset],
                                *raw,
                                *cmd,
                                *(anchor + feed * (time - tick_start)),
                                ship[1] * 1852,
                                ship[0] * 1852,
                                action,
                                course,
                                clearance,
                                *physical[offset],
                                0,
                                len(frames) - 1,
                            ]
                        )
                    if event:
                        break
                elapsed = time
                if event:
                    break
            samples[-1][-2] = 1
            v = vel[offset]
            speed = np.linalg.norm(v[:2])
            h = (
                env.helicopter.heading_deg
                if speed < 1e-6
                else np.degrees(np.arctan2(v[1], v[0])) % 360
            )
            obs, _, term, trunc, info = env.step(
                action,
                measured_motion=(
                    tuple(xy),
                    speed / KNOT,
                    h,
                    min(horizon, elapsed - tick_start),
                    event,
                ),
            )
            steps.append(index + 1)
            if term or trunc:
                event = info["outcome"]
                break
            if (index + 1) % 100 == 0:
                print(f"{case['seed']} {mode} step={index + 1} t={elapsed:g}", flush=True)
    if (
        event == "timeout"
        and not inside_map((env.frigate.x_nm, env.frigate.y_nm), env.weather_map.area_size_nm)
        and elapsed < 7200
    ):
        event = "ship_exit"
    data = np.asarray(samples, dtype=np.float32)
    np.savez_compressed(
        str(stem) + ".npz",
        **{name: data[:, i] for i, name in enumerate(FIELDS)},
        weather=np.asarray(frames),
        shape=env.weather_map.global_grid.shape,
        map_size_nm=env.weather_map.area_size_nm,
    )
    env.close()
    return case | dict(
        area=initial["episode_config"]["storm_area_scale"],
        count=params.weather.maximum_storm_count,
        speed=params.weather.storm_motion_speed_knots,
        initial_storm_count=params.weather.initial_storm_count,
        mode=mode,
        outcome=event or "pretest_cutoff",
        duration=elapsed,
        decisions=len(steps),
        avoidance_decision_steps=info["avoidance_decision_steps"],
        initial=initial["episode_config"],
    )

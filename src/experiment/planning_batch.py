"""论文第4.2节：成对的运动学规划评估，不调用制导内环。"""

import csv
import hashlib
import itertools
import json
import math
import os
import warnings
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from algorithm.dqn import DQNAgent
from algorithm.ppo import PPOAgent
from algorithm.sac import SACAgent
from env.returnEnv import ReturnEnv
from env.scenario import count_nominal_route_conflicts
from inference.onlinePlanner import ClassicalPlannerController
from model.weatherSystem import SimulationParameters, WeatherSystem
from planner.interceptPredictor import predict_intercept
from planner.sippPlanner import SIPPPlanner
from training.checkpoint import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = {
    "PPO": ROOT / "build/checkpoints/ppo_residual_astar_fixed.best.pt",
    "DQN": ROOT / "build/matched/dqn-from-best-20261128-154300/dqn.best.pt",
    "SAC": ROOT / "build/matched/sac-fixed-20261201-091757/sac.best.pt",
}
METHODS = (*WEIGHTS, "SIPP", "A-star")
FACTORS = tuple(itertools.product((1.0, 1.25, 1.5), (8, 12, 16), (0, 16, 32)))
REFERENCE = FACTORS.index((1.0, 12, 16)) + 1
OUTCOMES = ("安全会合", "雷暴碰撞", "直升机越界", "达到时限", "舰船离域")
TRACE = np.dtype(
    [
        ("仿真秒", "u2"),
        ("直升机东", "f4"),
        ("直升机北", "f4"),
        ("舰船东", "f4"),
        ("舰船北", "f4"),
        ("动作", "u1"),
        ("决策前掩码", "u1"),
        ("天气帧", "u1"),
        ("步末间隙", "f4"),
        ("决策纳秒", "u8"),
        ("重规划", "?"),
        ("本步回报", "f4"),
        ("参考航向度", "f4"),
        ("执行航向度", "f4"),
    ]
)
POLICIES = {}


def log(out, message):
    line = f"{datetime.now().astimezone().isoformat(timespec='seconds')}　{message}"
    with (out / "运行日志.txt").open("a", encoding="utf-8") as stream:
        os.write(stream.fileno(), (line + "\n").encode())
    print(line, flush=True)


def cases(trial):
    conditions = (1, REFERENCE, 27) if trial else range(1, 28)
    seeds = [841000] if trial else list(range(842000, 842100))
    with (ROOT / "config/ppoReference.csv").open() as stream:
        used = {int(row["seed"]) for row in csv.DictReader(stream)}
    used.update(row["seed"] for row in json.loads((ROOT / "config/ppoValidation.json").read_text()))
    if used.intersection(seeds):
        raise ValueError("测试种子与训练或选模数据重复")
    return [(condition, seed) for condition in conditions for seed in seeds]


def parameters(condition, seed):
    area, count, speed = FACTORS[condition - 1]
    base = SimulationParameters.from_json()
    weather = replace(
        base.weather,
        storm_area_scale_range=(area, area),
        storm_area_scale=area,
        initial_storm_count=8,
        maximum_storm_count=count,
        storm_motion_speed_knots=speed,
    )
    return replace(base, weather=weather, random_seed=seed)


def folder_for(out, condition, seed):
    return out / f"工况{condition:02d}" / str(seed)


def save_npz(path, **fields):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Stored array in format 3\.0.*", category=UserWarning
        )
        np.savez_compressed(stream, **fields)
    temp.replace(path)


def frame_state(system):
    cells = system.cells
    state = np.asarray([list(vars(cell).values()) for cell in cells], dtype="<f8")
    return (
        len(cells),
        hashlib.sha256(state.tobytes()).hexdigest(),
        np.packbits(np.asarray(system.weather_map.global_grid.to_rows(), dtype=np.uint8)),
    )


def weather_record(params):
    system = WeatherSystem(params)
    counts, signatures, maps = [], [], []
    for minute in range(121):
        if minute:
            system.step()
        count, signature, grid = frame_state(system)
        counts.append(count)
        signatures.append(signature)
        maps.append(grid)
    return dict(
        活动单体数=np.asarray(counts, dtype="u1"),
        单体校验=signatures,
        天气占据=maps,
        网格形状=system.weather_map.global_grid.shape,
        地图海里=params.map_size_nm,
    )


class TimedEnv(ReturnEnv):
    def __init__(self, params, method):
        self.method = method
        self.plan_ns = self.features_ns = 0
        super().__init__(weather_parameters=params)

    def _refresh_guidance(self):
        if self.method == "SIPP" and not isinstance(self._guidance_planner, SIPPPlanner):
            self._guidance_planner = SIPPPlanner(
                horizon_steps=self.planner_config.horizon_steps,
                step_seconds=self.planner_config.planning_step_seconds,
                helicopter_speed_knots=self.config.flight_speed_knots,
            )
        begin = perf_counter_ns()
        super()._refresh_guidance()
        self.plan_ns = perf_counter_ns() - begin

    def _observation(self):
        begin = perf_counter_ns()
        obs = super()._observation()
        self.features_ns = perf_counter_ns() - begin
        return obs


def policy(method, env, obs):
    if method not in WEIGHTS:
        return ClassicalPlannerController(env, env._guidance_planner)
    if method not in POLICIES:
        cls = {"PPO": PPOAgent, "SAC": SACAgent, "DQN": DQNAgent}[method]
        options = (
            dict(residual_heading_offsets_deg=env.config.residual_heading_offsets_deg)
            if method == "PPO"
            else {}
        )
        agent = cls(env.action_count, obs, seed=0, device="cpu", **options)
        load_checkpoint(agent, WEIGHTS[method])
        POLICIES[method] = agent
    return POLICIES[method]


def verify_frame(system, truth, minute):
    count, signature, grid = frame_state(system)
    if (
        signature != truth["单体校验"][minute]
        or count != truth["活动单体数"][minute]
        or not np.array_equal(grid, truth["天气占据"][minute])
    ):
        raise ValueError(f"天气配对不一致：第{minute}分钟")


def actual_conflicts(env, truth):
    from types import SimpleNamespace

    pos = (env.helicopter.x_nm, env.helicopter.y_nm)
    ship = (env.frigate.x_nm, env.frigate.y_nm)
    intercept = predict_intercept(pos, ship, env._frigate_velocity(), env.config.flight_speed_knots)
    shape = truth["网格形状"]
    grids = np.unpackbits(truth["天气占据"], axis=1, count=int(np.prod(shape))).reshape(-1, *shape)
    frames = tuple(
        SimpleNamespace(global_grid=grid, global_resolution_nm=env.weather_map.global_resolution_nm)
        for grid in grids
    )
    return count_nominal_route_conflicts(
        frames, start_nm=pos, intercept=intercept, forecast_step_minutes=1
    ).regions


def run_scene(out, condition, seed, limit):
    folder = folder_for(out, condition, seed)
    folder.mkdir(parents=True, exist_ok=True)
    params = parameters(condition, seed)
    weather_file = folder / "共同天气.npz"
    if not weather_file.exists():
        reference = ReturnEnv(weather_parameters=params)
        try:
            reference.reset(seed=seed)
            save_npz(weather_file, **weather_record(reference.weather_system.parameters))
        finally:
            reference.close()
    with np.load(weather_file) as archive:
        truth = dict(archive)
    identity = None
    for method in METHODS:
        path = folder / f"{method}.npz"
        if path.exists():
            with np.load(path) as archive:
                summary = json.loads(archive["摘要"].item())
                if (summary["种子"], summary["工况"], summary["算法"]) != (seed, condition, method):
                    raise ValueError("存档与场景不符")
        else:
            log(out, f"开始　工况{condition:02d}　种子{seed}　{method}")
            env = TimedEnv(params, method)
            try:
                obs, initial = env.reset(seed=seed)
                if (
                    initial["episode_config"]["storm_area_scale"] != params.weather.storm_area_scale
                    or len(env.weather_system.cells) != 8
                ):
                    raise ValueError("重置后实测天气与设定不符")
                verify_frame(env.weather_system, truth, 0)
                start = (env.helicopter.x_nm, env.helicopter.y_nm)
                ship = (env.frigate.x_nm, env.frigate.y_nm, env.frigate.heading_deg)
                conflicts = actual_conflicts(env, truth)
                agent = policy(method, env, obs)
                previous, length, wait, rewards = start, 0.0, 0.0, 0.0
                trace = []
                outcome = "试运行截断"
                with torch.inference_mode():
                    for _ in range(limit):
                        plan_ns = env.plan_ns
                        env.plan_ns = 0
                        features_ns = env.features_ns
                        mask = sum(int(bit) << i for i, bit in enumerate(obs["action_mask"]))
                        begin = perf_counter_ns()
                        if method in WEIGHTS:
                            action, _ = agent.predict(obs, deterministic=True)
                        else:
                            action, _ = agent.action_for_plan(obs, env._guidance_plan)
                        cost = perf_counter_ns() - begin + plan_ns + features_ns
                        obs, reward, done, truncated, info = env.step(action)
                        rewards += reward
                        pos = info["helicopter_position_nm"]
                        minute = int(env.weather_system.time_minutes)
                        if info["weather_updated"]:
                            verify_frame(env.weather_system, truth, minute)
                        length += math.dist(previous, pos)
                        previous = pos
                        wait += env.config.control_step_seconds if action == 0 else 0.0
                        gap = (
                            env.weather_system.minimum_storm_clearance_nm(pos)
                            if truth["活动单体数"][minute]
                            else np.nan
                        )
                        trace.append(
                            (
                                env.elapsed_seconds,
                                *pos,
                                *info["frigate_position_nm"],
                                action,
                                mask,
                                minute,
                                gap,
                                cost,
                                bool(plan_ns),
                                reward,
                                info["reference_heading_deg"],
                                np.nan
                                if info["executed_heading_deg"] is None
                                else info["executed_heading_deg"],
                            )
                        )
                        if len(trace) % 200 == 0:
                            log(
                                out,
                                f"进度　工况{condition:02d}　种子{seed}　{method}　第{len(trace)}步",
                            )
                        if done or truncated:
                            outcome = {
                                "success": OUTCOMES[0],
                                "storm_collision": OUTCOMES[1],
                                "out_of_bounds": OUTCOMES[2],
                                "timeout": OUTCOMES[3]
                                if env.elapsed_seconds >= 7200
                                else OUTCOMES[4],
                            }[info["outcome"]]
                            break
                trace = np.array(trace, dtype=TRACE)
                gaps = trace["步末间隙"]
                summary = dict(
                    种子=seed,
                    工况=condition,
                    算法=method,
                    结局=outcome,
                    直升机初态=list(start),
                    舰船初态=list(ship),
                    名义冲突段数=conflicts,
                    步数=len(trace),
                    航程=length,
                    用时=env.elapsed_seconds / 60,
                    等待=wait / 60,
                    总回报=rewards,
                    最小间隙=float(np.nanmin(gaps)) if np.isfinite(gaps).any() else None,
                )
                save_npz(
                    path,
                    摘要=json.dumps(summary, ensure_ascii=False, allow_nan=False),
                    逐步记录=trace,
                )
                log(
                    out,
                    f"结束　工况{condition:02d}　种子{seed}　{method}　{outcome}　共{len(trace)}步",
                )
            finally:
                env.close()
        observed = [summary[key] for key in ("直升机初态", "舰船初态", "名义冲突段数")]
        if identity is not None and identity != observed:
            raise ValueError("五种方法初态不一致")
        identity = observed
    return condition, seed

"""Two-phase DQN/SAC training matched to the recorded PPO reference run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from algorithm.common.replayBuffer import Transition
from algorithm.dqn import DQNAgent
from algorithm.sac import SACAgent
from env.returnEnv import ReturnEnv

from .config import load_algorithm_config
from .curriculum import DEFAULT_CURRICULUM, parameters_for_stage, stage_for_episode
from .evaluator import evaluate_policy
from .trainPPO import (
    _evaluation_score,
    _route_conflict_requirement,
    _validate_fixed_evaluation_scenarios,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
PRETRAIN = 750


def reference():
    with (CONFIG / "ppoReference.csv").open() as stream:
        rows = [
            tuple(int(row[key]) for key in ("episode", "steps", "seed"))
            for row in csv.DictReader(stream)
        ]
    validation = json.loads((CONFIG / "ppoValidation.json").read_text())
    seeds = {entry["seed"] for entry in validation}
    if (
        [row[0] for row in rows] != list(range(1, 5001))
        or sum(row[1] for row in rows) != 1991807
        or any(not 1 <= steps <= 1200 or seed in seeds for _, steps, seed in rows)
    ):
        raise ValueError("Invalid or overlapping PPO reference scenarios")
    return rows, validation


def atomic_save(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(method, phase, folder, device):
    rows, validation = reference()
    ppo = load_algorithm_config(CONFIG / "ppoConfig.json")
    options = load_algorithm_config(CONFIG / f"{method}Config.json")
    seeds = tuple(ppo["evaluation_seeds"])
    conflicts = ppo["evaluation_minimum_route_conflicts"]
    interval = ppo["evaluation_interval_episodes"]
    fingerprint = hashlib.sha256(
        b"".join(
            (CONFIG / name).read_bytes()
            for name in (
                "ppoReference.csv",
                "ppoValidation.json",
                "ppoConfig.json",
                f"{method}Config.json",
                "plannerConfig.json",
                "envConfig.json",
                "weatherConfig.json",
            )
        )
    ).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    handoff = folder / "pretrain.resume.pt"
    if phase == "train" and not handoff.exists():
        raise FileNotFoundError(f"Run pretrain first: missing {handoff}")
    log_path = folder / f"{phase}.jsonl"
    env = ReturnEnv()
    base = env._base_weather_parameters
    validation_weather = parameters_for_stage(base, DEFAULT_CURRICULUM[-1])
    with log_path.open("x", buffering=1) as stream:

        def log(event, **values):
            line = json.dumps(dict(event=event, algorithm=method, phase=phase, **values))
            print(line, flush=True)
            print(line, file=stream, flush=True)

        log("start", device=device, reference_steps=1991807, fingerprint=fingerprint)
        actual = _validate_fixed_evaluation_scenarios(
            env, seeds=seeds, minimum_route_conflicts=conflicts, log_dir=folder
        )
        if json.loads(json.dumps(actual)) != validation:
            raise ValueError(
                "Validation scenarios differ from recorded PPO scenarios; check configs and environment"
            )
        total = 0
        best = None
        first = 0 if phase == "pretrain" else PRETRAIN
        last = PRETRAIN if phase == "pretrain" else len(rows)
        agent = None
        for episode, quota, seed in rows[first:last]:
            stage = stage_for_episode(episode - 1, len(rows))
            env._base_weather_parameters = parameters_for_stage(base, stage)
            required = (
                _route_conflict_requirement(
                    episode - 1 - 1750,
                    ppo["dynamic_route_conflict_probability"],
                    ppo["dynamic_multi_route_conflict_probability"],
                )
                if stage.moving_weather
                else 0
            )
            reset = {"minimum_route_conflicts": required}
            obs, _ = env.reset(seed=seed, options=reset)
            if agent is None:
                cls = DQNAgent if method == "dqn" else SACAgent
                agent = cls(env.action_count, obs, device=device, seed=0, **options)
                if first:
                    state = torch.load(handoff, map_location="cpu", weights_only=False)
                    if (
                        state["fingerprint"],
                        state["episode"],
                        state["algorithm"],
                        state["steps"],
                        state["device"],
                    ) != (fingerprint, first, method, sum(row[1] for row in rows[:first]), device):
                        raise ValueError("Pretrain checkpoint is incompatible with this run")
                    agent.load_state_dict(state["agent"])
                    agent.replay = state["replay"]
                    if method == "dqn":
                        agent._rng.setstate(state["exploration_rng"])
                    torch.set_rng_state(state["cpu_rng"])
                    if device == "cuda":
                        torch.cuda.set_rng_state(state["cuda_rng"])
                    total, best = state["steps"], state["best"]
                    del state
            reward_sum = 0.0
            resets = 0
            for step in range(1, quota + 1):
                action, _ = agent.predict(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                agent.observe(Transition(obs, action, reward, next_obs, done))
                if method == "dqn" and step == quota and not done:
                    agent.end_segment()
                metrics = agent.update()
                total += 1
                reward_sum += reward
                obs = next_obs
                if total % 100 == 0:
                    log("progress", steps=total, slot=episode, **metrics)
                if done and step < quota:
                    obs, _ = env.reset(seed=seed, options=reset)
                    resets += 1
            log(
                "scenario",
                slot=episode,
                seed=seed,
                steps=total,
                quota=quota,
                stage=stage.name,
                required_conflicts=required,
                restarts=resets,
                reward=reward_sum,
                last_outcome=info.get("outcome"),
            )
            metadata = dict(episode=episode, steps=total, fingerprint=fingerprint)
            if episode % interval == 0:
                log("validation_start", **metadata)
                result = evaluate_policy(
                    lambda: ReturnEnv(weather_parameters=validation_weather),
                    agent,
                    seeds=seeds,
                    max_steps=1200,
                    reset_options={"minimum_route_conflicts": conflicts},
                )
                score = _evaluation_score(result)
                improved = best is None or score > best
                if improved:
                    best = score
                    atomic_save(
                        dict(agent=agent.state_dict(), metadata=dict(metadata, score=score)),
                        folder / f"{method}.best.pt",
                    )
                log("validation", **metadata, **asdict(result), score=score, improved=improved)
        if phase == "pretrain":
            atomic_save(
                dict(
                    metadata,
                    algorithm=method,
                    device=device,
                    agent=agent.state_dict(),
                    replay=agent.replay,
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                    exploration_rng=agent._rng.getstate() if method == "dqn" else None,
                    best=best,
                ),
                handoff,
            )
        atomic_save(
            dict(agent=agent.state_dict(), metadata=metadata), folder / f"{method}.{phase}.pt"
        )
        log("finished", **metadata, best_score=best)
    env.close()


def main(method):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("pretrain", "train"))
    parser.add_argument("--run-dir", type=Path, default=ROOT / "build" / "matched" / method)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; check the server or explicitly select --device cpu")
    train(method, args.phase, args.run_dir, args.device)

"""Two-phase DQN/SAC training matched to the recorded PPO reference run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from algorithm.common.replayBuffer import Transition
from algorithm.dqn import DQNAgent
from algorithm.sac import SACAgent
from env.returnEnv import ReturnEnv

from .config import load_algorithm_config
from .curriculum import DEFAULT_CURRICULUM, parameters_for_stage, stage_for_episode
from .evaluator import evaluate_policy
from .parallelCollector import Collector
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


def train(method, phase, folder, device, num_envs=1, warm_start_best=None):
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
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
    warm = None
    if warm_start_best is not None:
        if phase != "train" or any(folder.iterdir()):
            raise ValueError("Warm start requires --phase train and a new empty --run-dir")
        warm = torch.load(warm_start_best, map_location="cpu", weights_only=False)
        meta = warm["metadata"]
        slot = meta["episode"]
        if (
            warm["agent"]["algorithm"] != method
            or meta["fingerprint"] != fingerprint
            or not 0 < slot <= len(rows)
            or slot % interval
            or len(meta["score"]) != 3
            or meta["steps"] != sum(row[1] for row in rows[:slot])
        ):
            raise ValueError("Best checkpoint does not match this algorithm or schedule")
        if slot == len(rows):
            raise ValueError("Best checkpoint already completed the entire training budget")
    elif phase == "train" and not handoff.exists():
        raise FileNotFoundError(f"Run pretrain first: missing {handoff}")
    log_path = folder / f"{phase}.jsonl"
    env = ReturnEnv()
    base = env._base_weather_parameters
    validation_weather = parameters_for_stage(base, DEFAULT_CURRICULUM[-1])
    with log_path.open("x", buffering=1) as stream, Collector(num_envs, env) as collector:

        def log(event, **values):
            line = json.dumps(dict(event=event, algorithm=method, phase=phase, **values))
            print(line, flush=True)
            print(line, file=stream, flush=True)

        log(
            "start",
            device=device,
            num_envs=num_envs,
            reference_steps=1991807,
            fingerprint=fingerprint,
        )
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
        if warm is not None:
            first, total, best = slot, meta["steps"], tuple(meta["score"])
            log(
                "warm_start",
                source=str(warm_start_best),
                completed_slots=first,
                steps=total,
                replay_restored=False,
                rng_restored=False,
            )
        last = PRETRAIN if phase == "pretrain" else len(rows)
        agent = None
        cursor = first
        while cursor < last:
            stop = min(last, cursor + num_envs, (cursor // interval + 1) * interval)
            group = rows[cursor:stop]
            scenarios = []
            for episode, _quota, seed in group:
                stage = stage_for_episode(episode - 1, len(rows))
                required = (
                    _route_conflict_requirement(
                        episode - 1 - 1750,
                        ppo["dynamic_route_conflict_probability"],
                        ppo["dynamic_multi_route_conflict_probability"],
                    )
                    if stage.moving_weather
                    else 0
                )
                scenarios.append((stage, seed, required))
            observations = collector.batch("start", enumerate(scenarios))
            if agent is None:
                cls = DQNAgent if method == "dqn" else SACAgent
                agent = cls(env.action_count, observations[0], device=device, seed=0, **options)
                if warm is not None:
                    agent.load_state_dict(warm["agent"])
                    atomic_save(warm, folder / f"{method}.best.pt")
                    warm = None
                elif first:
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
            rewards = [0.0] * len(group)
            restarts = [0] * len(group)
            started, initial_steps = monotonic(), total
            for step in range(1, max(row[1] for row in group) + 1):
                active = [lane for lane, row in enumerate(group) if step <= row[1]]
                batch = [observations[lane] for lane in active]
                actions = (
                    agent.predict_batch(batch) if num_envs > 1 else [agent.predict(batch[0])[0]]
                )
                results = collector.batch(
                    "step",
                    [
                        (lane, (action, step == group[lane][1]))
                        for lane, action in zip(active, actions, strict=True)
                    ],
                )
                for lane, action, result in zip(active, actions, results, strict=True):
                    episode, quota, seed = group[lane]
                    next_obs, reward, done, outcome, reset_obs = result
                    transition = Transition(observations[lane], action, reward, next_obs, done)
                    if method == "dqn":
                        agent.observe(transition, lane)
                        if step == quota:
                            agent.end_segment(lane)
                    else:
                        agent.observe(transition)
                    metrics = agent.update()
                    total += 1
                    rewards[lane] += reward
                    observations[lane] = next_obs if reset_obs is None else reset_obs
                    restarts[lane] += int(reset_obs is not None)
                    if total % 100 == 0:
                        log(
                            "progress",
                            steps=total,
                            slot=episode,
                            steps_per_second=(total - initial_steps) / (monotonic() - started),
                            **metrics,
                        )
                    if step == quota:
                        log(
                            "scenario",
                            slot=episode,
                            seed=seed,
                            steps=total,
                            quota=quota,
                            stage=scenarios[lane][0].name,
                            required_conflicts=scenarios[lane][2],
                            restarts=restarts[lane],
                            reward=rewards[lane],
                            last_outcome=outcome,
                        )
            cursor = episode = stop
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
    parser.add_argument(
        "--warm-start-best",
        type=Path,
        help="Continue after a trusted best checkpoint with an empty replay buffer in a new directory",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="CPU simulation processes per learner; 1 uses the original local environment",
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; check the server or explicitly select --device cpu")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    train(method, args.phase, args.run_dir, args.device, args.num_envs, args.warm_start_best)

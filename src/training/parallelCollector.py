"""Persistent, process-isolated simulation lanes for one off-policy learner."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context

from env.returnEnv import ReturnEnv

from .curriculum import parameters_for_stage


class Lane:
    def __init__(self, env):
        self.env = env
        self.base = env._base_weather_parameters

    def start(self, stage, seed, required):
        self.env._base_weather_parameters = parameters_for_stage(self.base, stage)
        self.reset_args = dict(seed=seed, options={"minimum_route_conflicts": required})
        return self.env.reset(**self.reset_args)[0]

    def step(self, action, last):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        reset_obs = self.env.reset(**self.reset_args)[0] if done and not last else None
        return obs, reward, done, info.get("outcome"), reset_obs


def _initialize():
    global _lane
    _lane = Lane(ReturnEnv())


def _call(method, args):
    return getattr(_lane, method)(*args)


class Collector(ExitStack):
    def __init__(self, count, env):
        super().__init__()
        self.local = Lane(env)
        self.pools = (
            []
            if count == 1
            else [
                self.enter_context(
                    ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=_initialize)
                )
                for _ in range(count)
            ]
        )

    def batch(self, method, requests):
        if not self.pools:
            return [getattr(self.local, method)(*args) for _, args in requests]
        jobs = [self.pools[lane].submit(_call, method, args) for lane, args in requests]
        return [job.result() for job in jobs]

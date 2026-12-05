"""论文第4.2节批量测试入口。"""

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import tomllib
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from packaging.requirements import Requirement

from experiment.planning_batch import (
    FACTORS,
    METHODS,
    WEIGHTS,
    TimedEnv,
    cases,
    log,
    parameters,
    policy,
    run_scene,
)
from experiment.planning_report import chinese_font, report


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def inputs():
    files = [
        *WEIGHTS.values(),
        *(ROOT / "config").glob("*.json"),
        ROOT / "config/ppoReference.csv",
        Path(__file__).resolve(),
    ]
    for sub in ("experiment", "env", "algorithm", "inference", "model", "planner", "training"):
        files.extend((ROOT / "src" / sub).rglob("*.py"))
    hashes = {}
    for path in sorted(files):
        if not path.is_file():
            raise FileNotFoundError(f"缺少测试输入：{path}")
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def hardware():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("check", "pretest", "formal", "report"),
        help="检查、试运行、正式测试或重建报告",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build/ch42-planning", help="输出根目录")
    parser.add_argument(
        "--workers", type=int, default=min(8, os.cpu_count() or 1), help="并行场景进程数"
    )
    parser.add_argument("--trial-steps", type=int, default=1200, help="试运行每回合步数上限")
    parser.add_argument(
        "--report-phase", choices=("pretest", "formal"), default="formal", help="重建哪一批报告"
    )
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.trial_steps <= 1200:
        parser.error("进程数必须为正数，试运行上限须为1至1200步")
    chinese_font()
    if args.mode == "check":
        if not (3, 11) <= sys.version_info[:2] < (3, 14):
            parser.error("需要 Python 3.11 至 3.13")
        with (ROOT / "pyproject.toml").open("rb") as stream:
            for requirement in tomllib.load(stream)["project"]["dependencies"]:
                requirement = Requirement(requirement)
                if version(requirement.name) not in requirement.specifier:
                    parser.error(f"依赖版本不符合要求：{requirement}")
        inputs()
        init_worker()
        env = TimedEnv(parameters(5, 841000), "PPO")
        try:
            obs, _ = env.reset(seed=841000)
            for method in WEIGHTS:
                agent = policy(method, env, obs)
                action, _ = agent.predict(obs, deterministic=True)
                if not obs["action_mask"][action]:
                    raise ValueError(f"{method}自检动作无效")
                print(f"{method}：最佳权重加载与推理通过", flush=True)
            forecast = env.config.weather_step_seconds
            if (
                env.config.control_step_seconds,
                forecast,
                env.config.maximum_episode_minutes,
                env.config.success_distance_nm,
                env.weather_system.parameters.weather.storm_motion_direction_deg,
                env.weather_system.parameters.time_step_minutes,
                env.weather_system.parameters.total_time_minutes,
            ) != (6, 60, 120, 1, 135, 1, 120):
                raise ValueError("基准环境与论文时间、交接或天气设定不符")
        finally:
            env.close()
        print(f"检查通过；正式场景数：{len(cases(False))}，算法数：{len(METHODS)}。")
        return
    trial = (args.report_phase if args.mode == "report" else args.mode) == "pretest"
    folder = args.out / ("试运行" if trial else "正式测试")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "写入锁").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("该批次已有进程在写入")
        path = folder / "场景清单.json"
        if args.mode == "report":
            report(folder, json.loads(path.read_text(encoding="utf-8")))
            return
        schedule = cases(trial)
        workers = min(args.workers, len(schedule))
        limit = args.trial_steps if trial else 1200
        manifest = {
            "模式": "试运行" if trial else "正式测试",
            "场景": schedule,
            "步数上限": limit,
            "三因素（面积倍率、活动数上限、速度节）": FACTORS,
            "每组初始单体数": 8,
            "进程数": workers,
            "处理器": hardware(),
            "平台": platform.platform(),
            "节点": platform.node(),
            "解释器版本": platform.python_version(),
            "张量库版本": str(torch.__version__),
            "数组库版本": np.__version__,
            "算法": METHODS,
            "冻结输入摘要": inputs(),
        }
        payload = json.dumps(manifest, ensure_ascii=False, indent=2)
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            parser.error("输入、硬件或并发设置与清单不符；请使用新的输出根目录")
        if not path.exists():
            if any(p.name != "写入锁" for p in folder.iterdir()):
                parser.error("结果目录非空但没有冻结清单，请使用新目录")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
        log(
            folder,
            f"启动{manifest['模式']}：{len(schedule)}个场景，{workers}个进程，每个场景五种算法",
        )
        errors = 0
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
        ) as pool:
            pending = {pool.submit(run_scene, folder, c, s, limit): (c, s) for c, s in schedule}
            for done, future in enumerate(as_completed(pending), 1):
                try:
                    future.result()
                except Exception:
                    errors += 1
                    log(
                        folder,
                        f"场景异常（不是任务失败）　工况与种子{pending[future]}：\n{traceback.format_exc()}",
                    )
                log(folder, f"批次进度 {done}/{len(schedule)}；异常场景 {errors}")
        report(folder, manifest)
        log(folder, f"报告已生成：{folder / '报告'}；异常场景 {errors}")
        if errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

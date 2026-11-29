"""Chapter 4.3 preregistered paired evaluation; no fallback plant."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from closed_loop.bridge import matlab_worker
from closed_loop.flight import check_initial_feedback, flight, pretest_cases, scenarios


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def reserve(folder, key):
    with (folder.parent / "attempts.jsonl").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        attempts = [json.loads(line) for line in stream]
        unique = {tuple(item) for item in attempts if item[0] == "formal"}
        if (key[0] != "formal" or tuple(key) in unique) and len(attempts) - len(unique) >= 14:
            raise RuntimeError("14 reserve runs exhausted")
        stream.write(json.dumps(key) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def exercise(folder, cfg):
    if (folder / "maneuvers.npz").exists():
        return
    reserve(folder, ["pretest", 0, "maneuvers"])
    commands = [
        [30, 0, 0],
        [0, 30, 0],
        [25, 10, 0],
        [25, -10, 0],
        [0, 0, 0],
        [30, 0, 2],
        [30, 0, -2],
        [30, 0, 0],
    ]
    pieces = []
    previous = None
    with matlab_worker(folder / "maneuvers.log") as backend:
        for index, command in enumerate(commands):
            trace = backend(index * 6, 6, command)
            if previous is not None:
                np.testing.assert_allclose(trace[0], previous, rtol=0, atol=1e-7)
            if index == 0:
                check_initial_feedback(trace[0], cfg)
            pieces.append(trace if index == 0 else trace[1:])
            previous = trace[-1]
    trace = np.concatenate(pieces)
    coarse = round(cfg["sample_period_s"] / 0.02)
    fine = max(1, coarse // 2)

    def integrate(stride):
        grid = trace[::stride]
        return (
            np.sum((grid[1:, 1:4] + grid[:-1, 1:4]) * 0.5 * np.diff(grid[:, 0])[:, None], axis=0)
            * 0.514444
        )

    discrepancy = float(np.linalg.norm(integrate(coarse) - integrate(fine)))
    if discrepancy > cfg["pretest_discretization_m"]:
        raise ValueError(f"Sampling convergence failed: {discrepancy:g} m")
    np.savez_compressed(
        folder / "maneuvers.npz",
        samples=trace.astype("f4"),
        commands=commands,
        endpoint_discrepancy_m=discrepancy,
    )


def replay(out, folder, seed, cfg):
    record = out / "formal" / f"{seed}-kinematic.npz"
    dest = folder / f"{seed}.npz"
    if dest.exists():
        raise ValueError("Diagnostic replay already exists")
    with np.load(record) as data:
        times = data["time"]
        command = np.column_stack([data[key] for key in ("cmd_n", "cmd_e", "cmd_d")])
        duration = cfg["guidance_period_s"]
        pieces = []
        reserve(folder, ["replay", seed, "closed"])
        with matlab_worker(folder / f"{seed}.log") as backend:
            for start in np.arange(0, times[-1] - 0.019, duration):
                end = min(times[-1], start + duration)
                index = np.searchsorted(times, start, side="right")
                segment = backend(float(start), float(end - start), command[index] / 0.514444)
                pieces.append(segment if start == 0 else segment[1:])
        np.savez_compressed(dest, samples=np.concatenate(pieces).astype("f4"), source="kinematic")


def run_pair(case, cfg, checkpoint, folder, phase):
    import torch

    torch.set_num_threads(1)
    for mode in ("kinematic", "closed"):
        dest = folder / f"{case['seed']}-{mode}.json"
        if dest.exists():
            continue
        reserve(folder, [phase, case["seed"], mode])
        print(f"START {phase} {case['seed']} {mode}", flush=True)
        try:
            limit = 1200
            if mode == "closed":
                with matlab_worker(folder / f"matlab-{os.getpid()}.log") as backend:
                    result = flight(case, cfg, checkpoint, folder, mode, backend, limit)
            else:
                result = flight(case, cfg, checkpoint, folder, mode, limit=limit)
        except Exception as exc:
            save(dest.with_suffix(".error.json"), dict(error=str(exc), **case, mode=mode))
            raise
        save(dest, result)
        print(
            f"END {case['seed']} {mode} {result['outcome']} t={result['duration']:.2f}", flush=True
        )
    values = [
        json.loads((folder / f"{case['seed']}-{mode}.json").read_text())
        for mode in ("kinematic", "closed")
    ]
    if values[0]["initial"] != values[1]["initial"]:
        raise ValueError("Unpaired initial scenario")
    if phase == "pretest":
        if any(row["outcome"] == "pretest_cutoff" for row in values):
            raise RuntimeError("Pretest ended without a mission outcome")
        from closed_loop.animation import render_pair

        print(f"GIF {render_pair(folder, case['seed'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["check", "pretest", "formal", "report", "replay"])
    parser.add_argument("--seed", type=int, help="Formal scenario seed for diagnostic replay")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--matlab-sessions", help="Reuse dedicated, logged-in named sessions, e.g. Heli1,Heli2")
    parser.add_argument("--out", type=Path, default=ROOT / "build/closed-loop")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "build/checkpoints/ppo_residual_astar_fixed.best.pt",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config/closedLoopConfig.json")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cfg = json.loads(args.config.read_text())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "report":
        from closed_loop.report import report

        report(out)
        return
    import subprocess

    check_statement = "assert(license('test','Simulink') && license('test','Control_Toolbox') && license('test','Robust_Toolbox'));assert(exist('hinfsyn','file')~=0);disp(version)"
    if args.matlab_sessions is not None:
        from session_pool.client import names_from

        try:
            names = names_from(args.matlab_sessions)
        except ValueError as exc:
            parser.error(str(exc))
        if args.workers > len(names):
            parser.error('--workers must not exceed the number of shared sessions')
        adapter = str(ROOT / 'scripts/session_pool/client.sh')
        os.environ.update(MATLAB_BIN=adapter, HELI_ENGINE_PYTHON=sys.executable, HELI_MATLAB_SESSIONS=','.join(names))
        for name in names:
            subprocess.run([adapter, '-batch', check_statement], env={**os.environ, 'HELI_MATLAB_SESSIONS': name}, check=True, timeout=120)

    matlab = shutil.which(os.getenv("MATLAB_BIN", "matlab"))
    if not matlab:
        parser.error("Set MATLAB_BIN to an installed MATLAB executable")
    inputs = [
        args.checkpoint,
        args.config,
        ROOT / 'config/ppoReference.csv',
        ROOT / 'config/ppoConfig.json',
        *[
            ROOT / "config" / name
            for name in ("envConfig.json", "plannerConfig.json", "weatherConfig.json")
        ],
        *sorted((ROOT / "external/inner_loop").rglob("*.m")),
        ROOT / "external/inner_loop/simu/HELI_CONT_V_NED.slx",
        ROOT / "external/inner_loop/datas/landingParam.mat",
        *sorted((ROOT / "scripts/closed_loop").glob("*.m")),
        *sorted((ROOT / "src/closed_loop").glob("*.py")),
        ROOT / "src/env/returnEnv.py",
        ROOT / "src/training/curriculum.py",
        ROOT / "src/model/weatherSystem.py",
    ]
    manifest = dict(
        inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        config=cfg,
        cases=scenarios(cfg["seed"]),
        pretest_cases=pretest_cases(cfg["seed"]),
    )
    if args.phase == "check" and args.matlab_sessions is None:
        subprocess.run(
            [
                matlab,
                "-batch",
                check_statement,
            ],
            check=True,
        )
    if args.phase == 'check':
        print("Dependencies and input files present. Run pretest to exercise the model.")
        return
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze = out / "manifest.json"
        if freeze.exists() and json.loads(freeze.read_text()) != manifest:
            raise ValueError("Manifest mismatch; choose a new output directory")
        save(freeze, manifest)
        phase = args.phase
        folder = out / phase
        folder.mkdir(exist_ok=True)
        if phase == "replay":
            if args.seed is None:
                parser.error("--seed required for replay")
            replay(out, folder, args.seed, cfg)
            return
        cases = manifest["cases"]
        if phase == "pretest":
            cases = manifest["pretest_cases"]
        elif not (out / "pretest.ok").exists():
            parser.error("Run pretest successfully first")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(run_pair, case, cfg, args.checkpoint, folder, phase) for case in cases
            ]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
        if phase == "pretest":
            exercise(folder, cfg)
            (out / "pretest.ok").write_text("Three full paired flights, animations and maneuver checks completed\n")
        else:
            from closed_loop.report import report

            report(out)


if __name__ == "__main__":
    main()

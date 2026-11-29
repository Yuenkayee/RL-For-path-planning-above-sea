"""Isolated MATLAB process; one model operating point per active flight."""

import json
import os
import socket
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def matlab_worker(log):
    with ExitStack() as stack:
        server = stack.enter_context(socket.socket())
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(1)
        cwd = stack.enter_context(tempfile.TemporaryDirectory())
        stream = stack.enter_context(log.open("a"))
        script = str(ROOT / "scripts/closed_loop").replace("'", "''")
        proc = subprocess.Popen(
            [
                os.getenv("MATLAB_BIN", "matlab"),
                "-batch",
                f"addpath('{script}');heli_worker({server.getsockname()[1]})",
            ],
            cwd=cwd,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"MATLAB exited: see {log}")
                try:
                    connection, _ = server.accept()
                    break
                except TimeoutError:
                    continue
            else:
                raise TimeoutError("MATLAB startup")
            stack.enter_context(connection)
            connection.settimeout(600)
            channel = stack.enter_context(connection.makefile("rwb"))

            def receive():
                data = json.loads(channel.readline())
                if isinstance(data, dict):
                    raise RuntimeError(data["error"])
                return data

            if receive() != "ready":
                raise RuntimeError("Invalid MATLAB handshake")

            def step(start, duration, command):
                channel.write(
                    (
                        json.dumps(
                            dict(op="step", start=start, duration=duration, command=list(command))
                        )
                        + "\n"
                    ).encode()
                )
                channel.flush()
                trace = np.asarray(receive(), dtype=float)
                if (
                    trace.ndim != 2
                    or trace.shape[1] != 10
                    or len(trace) < 2
                    or not np.isfinite(trace).all()
                    or not np.all(np.diff(trace[:, 0]) > 0)
                    or not np.allclose(
                        trace[[0, -1], 0], [start, start + duration], rtol=0, atol=1e-7
                    )
                ):
                    raise ValueError("Invalid model output/time grid")
                return trace

            yield step
            channel.write(b'{"op":"close"}\n')
            channel.flush()
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

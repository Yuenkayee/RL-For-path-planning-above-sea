"""Run one bridge command in an exclusively leased, already shared MATLAB."""

import fcntl
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path


def names_from(text):
    names = [part.strip() for part in text.split(",")]
    if len(set(names)) != len(names) or not all(
        re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", name) for name in names
    ):
        raise ValueError("Provide unique MATLAB names, e.g. Heli1,Heli2,Heli3")
    return names


@contextmanager
def lease(names, directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in names:
        with (directory / name).open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield name
            return
    raise RuntimeError(f"All requested shared sessions are busy: {names}")


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "-batch":
        raise SystemExit("Expected -batch STATEMENT")
    import matlab.engine

    names = names_from(os.environ["HELI_MATLAB_SESSIONS"])
    with lease(names, Path.home() / ".cache/heli-matlab-leases") as name:
        available = matlab.engine.find_matlab()
        if name not in available:
            raise RuntimeError(f"Session {name} not available; visible: {available}")
        print(f"Using MATLAB session {name}", flush=True)
        engine = matlab.engine.connect_matlab(name)
        try:
            engine.addpath(str(Path(__file__).resolve().parent), nargout=0)
            engine.heli_shared_run(str(Path.cwd()), sys.argv[2], nargout=0)
        finally:
            engine.quit()


if __name__ == "__main__":
    main()

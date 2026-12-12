#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Helpers for the rocHPL case.

hpl_tools.py patch <run_rochpl> <copy>
    copy rocHPL's run_rochpl so that its launch line runs ``${PROFILER_TEST_PROF_PREFIX:-} ${rochpl_bin} ...``
    (the profiler wraps the rochpl binary only, not the shell script); prints {"patched": true|false}
hpl_tools.py mpi <mpirun_rochpl>
    {"mpi": <mpi_bin= of rocHPL's MPI launcher script, or ''>}
hpl_tools.py telemetry -- cmd...
    run cmd while every GPU's gpu_metrics file is read every 0.1 s (the sysfs file SMI-based site collectors read);
    exits with cmd's status
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import threading

LAUNCH = re.compile(r"^(.*)\$\{rochpl_bin\} \$\{rochpl_args\}", re.M)


def patch(src: str, dst: str) -> int:
    with open(src) as f:
        text = f.read()
    new, n = LAUNCH.subn(lambda m: m.group(1) + "${PROFILER_TEST_PROF_PREFIX:-} ${rochpl_bin} ${rochpl_args}", text)
    with open(dst, "w") as f:
        f.write(new)
    os.chmod(dst, 0o755)  # nosec B103 - an executable copy of the application's launch script in the work directory
    print(json.dumps({"patched": n > 0}))
    return 0


def mpi(launcher: str) -> int:
    path = ""
    try:
        with open(launcher) as f:
            m = re.search(r"^mpi_bin=(\S+)", f.read(), re.M)
        path = m.group(1) if m else ""
    except OSError:
        pass
    print(json.dumps({"mpi": path}))
    return 0


def telemetry(cmd: list[str]) -> int:
    stop = threading.Event()

    def poll() -> None:
        files = glob.glob("/sys/class/drm/card*/device/gpu_metrics")
        while not stop.is_set():
            for f in files:
                try:
                    with open(f, "rb") as fh:
                        fh.read()
                except OSError:
                    pass
            stop.wait(0.1)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    rc = subprocess.call(cmd)
    stop.set()
    t.join(5)
    return rc


def main(argv: list[str]) -> int:
    if len(argv) >= 4 and argv[1] == "patch":
        return patch(argv[2], argv[3])
    if len(argv) >= 3 and argv[1] == "mpi":
        return mpi(argv[2])
    if len(argv) >= 4 and argv[1] == "telemetry" and argv[2] == "--":
        return telemetry(argv[3:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

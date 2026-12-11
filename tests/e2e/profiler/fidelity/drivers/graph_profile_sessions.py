# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler sessions on HIP-graph replay in several processes, then with a 20 ms wait before the stop.

  python3 graph_profile_sessions.py [repeats]
Runs torch_graph_profile.py (next to this file) with the interpreter running this script: once for 4, 16 and 64 nodes,
`repeats` (default 5) times for 256 to 2,048 nodes, and twice for 256 to 2,048 nodes with GRAPH_STOP_DELAY_S=0.02.
Prints every TORCH_GRAPH line of those processes.
"""

import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def run(sizes, env=None):
    r = subprocess.run(
        [sys.executable, str(HERE / "torch_graph_profile.py"), *map(str, sizes)],
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
        check=False,
    )
    for line in r.stdout.splitlines():
        if line.startswith("TORCH_GRAPH"):
            print(line, flush=True)
    if r.returncode != 0:
        print(f"GRAPH_RUN_FAILED rc={r.returncode} sizes={sizes} {r.stderr[-300:]!r}", flush=True)


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    run([4, 16, 64])
    big = [256, 512, 1024, 2048]
    for _ in range(repeats):
        run(big)
    for _ in range(2):
        run(big, {"GRAPH_STOP_DELAY_S": "0.02"})


if __name__ == "__main__":
    main()

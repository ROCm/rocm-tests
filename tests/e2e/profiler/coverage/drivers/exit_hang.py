# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Does a process hang at exit when it ends while --collection-period windows are still pending? Node side.

  exit_hang.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR --runs N [modes...]

attach_target does 3 s of work; a run counts as hung when it is still alive 40 s after its start (its stacks are saved
with gdb, as root when there is root access, then its process group is killed). Runs are shuffled. Each run prints
``exit_hang mode=<m> run<r> rc= hung=0|1 elapsed=<s>s kernels=<records> done=<DONE lines>``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

import labcommon as lc

FLAGS = {
    "kt": ["--kernel-trace"],
    "kt_cp": ["--kernel-trace", "--collection-period", "1:1:0", "2:1:40"],
    "sys_cp": ["--sys-trace", "--collection-period", "1:1:0", "2:1:40"],
}


def app_pid(launcher: int, app: str) -> int:
    """The attach_target process under the launcher (rocprofv3 execs it, so usually the launcher itself)."""
    for p in [launcher, *lc_children(launcher)]:
        try:
            if Path(f"/proc/{p}/cmdline").read_bytes().split(b"\0")[0].decode(errors="replace") == app:
                return p
        except OSError:
            continue
    return launcher


def lc_children(pid: int) -> list[int]:
    try:
        return [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except OSError:
        return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("modes", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    modes = a.modes or ["kt_cp", "sys_cp", "kt"]
    b = f"{a.bin}/attach_target"
    if not os.access(b, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={b}")
        return 1
    env = lc.base_env(a.rocm, a.gpu)
    v3 = f"{a.rocm}/bin/rocprofv3"
    td = Path(tempfile.mkdtemp(prefix="eh_", dir=lc.SHM))
    items = [(m, r) for r in range(1, a.runs + 1) for m in modes]
    random.shuffle(items)
    for m, r in items:
        d = td / m
        lc.rm(d)
        log_path = out / f"{m}_r{r}.log"
        start = time.time()
        with open(log_path, "w") as lf:
            p = subprocess.Popen(
                [v3, *FLAGS[m], "--output-format", "csv", "-d", str(d), "-o", "run", "--", b, "3", "200"],
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            hung = 0
            while p.poll() is None:
                time.sleep(2)
                if time.time() - start > 40:
                    hung = 1
                    target = app_pid(p.pid, b)
                    lc.gdb_stacks(int(target), out / f"{m}_r{r}_gdb.txt")
                    lc.kill_group(p.pid)
                    break
            rc = lc.shell_rc(p.wait())
        n = sum(max(0, len(lc.csv_rows(f))) for f in d.rglob("*kernel_trace.csv")) if d.is_dir() else 0
        done = lc.count_lines(lc.read(log_path), r"^DONE")
        lc.log(
            f"exit_hang mode={m} run{r} rc={rc} hung={hung} elapsed={int(time.time() - start)}s kernels={n} "
            f"done={done}"
        )
        lc.drop_out(d)
    lc.rm(td)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

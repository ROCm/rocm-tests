# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Window APIs in PyTorch under rocprofv3 --kernel-trace, node side.

  ct_window.py --rocm R --out O --gpu G --python TORCH_PYTHON

Runs torch_window_api.py without a window, with torch.cuda.profiler.start/stop (alone and with --selected-regions) and
with ROCTx roctxProfilerResume/Pause and --selected-regions; prints ``window mode=<m> opts=[<opts>] rc= kernels=``, and
``window roctx_library_missing=1`` when the ROCm build under test has no ROCTx library.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import labcommon as lc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--python", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = lc.base_env(a.rocm, a.gpu)
    script = str(Path(__file__).resolve().parent / "torch_window_api.py")
    tmp = Path(tempfile.mkdtemp(prefix="rpo_ct_", dir=lc.SHM))
    for m, o in (("none", ""), ("torch", ""), ("torch", "--selected-regions"), ("roctx", "--selected-regions")):
        d = tmp / f"w_{m}_{'sel' if o else ''}"
        rc = lc.run(
            [
                f"{a.rocm}/bin/rocprofv3",
                "--kernel-trace",
                *o.split(),
                "--output-format",
                "csv",
                "-d",
                str(d),
                "-o",
                "run",
                "--",
                a.python,
                script,
                m,
            ],
            env=env,
            timeout=900,
            cwd=tmp,
            out=f"{d}.log",
        )
        n = len(lc.csv_rows(lc.find_first(d, "*kernel_trace.csv")))
        lc.log(f"window mode={m} opts=[{o}] rc={rc} kernels={n}")
        log = Path(f"{d}.log")
        if m == "roctx" and log.is_file() and "ROCTX_LIBRARY_MISSING" in log.read_text(errors="replace"):
            lc.log("window roctx_library_missing=1")
    lc.drop_out(tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

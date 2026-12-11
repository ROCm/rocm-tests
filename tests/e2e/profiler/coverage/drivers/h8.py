# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host-trap PC sampling in process A and --pmc in process B on the same GPU for a long time, node side.

  h8.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR --secs S

Watches the kernel log (lines about this GPU), A's progress and B's completed runs every 10 s; stops at the first sign
of a hang (``STOP: possible hang``) and runs a short health check on the GPU. Never resets the GPU itself.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

import labcommon as lc

FAULT = re.compile(r"\b(faults?|hang|hung|time ?out|timed out|reset(ting)?|hws|wedged)\b|\b(error|failed)\b", re.I)
KLOG_TS = re.compile(r"^\[ *(\d+\.\d+)\]")
BDF_RE = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def klog() -> list[str]:
    """Kernel-log lines (node_helper klog; [] when the log cannot be read)."""
    return lc.kernel_log.lines()[0]


def since(mark: float) -> list[str]:
    return lc.kernel_log.since(mark, limit=1 << 30) or []


def gpu_bdf(gpu: str) -> str:
    n = lc.gpu_node(gpu)
    if n is None:
        return ""
    p = lc.props_of(n)
    loc = p.get("location_id", 0)
    return f"{p.get('domain', 0):04x}:{loc >> 8:02x}:{(loc >> 3) & 31:02x}.{loc & 7:x}"


def own(lines: list[str], bdf: str) -> list[str]:
    """Lines that name this GPU's PCI address or no address at all."""
    return [x for x in lines if not bdf or bdf in x or not BDF_RE.search(x)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--secs", type=int, default=600)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = lc.base_env(a.rocm, a.gpu)
    v3, ta, pb = f"{a.rocm}/bin/rocprofv3", f"{a.bin}/attach_target", f"{a.bin}/pmc_fixed"
    for b in (ta, pb):
        if not os.access(b, os.X_OK):
            lc.log(f"LAB_INFRA_ERROR missing_binary={b}")
            return 1
    lines = klog()
    if not lines:
        lc.log("LAB_INFRA_ERROR kernel_log_not_readable")
        return 1
    stamps = [float(m.group(1)) for m in (KLOG_TS.match(x) for x in lines) if m]
    d0 = stamps[-1] if stamps else 0.0
    bdf = gpu_bdf(a.gpu)
    lc.log(f"[{time.strftime('%T')}] start: dmesg mark={d0} gpu={a.gpu} bdf={bdf} secs={a.secs}")
    al = out / "a.log"
    f = open(al, "w")  # noqa: SIM115 - closed below
    pa = subprocess.Popen(
        [
            v3,
            "--pc-sampling-unit",
            "time",
            "--pc-sampling-method",
            "host_trap",
            "--pc-sampling-interval",
            "1000",
            "-f",
            "csv",
            "-d",
            str(out / "a"),
            "-o",
            "run",
            "--",
            ta,
            str(a.secs),
            "200",
        ],
        env=dict(env, ROCPROFILER_PC_SAMPLING_BETA_ENABLED="on"),
        stdout=f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    f.close()
    time.sleep(8)
    stop = threading.Event()
    bl = out / "b.log"
    bl.write_text("")

    def loop_b():
        k, end = 0, time.time() + a.secs - 15
        shm = Path(tempfile.mkdtemp(prefix="h8b_", dir=lc.SHM))
        while time.time() < end and not stop.is_set():
            rc = lc.run(
                [
                    v3,
                    "--pmc",
                    "SQ_WAVES",
                    "GRBM_COUNT",
                    "-f",
                    "csv",
                    "-d",
                    str(shm),
                    "-o",
                    "run",
                    "--",
                    pb,
                    "a",
                    "2000",
                    "20000",
                ],
                env=env,
                timeout=120,
                out=out / "b_last.log",
            )
            k += 1
            rows = len(lc.csv_rows(lc.find_first(shm, "*counter_collection.csv")))
            with open(bl, "a") as fb:
                fb.write(f"b run={k} rc={rc} rows={rows}\n")
            lc.rm(shm)
            shm.mkdir()
            if rc != 0:
                (out / f"b_fail_{k}.log").write_text(lc.read(out / "b_last.log"))
        lc.rm(shm)

    tb = threading.Thread(target=loop_b, daemon=True)
    tb.start()
    hang, last_steps, stall = 0, 0, 0
    while pa.poll() is None:
        time.sleep(10)
        new = [x for x in own([x for x in since(d0) if re.search(r"(?i)amdgpu|kfd", x)], bdf) if FAULT.search(x)][:5]
        steps = lc.count_lines(lc.read(al), "^STEP")
        stall = stall + 1 if steps <= last_steps else 0
        last_steps = steps
        btxt = lc.read(bl)
        b_fail = sum(1 for x in btxt.splitlines() if "rc=0" not in x)
        lc.log(
            f"[{time.strftime('%T')}] a_steps={steps} b_runs={len(btxt.splitlines())} b_fail={b_fail} "
            f"dmesg_new_errors={len(new)}"
        )
        if new or stall >= 3:
            hang = 1
            lc.log(f"[{time.strftime('%T')}] STOP: possible hang (stall={stall})")
            (out / "dmesg_errors.txt").write_text("\n".join(new))
            break
    stop.set()
    if hang:
        pa.terminate()
    ra = lc.shell_rc(pa.wait())
    tb.join(timeout=180)
    sl = since(d0)
    (out / "dmesg_since_start.txt").write_text("\n".join(sl))
    btxt = lc.read(bl)
    samples = len(lc.csv_rows(lc.find_first(out / "a", "*pc_sampling_host_trap.csv")))
    lc.log(
        f"[{time.strftime('%T')}] end: hang={hang} a_rc={ra} a_steps={lc.count_lines(lc.read(al), '^STEP')} "
        f"a_samples={samples} b_runs={len(btxt.splitlines())} "
        f"b_fail={sum(1 for x in btxt.splitlines() if 'rc=0' not in x)} dmesg_new_lines={len(sl)}"
    )
    rc, so, se = lc.capture([pb, "a", "100", "1000"], env=env, timeout=60)
    lc.log(f"[{time.strftime('%T')}] health rc={rc} {((so + se).strip().splitlines() or [''])[-1]}")
    lc.drop_big(out / "a", 5 << 20, "*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU performance level (power_dpm_force_performance_level) of a GPU under test, for device-counting cases (read only).

On RDNA GPUs (gfx1100 up to, not including, gfx1250) whose kernel has no KFD profiler interface v2, rocprofiler-sdk
needs the level 'profile_standard' for counter collection, as the rocprofv3 documentation says ("Setting GPU performance
level for PMC profiling"); every counter-collecting process prints the SDK warning naming that fix. At another level
device counting reads 0: a documented precondition not met, not a defect.

  perf_level_info.py info <gpu>      'perf_level gpu=.. level=.. kfd_profiler=.. perf_level_needed=..' (ROCr index)
  perf_level_info.py doctor          'doctor rc=.. perf_level_lines=N': rocprofv3 --doctor lines about the level
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

TOPO = Path("/sys/class/kfd/kfd/topology/nodes")
DOCTOR_RE = re.compile(r"perf(ormance)?[ _-]?level|power_dpm|profile_standard|stable_std", re.I)


def gpu_nodes():
    out = []
    for n in (
        sorted((p for p in TOPO.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)) if TOPO.exists() else []
    ):
        try:
            props = dict(x.split(None, 1) for x in (n / "properties").read_text().splitlines() if " " in x)
        except OSError:
            continue
        if int(props.get("simd_count", "0")) > 0:
            out.append(props)
    return out


def level_file(props):
    minor = props.get("drm_render_minor", "").strip()
    return Path(f"/sys/class/drm/renderD{minor}/device/power_dpm_force_performance_level")


def read_level(path):
    try:
        return path.read_text().strip() or "unknown"
    except OSError:
        return "unknown"


def _ioc(d, nr, size):
    return (d << 30) | (size << 16) | (ord("K") << 8) | nr


def kfd_profiler():
    """(KFD ioctl version, profiler interface version or 0): the query rocprofiler-sdk makes before counter
    collection."""
    try:
        fd = os.open("/dev/kfd", os.O_RDWR | os.O_CLOEXEC)
    except OSError:
        return "NA", 0
    try:
        v = bytearray(8)
        fcntl.ioctl(fd, _ioc(2, 0x01, 8), v)
        major, minor = struct.unpack("II", v)
        for nr in (0x28, 0x86):  # profiler ioctl of newer KFD, then the number older driver packages use
            a = bytearray(struct.pack("II8I", 2, 0, *([0] * 8)))
            try:
                fcntl.ioctl(fd, _ioc(3, nr, 40), a)
                return f"{major}.{minor}", struct.unpack("II8I", a)[2]
            except OSError:
                pass
        return f"{major}.{minor}", 0
    finally:
        os.close(fd)


def info(g):
    nodes = gpu_nodes()
    kfd, prof = kfd_profiler()
    if not g.isdigit() or int(g) >= len(nodes):
        return f"perf_level gpu={g} level=unknown reason=gpu_not_in_kfd_topology"
    p = nodes[int(g)]
    ver = int(p.get("gfx_target_version", "0"))
    f = level_file(p)
    applies = int(110000 <= ver < 120500 and prof <= 1)
    return (
        f"perf_level gpu={g} level={read_level(f)} gfx_target_version={ver} kfd_ioctl={kfd} "
        f"kfd_profiler={prof or 'none'} perf_level_needed={applies} file={f}"
    )


def doctor():
    try:
        r = subprocess.run(["rocprofv3", "--doctor"], capture_output=True, text=True, timeout=300)
        text, rc = r.stdout + r.stderr, r.returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"doctor rc=NA perf_level_lines=NA reason={type(e).__name__}"
    summ = next((x.strip() for x in text.splitlines() if "Summary:" in x), "no_Summary_line")
    return (
        f"doctor rc={rc} perf_level_lines={sum(1 for x in text.splitlines() if DOCTOR_RE.search(x))} "
        f"summary={summ.replace(' ', '_')[:120]}"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["info"] and len(sys.argv) == 3:
        print(info(sys.argv[2]))
    elif sys.argv[1:] == ["doctor"]:
        print(doctor())
    else:
        sys.exit(__doc__)

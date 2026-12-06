# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hardware profile of the GPU under test (topology, counters, profiling features), cached per pytest session.

Built on the node by ``profiler_node.py hw-profile``; cached on the controller in one file per (session, host, visible
GPUs, rocprofv3-avail) under a ``filelock`` so xdist workers build it once. A profile built while another process used
the GPU (``pcs_busy``) is kept for 60 s only: PC-sampling availability is unknown then.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

from filelock import FileLock

BUSY_MAX_AGE_S = 60.0

# Counters whose name differs by family: the CDNA (gfx9) name and its RDNA (gfx10+) equivalent.
COUNTER_EQUIV = {
    "TCC_HIT": "GL2C_HIT",
    "TCC_MISS": "GL2C_MISS",
    "TCC_REQ": "GL2C_REQ",
    "TCC_HIT_sum": "GL2C_HIT",
    "TCC_MISS_sum": "GL2C_MISS",
    "TCC_REQ_sum": "GL2C_REQ",
}


def session_key(run_id: str) -> str:
    """One key for every xdist worker of a session (their run ids differ), else the run id."""
    return os.environ.get("PYTEST_XDIST_TESTRUNUID") or run_id


def load(node, cache_dir: str | pathlib.Path, session: str) -> dict:
    """The profile of the node's selected GPU, built once per session (session = session_key(run_ctx.run_id))."""
    f = node.facts()
    key = hashlib.sha256(
        "|".join(
            [session, f.get("hostname", ""), f.get("rocr_visible_devices", ""), f.get("rocprofv3_avail", "")]
        ).encode()
    ).hexdigest()[:16]
    cache_dir = pathlib.Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"hw_profile_{key}.json"
    with FileLock(str(path) + ".lock", timeout=900):
        try:
            prof = json.loads(path.read_text())
            if not (prof.get("pcs_busy") and time.time() - path.stat().st_mtime > BUSY_MAX_AGE_S):
                return prof
        except (OSError, ValueError):
            pass
        prof = node.call("hw-profile", timeout=600)[1]
        path.write_text(json.dumps(prof, indent=1))
        return prof


def counter(name: str, prof: dict) -> str:
    """`name` if this GPU has it, else its family equivalent if that exists, else ''. `name` when the counter list could
    not be read (avail_ok false): unknown is not absent, so the test runs and shows the tool's error."""
    have = set(prof.get("counters", []))
    if name in have or (not have and prof.get("avail_ok") is False):
        return name
    alt = COUNTER_EQUIV.get(name) or {v: k for k, v in COUNTER_EQUIV.items() if not k.endswith("_sum")}.get(name)
    return alt if alt in have else ""


def supports(feature: str, prof: dict) -> bool:
    """pcs, pcs_host_trap, pcs_stochastic, spm, att, xnack. True for the rocprofv3-avail features when the counter list
    could not be read: unknown is not unsupported, so the test runs and shows the tool's error instead of skipping."""
    if prof.get("avail_ok") is False and feature in ("pcs", "pcs_host_trap", "pcs_stochastic", "spm"):
        return True
    if prof.get("pcs_busy") and feature in ("pcs", "pcs_host_trap", "pcs_stochastic"):
        return True
    return {
        "pcs": bool(prof.get("pcs_methods")),
        "pcs_host_trap": "host_trap" in prof.get("pcs_methods", []),
        "pcs_stochastic": "stochastic" in prof.get("pcs_methods", []),
        "spm": bool(prof.get("spm")),
        "att": bool(prof.get("att")),
        "xnack": bool(prof.get("xnack")),
    }.get(feature, False)


def se_mask(kind: str, prof: dict) -> str:
    """Thread-trace shader-engine mask: 'all' (every SE of the GPU), 'first-per-xcc' (SE 0 of each XCC)."""
    se, per = int(prof.get("se_count") or 32), int(prof.get("se_per_xcc") or 4)
    m = sum(1 << (x * per) for x in range(max(1, se // per))) if kind == "first-per-xcc" else (1 << min(se, 32)) - 1
    return f"0x{m & 0xFFFFFFFF:x}"


def shell_rc(rc: int) -> int:
    """An exit status as a shell reports it: a process killed by signal N is 128 + N (Popen gives -N)."""
    return 128 - rc if rc < 0 else rc

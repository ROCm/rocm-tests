# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Profiler-related environment that framework container images set (measurement; needs docker on the node).

For the image of every running container, the ROCPROFILER*, ROCP_*, HSA_*, HIP_*, AMD_*, GPU_MAX* and DEBUG_CLR*
variables of its configuration are listed, and images that set ROCPROFILER_QUEUE_INTERPOSITION=0 (which forces the
queue-replacement path on every profiled process) are counted. Passes when it ran; skipped (BLOCKED) without docker
access or without running containers.
"""

from __future__ import annotations

import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import BLOCKED, Verdict
from tests.e2e.profiler._context import CaseContext

VARS = re.compile(r"^(ROCPROFILER|ROCP_|HSA_|HIP_|AMD_|GPU_MAX|DEBUG_CLR)")
FORCED = "ROCPROFILER_QUEUE_INTERPOSITION=0"


def profiler_env(env_lines: str) -> list[str]:
    return [x for x in (env_lines or "").splitlines() if VARS.match(x)]


def run(ctx: CaseContext) -> Verdict:
    if not ctx.sh("command -v docker").ok:
        return Verdict(BLOCKED, reason="docker not found on the node")
    ps = ctx.sh("docker ps --format '{{.Image}}'")
    imgs = sorted({x.strip() for x in (ps.stdout if ps.ok else "").splitlines() if x.strip()})
    if not imgs:
        return Verdict(BLOCKED, reason="no running containers or no docker access")
    forced = 0
    ev: dict = {}
    for i in imgs:
        r = ctx.sh(f"docker image inspect {join([i])} --format '{{{{range .Config.Env}}}}{{{{println .}}}}{{{{end}}}}'")
        env = profiler_env(r.stdout if r.ok else "")
        ctx.log(f"image={i} env=[{' '.join(env)}]")
        forced += int(FORCED in env)
        ev[i] = env
    return Verdict.from_findings(
        [],
        evidence={"images": len(imgs), "images_forcing_queue_replacement": forced, "env": ev, "kind": "measurement"},
        metrics={"images": float(len(imgs)), "images_forcing_queue_replacement": float(forced)},
    )

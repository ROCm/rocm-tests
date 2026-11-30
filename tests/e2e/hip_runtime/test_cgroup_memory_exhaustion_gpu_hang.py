# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""HIP submission must return when the process sits at its cgroup v1 memory cap.

Validates:
    1. A HIP submit (async copy, kernel launch, stream sync) issued after host
       memory charged to a 32 GiB cgroup v1 cap is exhausted returns in under
       10 seconds. Any HIP status counts, including ``hipErrorLaunchTimeOut``.
    2. The workload reports no hang and no harness error.

Prerequisites:
    - Linux host with the cgroup v1 memory controller under ``/sys/fs/cgroup/memory``
      and sudo rights to create and write the cgroup.
    - About 32 GiB of free host RAM headroom so the cgroup fill can reach the cap
      without killing system processes.

Without them the test skips. Markers are injected by the ``tests/e2e/hip_runtime``
category profile; only ``runtime.*`` is explicit.
"""

from __future__ import annotations

import re
import shlex

import pytest

_CGROUP = "/sys/fs/cgroup/memory/cgroup_memory_exhaustion_gpu_hang"
_LIMIT_BYTES = 32 * 1024**3
_UNLIMITED = 9223372036854771712
_WORKLOAD_TIMEOUT_SECS = 300
_RUN_TIMEOUT_SECS = 420.0

_RESULT_PASS_RE = re.compile(r"^\s*RESULT\s*:\s*PASS\s*$", re.MULTILINE)
_NO_HANG_RE = re.compile(r"^\s*Assert no hang\s*:\s*met\s*$", re.MULTILINE)
_IN_TIME_RE = re.compile(r"^\s*Assert < 10 s\s*:\s*met\s*$", re.MULTILINE)

# Static script; every value arrives through the environment (see the test body).
_RUN_SCRIPT = r"""
set -u
reap() {
  [ -d "$CG" ] || return 0
  pids="$(cat "$CG/cgroup.procs" 2>/dev/null || true)"
  if [ -n "$pids" ]; then
    echo $UNLIMITED | sudo -n tee "$CG/memory.limit_in_bytes" >/dev/null || true
    if [ -e "$CG/memory.memsw.limit_in_bytes" ]; then
      echo $UNLIMITED | sudo -n tee "$CG/memory.memsw.limit_in_bytes" >/dev/null || true
    fi
    sleep 0.5
    sudo -n kill -9 $pids 2>/dev/null || true
    sleep 0.2
  fi
  sudo -n rmdir "$CG" 2>/dev/null || true
}
WORK="$(mktemp -d)"
trap 'reap; rm -rf "$WORK"' EXIT
reap
sudo -n mkdir -p "$CG" || exit 2
echo $LIMIT_BYTES | sudo -n tee "$CG/memory.limit_in_bytes" >/dev/null || exit 2
if [ -e "$CG/memory.memsw.limit_in_bytes" ]; then
  echo $LIMIT_BYTES | sudo -n tee "$CG/memory.memsw.limit_in_bytes" >/dev/null || exit 2
fi
timeout --foreground $WORKLOAD_TIMEOUT \
  sudo -n env CG_PROCS="$CG/cgroup.procs" TARGET_USER="$(id -un)" ROCM_PATH="$ROCM_PATH" \
    LD_LIBRARY_PATH="$LD_LIBRARY_PATH" WORKLOAD="$WORKLOAD" RESULT_PATH="$WORK/result.txt" \
    ${ROCR_VISIBLE_DEVICES:+ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES} \
    bash -c 'echo $$ >"$CG_PROCS" && exec runuser -u "$TARGET_USER" -- \
      env ROCM_PATH="$ROCM_PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$WORKLOAD" "$RESULT_PATH"'
rc=$?
case "$rc" in 0|1|2) exit "$rc" ;; *) echo "workload terminated abnormally (status $rc)"; exit 1 ;; esac
"""


@pytest.mark.runtime.medium
def test_cgroup_memory_exhaustion_gpu_hang(
    target_executor,
    memory_cgroup_v1_host: None,
    cgroup_memory_exhaustion_binary: str,
    ld_path: dict,
    rock_dir: str,
):
    """Assert a HIP submit returns within 10 s once the 32 GiB memory cgroup is exhausted."""
    env = (
        f"env CG={shlex.quote(_CGROUP)} LIMIT_BYTES={_LIMIT_BYTES} UNLIMITED={_UNLIMITED} "
        f"WORKLOAD_TIMEOUT={_WORKLOAD_TIMEOUT_SECS} ROCM_PATH={shlex.quote(rock_dir)} "
        f"LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])} "
        f"WORKLOAD={shlex.quote(cgroup_memory_exhaustion_binary)}"
    )
    result = target_executor.run(f"{env} bash -c {shlex.quote(_RUN_SCRIPT)}", timeout=_RUN_TIMEOUT_SECS)

    detail = f"exit={result.exit_code}\nstdout: {result.stdout[-3000:]}\nstderr: {result.stderr[:500]}"
    assert result.exit_code != 2, f"harness error (cgroup, HIP init/warmup or fill failure):\n{detail}"
    assert result.exit_code == 0, f"submission hung, was slow, or the workload was killed:\n{detail}"
    assert _RESULT_PASS_RE.search(result.stdout), f"workload did not report RESULT: PASS:\n{detail}"
    assert _NO_HANG_RE.search(result.stdout), f"no-hang assertion not met:\n{detail}"
    assert _IN_TIME_RE.search(result.stdout), f"10 s recovery assertion not met:\n{detail}"

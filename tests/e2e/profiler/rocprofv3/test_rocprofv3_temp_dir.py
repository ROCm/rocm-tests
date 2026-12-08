# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocprofv3_temp_dir.py -- rocprofv3 keeps its trace when the working directory cannot hold its temporary files.

rocprofv3 writes temporary trace data to ``<cwd>/.rocprofv3`` unless ``ROCPROF_TMPDIR`` is set, whatever
``--output-directory`` says. A working directory where that directory cannot be created must not cost the trace: a
read-only directory, or ``/tmp`` on a shared host once another user's run has created ``/tmp/.rocprofv3``.

The workload is ``src/trace_work.cpp``, built once per session by the ``trace_workload`` fixture.

Markers: hw.gpu, layer.runtime, e2e.stack, os.linux, ci.nightly (one GPU, a few seconds per case) and runtime.fast.
"""

from __future__ import annotations

import shlex
import uuid

import pytest

_TIMEOUT = 300.0


class _TraceLostError(AssertionError):
    """rocprofv3 exited non-zero or left no kernel rows; the only failure the expected-failure case accepts."""


_CASES = [
    "writable",
    pytest.param(
        "not_a_directory",
        marks=pytest.mark.xfail(
            raises=_TraceLostError,
            strict=True,
            reason=(
                "rocprofv3 puts its temporary files under <cwd>/.rocprofv3 despite --output-directory, ignores the "
                "failed open and aborts at exit (mmap failed with errno 22) with an empty trace"
            ),
        ),
    ),
]


def _trace(target_executor, rocprofv3, binary, ld_path, root, cwd_kind, env=""):
    """Run ``--kernel-trace`` from ``root/cwd``; return (result, kernel rows written)."""
    cwd, out = f"{root}/cwd", f"{root}/out"
    setup = f"rm -rf {cwd} {out} && mkdir -p {cwd} {out} {root}/tmp"
    if cwd_kind == "not_a_directory":
        setup += f" && : > {cwd}/.rocprofv3"
    library = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    result = target_executor.run(
        f"{setup} && app=$(readlink -f {shlex.quote(binary)}) && cd {cwd} && "
        f"ulimit -c 0 && env -u ROCPROF_TMPDIR LD_LIBRARY_PATH={library} {env} "
        f"{shlex.quote(rocprofv3)} "
        f'--kernel-trace --output-format csv --output-directory {out} -- "$app"',
        timeout=_TIMEOUT,
    )
    rows = target_executor.run(
        f"find {out} -name '*kernel_trace.csv' -exec awk 'FNR > 1 && NF' {{}} + | wc -l",
        timeout=60.0,
    )
    return result, int((rows.stdout or "0").strip() or 0)


@pytest.mark.hw.gpu
@pytest.mark.layer.runtime
@pytest.mark.e2e.stack
@pytest.mark.os.linux
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
@pytest.mark.parametrize("cwd_kind", _CASES)
def test_rocprofv3_cwd_temp_dir(target_executor, rocprofv3: str, trace_workload: str, ld_path: dict, cwd_kind: str):
    """``--kernel-trace --output-directory`` writes its rows whatever the working directory.

    - ``writable``: an empty, writable working directory (the control).
    - ``not_a_directory``: ``.rocprofv3`` in the working directory is a regular file, so no temporary file can be
      created under it, even as root. A read-only working directory, or a ``.rocprofv3`` that another user owns,
      loses the trace too for a non-root user.

    Pass requires exit 0 and kernel rows under ``--output-directory``, with ``ROCPROF_TMPDIR`` unset. On a failure
    the run is repeated with ``ROCPROF_TMPDIR`` set to a writable directory, and the message says whether that
    avoids it. ``not_a_directory`` is a strict expected failure while rocprofv3 loses the trace there; once
    rocprofv3 keeps it, the case reports XPASS as a failure.
    """
    root = f"/tmp/rocprofv3-cwd-{uuid.uuid4().hex[:12]}"
    try:
        result, rows = _trace(target_executor, rocprofv3, trace_workload, ld_path, root, cwd_kind)
        if result.ok and rows:
            return
        output = ((result.stdout or "") + "\n" + (result.stderr or ""))[-3000:]
        retry, retry_rows = _trace(
            target_executor,
            rocprofv3,
            trace_workload,
            ld_path,
            root,
            cwd_kind,
            env=f"ROCPROF_TMPDIR={root}/tmp",
        )
        raise _TraceLostError(
            f"rocprofv3 --kernel-trace from a {cwd_kind} working directory: "
            f"exit {result.exit_code}, {rows} kernel rows under --output-directory. "
            f"With ROCPROF_TMPDIR={root}/tmp: exit {retry.exit_code}, {retry_rows} rows.\n{output}"
        )
    finally:
        target_executor.run(f"rm -rf {root}", timeout=60.0)

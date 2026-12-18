# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HIP jobs in awkward but legitimate process environments must work or fail with an error, never crash or hang.

Schedulers, containers and daemons start jobs in environments like these. No GPU fault is provoked. The job is a
kernel-and-verify loop (``src/kernel_loop_check.cpp``) unless a test says otherwise.

1. ``test_hip_unusable_tmpdir[default|missing|not_a_directory]``: ``TMPDIR`` left as the node sets it (the control,
   which must pass), set to a path that does not exist, or set to a regular file. The job must finish on its own: it
   may report an error, but it must not be killed by a signal.
2. ``test_many_processes_per_gpu``: 8 and then 16 jobs start at the same time on one GPU. All 8 must pass. With 16,
   a job that cannot get a queue may exit with an error, but none may be killed by a signal or report wrong data.
3. ``test_hip_deleted_working_directory``: the job runs from a working directory that has been removed. It must not
   be killed by a signal.
4. ``test_device_printf_closed_stdio``: a kernel calls ``printf`` (``src/device_printf_lines.cpp``) in a process
   started with stdin, stdout and stderr closed. It must reach its end within 60 s.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux
These tests override the cadence to ci.weekly.
"""

from __future__ import annotations

import shlex

import pytest

_TIMEOUT = 180.0


def _sh(target_executor, script: str):
    """Run a bash script with core files disabled; return the result and its combined output."""
    result = target_executor.run(f"bash -c {shlex.quote('ulimit -c 0; ' + script)}", timeout=_TIMEOUT)
    return result, (result.stdout or "") + "\n" + (result.stderr or "")


def _signal(code: int) -> int:
    """Signal number for a shell exit status of 128+N; 0 otherwise (124 is the timeout status)."""
    return code - 128 if code >= 128 and code != 124 else 0


def _env(ld_path: dict) -> str:
    return f"env LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])}"


@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
@pytest.mark.parametrize("tmpdir_kind", ["default", "missing", "not_a_directory"])
def test_hip_unusable_tmpdir(target_executor, ld_path: dict, tmpdir_kind: str, kernel_loop_check_binary: str):
    """Run the job with TMPDIR left alone, missing, or pointing at a regular file."""
    job = f"timeout 90 {shlex.quote(kernel_loop_check_binary)} 2"
    script = {
        "default": f"{_env(ld_path)} {job}",
        "missing": f"{_env(ld_path)} TMPDIR=/nonexistent-tmpdir-for-rocm-tests {job}",
        "not_a_directory": f'f=$(mktemp); {_env(ld_path)} TMPDIR="$f" {job}; rc=$?; rm -f "$f"; exit $rc',
    }[tmpdir_kind]
    result, text = _sh(target_executor, script)
    assert result.exit_code != 124, f"TMPDIR {tmpdir_kind}: the job did not finish within 90 s:\n{text[-1500:]}"
    assert not _signal(result.exit_code), (
        f"TMPDIR {tmpdir_kind}: the job was killed by signal {_signal(result.exit_code)} instead of working or "
        f"reporting an error:\n{text[-1500:]}"
    )
    if tmpdir_kind == "default":
        assert result.ok, f"the job failed with the node's own TMPDIR:\n{text[-1500:]}"


def _start_together(target_executor, ld_path: dict, binary: str, count: int) -> list[str]:
    """Start ``count`` jobs at once on the reserved GPU; return one ``rc=<status> <last output>`` line per job."""
    job = f"{_env(ld_path)} timeout 90 {shlex.quote(binary)} 5"
    script = (
        "d=$(mktemp -d); "
        f"for i in $(seq {count}); do ( {job} > $d/$i.log 2>&1; echo $? > $d/$i.rc ) 2>/dev/null & done; "
        "wait 2>/dev/null; for f in $d/*.rc; do echo \"rc=$(cat $f) $(tail -n 2 ${f%.rc}.log | tr '\\n' ' ')\"; "
        "done; rm -rf $d"
    )
    _, text = _sh(target_executor, script)
    lines = [line for line in text.splitlines() if line.startswith("rc=")]
    assert len(lines) == count, f"expected {count} job results:\n{text[-1500:]}"
    for line in lines:
        assert "wrong_data=0" in line or "iterations=" not in line, f"a job read back wrong data: {line[:200]}"
    return lines


@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
def test_many_processes_per_gpu(target_executor, ld_path: dict, kernel_loop_check_binary: str):
    """Start 8, then 16 jobs at once on one GPU; none may be killed by a signal."""
    baseline = _start_together(target_executor, ld_path, kernel_loop_check_binary, 8)
    failed = [line[:160] for line in baseline if not line.startswith("rc=0 ")]
    assert not failed, "8 jobs sharing one GPU did not all pass:\n" + "\n".join(failed)

    lines = _start_together(target_executor, ld_path, kernel_loop_check_binary, 16)
    codes = [int(line.split()[0].split("=", 1)[1]) for line in lines]
    crashed = [code for code in codes if _signal(code)]
    assert not crashed, (
        f"{len(crashed)} of 16 jobs sharing one GPU were killed by a signal (exit statuses "
        f"{sorted(set(crashed))}); the other exit statuses: {sorted(c for c in codes if not _signal(c))}"
    )


@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
def test_hip_deleted_working_directory(target_executor, ld_path: dict, kernel_loop_check_binary: str):
    """Run the job from a working directory that no longer exists."""
    result, text = _sh(
        target_executor,
        f"app=$(readlink -f {shlex.quote(kernel_loop_check_binary)}); "
        f'd=$(mktemp -d); cd "$d" && rmdir "$d" && {_env(ld_path)} timeout 90 "$app" 2',
    )
    assert result.exit_code != 124, f"the job did not finish within 90 s:\n{text[-1500:]}"
    assert not _signal(result.exit_code), (
        f"the job was killed by signal {_signal(result.exit_code)} because its working directory no longer "
        f"existed:\n{text[-1500:]}"
    )


@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
def test_device_printf_closed_stdio(target_executor, ld_path: dict, device_printf_lines_binary: str):
    """A kernel calls printf in a process whose stdin, stdout and stderr are closed."""
    app = shlex.quote(device_printf_lines_binary)
    control, text = _sh(target_executor, f"{_env(ld_path)} timeout 60 {app}")
    assert control.ok, f"control: device printf failed with normal streams:\n{text[-1500:]}"
    assert "done" in (control.stdout or ""), f"control: the kernel's last printf line is missing:\n{text[-1500:]}"

    _, text = _sh(
        target_executor,
        f'm=$(mktemp); {_env(ld_path)} timeout 60 {app} "$m" <&- >&- 2>&-; rc=$?; '
        'echo "job_rc=$rc marker=[$(cat "$m")]"; rm -f "$m"',
    )
    assert (
        "job_rc=124" not in text
    ), f"the program did not finish within 60 s with stdin, stdout and stderr closed:\n{text[-1500:]}"
    assert "marker=[finished" in text, f"the program did not reach its end:\n{text[-1500:]}"

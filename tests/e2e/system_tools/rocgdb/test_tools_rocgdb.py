# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Functional rocgdb tests.

Runs the gdb.rocm dejagnu suite shipped with the installed rocgdb. The
nightly install fetches that suite with ``--debug-tools --tests``. dejagnu is
installed when missing. Before the run, ``ptrace_scope`` is set to 0 and
``core_pattern`` to ``/proc/%p/cwd/core.%p`` as root (``sudo -n`` when not
root); a failure there is ignored. These are host-wide settings. A pass is a
gdb.sum with summary counts and zero unexpected dejagnu failures. Known
failures stay in the summary.

Directory profile ``tests/e2e/system_tools`` injects ``hw.gpu``,
``layer.runtime``, ``ci.nightly``, ``e2e.stack``, and ``os.linux``.
``runtime.*`` is declared on the test.
"""

from __future__ import annotations

import shlex

import pytest

from framework.plugins.os_deps_plugin import OS_DEPS

_TIMEOUT = 14400.0

_SCRIPT = r"""
set -eu
export ROCM_PATH="$ROCK"
export LD_LIBRARY_PATH="$ROCK/lib:${LD_LIBRARY_PATH:-}"
export PATH="$ROCK/bin:$PATH"
# The nightly job points PYTHONHOME at its venv. rocgdb embeds Python and
# needs that interpreter's real prefix, which has the stdlib.
if [ -n "${PYTHONHOME:-}" ] && [ -x "${PYTHONHOME}/bin/python3" ]; then
  py_prefix=$("${PYTHONHOME}/bin/python3" -c 'import sys; print(sys.base_prefix)')
else
  py_prefix=$(python3 -c 'import sys; print(sys.base_prefix)')
fi
export PYTHONHOME="$py_prefix"
unset PYTHONPATH
unset VIRTUAL_ENV
log=$(mktemp /tmp/tools-rocgdb.XXXXXX.log)
build=$(mktemp -d /tmp/rocgdb-build.XXXXXX)
trap 'echo "--- log tail ---"; tail -n 160 "$log"; rm -f "$log"; rm -rf "$build"' EXIT
run() { echo "+ $*" | tee -a "$log"; "$@" >>"$log" 2>&1; }

gdb="$ROCK/bin/rocgdb"
if [ ! -x "$gdb" ]; then
  echo "rocgdb not found at $gdb" \
    "(the nightly install needs --debug-tools)" | tee -a "$log" >&2
  exit 1
fi
echo "rocgdb: $gdb" | tee -a "$log"
echo "PYTHONHOME: $PYTHONHOME" | tee -a "$log"
"$gdb" --version 2>&1 | head -n 2 | tee -a "$log"

if [ -f "$ROCK/tests/rocgdb/gdb/testsuite/configure" ]; then
  suite="$ROCK/tests/rocgdb/gdb/testsuite"
else
  suite=$(find "$ROCK" -path '*/rocgdb/gdb/testsuite/configure' -print | head -n 1)
  suite=${suite%/configure}
fi
if [ -z "${suite:-}" ] || [ ! -f "$suite/configure" ]; then
  echo "rocgdb testsuite not found under $ROCK" \
    "(need the rocgdb_test artifact from --debug-tools --tests)" \
    | tee -a "$log" >&2
  exit 1
fi
echo "testsuite: $suite" | tee -a "$log"

as_root() { if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo -n "$@"; fi; }
echo 0 | as_root tee /proc/sys/kernel/yama/ptrace_scope >>"$log" 2>&1 || true
as_root sysctl kernel.core_pattern=/proc/%p/cwd/core.%p >>"$log" 2>&1 || true
echo "+ configure $suite" | tee -a "$log"
(cd "$build" && sh "$suite/configure") >>"$log" 2>&1
run make -C "$build" site.exp

set +e
(cd "$build" && ulimit -c unlimited && make check "RUNTESTFLAGS=GDB=$gdb" 'TESTS=gdb.rocm/*.exp') >>"$log" 2>&1
check_rc=$?
set -e
echo "make check exit: $check_rc" | tee -a "$log"

sum=$(find "$build" -name gdb.sum -print | head -n 1)
test -n "$sum"
grep -qE '^[[:space:]]*#[[:space:]]+of[[:space:]]+[a-zA-Z ]+[[:space:]]+[0-9]+[[:space:]]*$' "$sum"
{
  echo "=== $sum ==="
  grep -E '^# of ' "$sum" || true
  echo "=== FAIL lines ==="
  grep -E '^FAIL:' "$sum" || true
} | tee -a "$log"

fails=$(awk '
  { sub(/^[[:space:]]+/, "") }
  /^#[[:space:]]+of[[:space:]]+unexpected failures[[:space:]]+[0-9]+[[:space:]]*$/ { n = $NF }
  END { print (n == "" ? 0 : n) }
' "$sum")
echo "unexpected failures: $fails" | tee -a "$log"
test "$fails" = "0"
"""


def _bash(target_executor, rock_dir: str):
    """Run the rocgdb dejagnu suite on the target."""
    return target_executor.run(
        f"env ROCK={shlex.quote(rock_dir)} bash -lc {shlex.quote(_SCRIPT)}",
        timeout=_TIMEOUT,
    )


@OS_DEPS("dejagnu")
@pytest.mark.runtime.medium
def test_tools_rocgdb(target_executor, rock_dir: str):
    """The installed rocgdb must pass the upstream gdb.rocm suite.

    Configuration: run the packaged ``gdb.rocm`` suite with the rocgdb from
    ``rock_dir``. ``ROCM_PATH`` is that install. The suite runs on every
    GPU board the nightly collects.
    Verification: gdb.sum has summary counts and unexpected failures are 0.

    Platform: Linux GPU
    Components: rocgdb

    Args:
        target_executor: Runs the suite on the GPU node.
        rock_dir: ROCm install that contains rocgdb and its testsuite.

    Markers:
        runtime.medium: The serial suite finished in about 6 minutes.
    """
    result = _bash(target_executor, rock_dir)
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    assert result.ok, f"rocgdb functional tests failed:\n{text[-4000:]}"
    assert "unexpected failures: 0" in text, text[-4000:]

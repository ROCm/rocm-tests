# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Functional rocgdb tests.

Runs the gdb.rocm dejagnu suite shipped with the installed rocgdb. A pass is zero unexpected failures, zero
unresolved testcases, no ERROR lines in gdb.sum, at least ``_MIN_EXPECTED_PASSES`` expected passes and at most
``_MAX_UNSUPPORTED`` unsupported tests. Known failures stay in the summary.

``hw.gpu``, ``layer.runtime``, ``ci.nightly``, ``e2e.stack`` and ``os.linux`` come from the
``tests/e2e/system_tools`` profile.
"""

from __future__ import annotations

import shlex

import pytest

_TIMEOUT = 14400.0

# A full gdb.rocm run has about 2,750 expected passes on gfx90a, gfx942, gfx950 and gfx1201. A run that stops early
# or loses its GPU reports far fewer.
_MIN_EXPECTED_PASSES = 1000

# Those full runs report 8 to 14 unsupported tests. An .exp file that cannot run adds about one, so a run that
# loses many files can still clear the floor.
_MAX_UNSUPPORTED = 30

_SCRIPT = r"""
set -eu
export ROCM_PATH="$ROCK"
export LD_LIBRARY_PATH="$ROCK/lib:${LD_LIBRARY_PATH:-}"
export PATH="$ROCK/bin:$ROCK/lib/llvm/bin:$ROCK/llvm/bin:$PATH"
# rocgdb embeds Python and uses the prefix it was built with. Exporting another interpreter's prefix makes the
# pretty-printer checks fail.
unset PYTHONHOME
unset PYTHONPATH
unset VIRTUAL_ENV
log=$(mktemp /tmp/tools-rocgdb.XXXXXX.log)
build=$(mktemp -d /tmp/rocgdb-build.XXXXXX)
trap 'echo "--- log tail ---"; tail -n 160 "$log"; rm -f "$log"; rm -rf "$build"' EXIT
run() { echo "+ $*" | tee -a "$log"; "$@" >>"$log" 2>&1; }

echo "rocgdb: $GDB" | tee -a "$log"
echo "testsuite: $SUITE" | tee -a "$log"
"$GDB" --version 2>&1 | head -n 2 | tee -a "$log"

ulimit -c unlimited || true
echo "+ configure $SUITE" | tee -a "$log"
(cd "$build" && sh "$SUITE/configure") >>"$log" 2>&1
run make -C "$build" site.exp

set +e
# One GPU is visible, so the suite runs serially: -j$(nproc) starts hundreds of rocgdb sessions against it and they
# time out. -j1 also overrides a MAKEFLAGS inherited from the runner.
make -C "$build" -j1 check \
  "RUNTESTFLAGS=GDB=$GDB" \
  "TESTS=gdb.rocm/*.exp" >>"$log" 2>&1
check_rc=$?
set -e
echo "make check exit: $check_rc" | tee -a "$log"

sum=$(find "$build" -name gdb.sum -print | head -n 1)
test -n "$sum"
{
  echo "=== $sum ==="
  grep -E '^# of ' "$sum" || true
  echo "=== FAIL lines ==="
  grep -E '^FAIL:' "$sum" || true
} | tee -a "$log"

count() {
  awk -v key="$1" '
    index($0, "# of " key) == 1 { print $NF; found = 1 }
    END { if (!found) print 0 }
  ' "$sum"
}
fails=$(count "unexpected failures")
passes=$(count "expected passes")
unsupported=$(count "unsupported tests")
unresolved=$(count "unresolved testcases")
# DejaGnu writes ERROR: when an .exp file aborts; the tests after it never run.
errors=$(grep -c '^ERROR:' "$sum" || true)
echo "unexpected failures: $fails" | tee -a "$log"
echo "expected passes: $passes" | tee -a "$log"
echo "unsupported tests: $unsupported" | tee -a "$log"
echo "unresolved testcases: $unresolved" | tee -a "$log"
echo "ERROR lines: $errors" | tee -a "$log"

verdict=0
rule() { echo "RULE: $*" | tee -a "$log"; verdict=1; }
[ "$fails" = "0" ] || rule "unexpected failures $fails, expected 0"
[ "$unresolved" = "0" ] || rule "unresolved testcases $unresolved, expected 0"
[ "$errors" = "0" ] || rule "ERROR lines in gdb.sum $errors, expected 0"
[ "$passes" -ge "$MIN_PASSES" ] || rule "expected passes $passes, expected at least $MIN_PASSES"
[ "$unsupported" -le "$MAX_UNSUPPORTED" ] || rule "unsupported tests $unsupported, expected at most $MAX_UNSUPPORTED"
if [ "$verdict" -ne 0 ]; then
  {
    echo "=== UNSUPPORTED, UNRESOLVED and ERROR lines (first 40) ==="
    grep -E '^(UNSUPPORTED|UNRESOLVED|ERROR):' "$sum" | head -n 40 || true
  } | tee -a "$log"
fi
exit "$verdict"
"""


@pytest.mark.runtime.medium
def test_tools_rocgdb(target_executor, rock_dir: str, rocgdb_suite) -> None:
    """The installed rocgdb must pass the upstream gdb.rocm suite.

    Configuration: configure the packaged testsuite in a scratch build directory and run ``gdb.rocm/*.exp``
    serially with the rocgdb from ``rock_dir``; ``ROCM_PATH`` is that install. ``rocgdb_suite`` skips GPUs the
    suite is not qualified on, and fails setup when rocgdb, the testsuite, or dejagnu, expect and tcl are missing.
    Verification: unexpected failures, unresolved testcases and ERROR lines in gdb.sum are 0, expected passes are at
    least ``_MIN_EXPECTED_PASSES`` and unsupported tests are at most ``_MAX_UNSUPPORTED``, so a run that stopped
    early fails instead of passing on a handful of tests.

    Args:
        target_executor: Runs the suite on the GPU node.
        rock_dir: ROCm install that contains rocgdb and its testsuite.
        rocgdb_suite: rocgdb and testsuite paths on the node.
    """
    result = target_executor.run(
        f"env ROCK={shlex.quote(rock_dir)} GDB={shlex.quote(rocgdb_suite.gdb)} "
        f"SUITE={shlex.quote(rocgdb_suite.testsuite)} MIN_PASSES={_MIN_EXPECTED_PASSES} "
        f"MAX_UNSUPPORTED={_MAX_UNSUPPORTED} bash -lc {shlex.quote(_SCRIPT)}",
        timeout=_TIMEOUT,
    )
    lines = ((result.stdout or "") + "\n" + (result.stderr or "")).splitlines()
    broken = dict.fromkeys(line for line in lines if line.startswith("RULE: "))
    rest = "\n".join(line for line in lines if not line.startswith("RULE: "))
    assert result.ok, "rocgdb functional tests failed:\n" + "".join(f"{line}\n" for line in broken) + rest[-4000:]

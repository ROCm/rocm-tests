# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocprofv3_output_dir.py -- a profiled program keeps its own exit status when rocprofv3 cannot create its output.

The workload (``src/trace_work.cpp``, built by the ``trace_workload`` fixture) runs under
``rocprofv3 --kernel-trace --output-format csv --output-directory <dir>``:

- ``writable``: a fresh, writable output directory (the control). Exit 0 and kernel rows are written.
- ``not_a_directory``: the output directory path is a regular file, so the directory cannot be created, even by root.
  rocprofv3 may report that it cannot write its output, but the workload must finish with its own exit status: it
  must not be killed by a signal.

Markers: the tests/e2e/profiler profile supplies hw.gpu, layer.debug_stack, ci.weekly, e2e.stack and os.linux. The
test declares runtime.fast.
"""

from __future__ import annotations

import re
import shlex

import pytest

_TIMEOUT = 300.0


@pytest.mark.runtime.fast
@pytest.mark.parametrize("output_kind", ["writable", "not_a_directory"])
def test_rocprofv3_output_dir(target_executor, rocprofv3: str, trace_workload: str, ld_path: dict, output_kind: str):
    """Trace the workload with a writable output directory, and with an output path that is a regular file."""
    make_file = ' && : > "$out"' if output_kind == "not_a_directory" else ""
    library = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    script = (
        f'root=$(mktemp -d); out="$root/out"{make_file}; ulimit -c 0; '
        f"env LD_LIBRARY_PATH={library} {shlex.quote(rocprofv3)} --kernel-trace --output-format csv "
        f'--output-directory "$out" -- {shlex.quote(trace_workload)}; rc=$?; '
        "rows=$(find \"$out\" -name '*kernel_trace.csv' -exec awk 'FNR > 1 && NF' {} + 2>/dev/null | wc -l); "
        'rm -rf "$root"; echo "profiled_rc=$rc kernel_rows=$rows"'
    )
    result = target_executor.run(f"bash -c {shlex.quote(script)}", timeout=_TIMEOUT)
    text = ((result.stdout or "") + "\n" + (result.stderr or ""))[-1500:]
    match = re.search(r"profiled_rc=(\d+) kernel_rows=(\d+)", result.stdout or "")
    assert match, f"{output_kind}: no exit status captured:\n{text}"
    code, rows = int(match.group(1)), int(match.group(2))
    assert not (code >= 128 and code != 124), (
        f"{output_kind}: the profiled program was killed by signal {code - 128} because rocprofv3 could not create "
        f"its output directory:\n{text}"
    )
    if output_kind == "writable":
        assert code == 0, f"control: rocprofv3 failed with a writable output directory (exit={code}):\n{text}"
        assert rows > 0, f"control: no kernel rows were written:\n{text}"

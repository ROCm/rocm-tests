# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_hipfile_system_tests.py -- hipFile (AMD Infinity Storage) system tests.


Validates:
    1. Full suite (read, write, perf, size sweep, alignment, concurrent) passes 6/6
       in AIS fastpath mode and in POSIX fallback mode.
    2. Alignment: aligned I/O is accepted in both modes; unaligned offset, buffer and
       size are rejected on fastpath (ret=-5030) and accepted on fallback.
    3. Concurrent I/O reports 0 failed operations.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hipFile:
    hw.gpu, layer.runtime, e2e.stack, os.linux

Explicit markers:
    ci.nightly (overrides the directory's weekly default), runtime.fast

Needs an NVMe ext4 (data=ordered) mount; it is auto-detected, or set ROCM_TEST_HIPFILE_NVME_PATH to override.
"""

from __future__ import annotations

import re
import shlex

import pytest

# Both hipFile control variables are set for every case so values inherited from the execution environment
# cannot change the selected mode (the binary gives strict fastpath priority over forced fallback).
_FASTPATH = ("HIPFILE_ALLOW_COMPAT_MODE=false HIPFILE_FORCE_COMPAT_MODE=false", "fastpath-strict")
_FALLBACK = ("HIPFILE_ALLOW_COMPAT_MODE=true HIPFILE_FORCE_COMPAT_MODE=true", "fallback")

_TESTS_RUN_RE = re.compile(r"^Tests run:\s+(\d+)\s*$", re.MULTILINE)
_TESTS_PASSED_RE = re.compile(r"^Tests passed:\s+(\d+)\s*$", re.MULTILINE)
_TESTS_FAILED_RE = re.compile(r"^Tests failed:\s+(\d+)\s*$", re.MULTILINE)
_ALIGN_OK_RE = re.compile(r"^\s*(\d+)/(\d+) alignment checks passed\s*$", re.MULTILINE)
_STATX_ALIGN_RE = re.compile(r"statx alignment: mem_align=(\d+) offset_align=(\d+)")
_CONCURRENT_RE = re.compile(r"Completed: (\d+)/(\d+), failed: (\d+)")

# Alignment cases, labelled by the letter the suite prints at the start of each result line.
_CASE_NAMES = {
    "A": "aligned file offset + aligned memory",
    "B": "unaligned file offset + aligned memory",
    "C": "aligned file offset + unaligned memory offset",
    "D": "aligned file offset + aligned memory, I/O size not a multiple of the offset alignment",
}


def _summary_int(pattern: re.Pattern, text: str, label: str) -> int:
    match = pattern.search(text)
    assert match is not None, f"hipFile output has no '{label}' line:\n{text[-2000:]}"
    return int(match.group(1))


def _case_line(case: str, text: str) -> str:
    """Return the alignment-case result line starting with the case letter."""
    match = re.search(rf"^.*\b{case} (?:aligned|unaligned).*$", text, re.MULTILINE)
    assert match is not None, f"alignment case {case} ({_CASE_NAMES[case]}) missing from output:\n{text[-2000:]}"
    return match.group(0)


@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
@pytest.mark.parametrize(
    ("mode", "selection", "expected_tests"),
    [
        pytest.param(_FASTPATH, "all", 6, id="fastpath-all"),
        pytest.param(_FALLBACK, "all", 6, id="fallback-all"),
        pytest.param(_FASTPATH, "align", 1, id="fastpath-align"),
        pytest.param(_FALLBACK, "align", 1, id="fallback-align"),
    ],
)
def test_hipfile_system_tests(target_executor, hipfile_env, hipfile_workdir, mode, selection, expected_tests):
    """Run the hipFile system suite (or the alignment test) in AIS fastpath or POSIX fallback mode."""
    mode_env, mode_banner = mode
    fastpath = mode_banner == "fastpath-strict"
    ld = shlex.quote(hipfile_env.ld_library_path)
    binary = shlex.quote(hipfile_env.binary)
    nvme = shlex.quote(hipfile_workdir)  # unique per invocation: the binary uses fixed file names
    result = target_executor.run(
        f"env {mode_env} LD_LIBRARY_PATH={ld} {binary} --nvme-path {nvme} {selection}",
        timeout=900.0,
    )
    out = result.stdout
    assert result.ok, (
        f"hipFile_system_test {selection} failed (exit={result.exit_code}):\n"
        f"stdout: {out[-3000:]}\nstderr: {result.stderr[:500]}"
    )

    assert _summary_int(_TESTS_RUN_RE, out, "Tests run") == expected_tests, out[-2000:]
    assert _summary_int(_TESTS_PASSED_RE, out, "Tests passed") == expected_tests, out[-2000:]
    assert _summary_int(_TESTS_FAILED_RE, out, "Tests failed") == 0, out[-2000:]

    # Alignment: the suite reports the mode it ran in and checks A, the positive sweep, and the
    # negative cases that the statx-reported alignment makes meaningful.
    assert f"Mode: {mode_banner}" in out, f"alignment test did not run in {mode_banner} mode:\n{out[-2000:]}"
    align_ok = _ALIGN_OK_RE.search(out)
    assert align_ok is not None, f"hipFile output has no 'alignment checks passed' line:\n{out[-2000:]}"
    assert align_ok.group(1) == align_ok.group(2), f"alignment checks did not all pass:\n{out[-2000:]}"
    statx = _STATX_ALIGN_RE.search(out)
    assert statx is not None, f"hipFile output has no 'statx alignment' line:\n{out[-2000:]}"
    mem_align, off_align = int(statx.group(1)), int(statx.group(2))
    # Cases B and D (unaligned file offset, I/O size not a multiple of the alignment) need offset_align > 1,
    # and case C (unaligned memory offset) needs mem_align > 1; otherwise the suite skips them and the
    # total drops (for example 3/3 when the filesystem reports 1-byte offset alignment).
    negative_cases = [
        case for case, applies in (("B", off_align > 1), ("C", mem_align > 1), ("D", off_align > 1)) if applies
    ]
    expected_checks = 2 + len(negative_cases)
    assert int(align_ok.group(2)) == expected_checks, (
        f"expected {expected_checks} alignment checks for mem_align={mem_align} offset_align={off_align}, "
        f"suite ran {align_ok.group(2)}:\n{out[-2000:]}"
    )
    line_a = _case_line("A", out)
    assert "accepted" in line_a, f"case A ({_CASE_NAMES['A']}) not accepted: {line_a}"
    assert "rejected" not in line_a, f"case A ({_CASE_NAMES['A']}) unexpectedly rejected: {line_a}"
    for case in negative_cases:
        line = _case_line(case, out)
        if fastpath:
            assert "rejected" in line, f"case {case} ({_CASE_NAMES[case]}) not rejected on fastpath: {line}"
            assert "ret=-5030" in line, f"case {case} ({_CASE_NAMES[case]}) rejected with unexpected code: {line}"
        else:
            assert "accepted" in line, f"case {case} ({_CASE_NAMES[case]}) not accepted on fallback: {line}"
            assert (
                "rejected" not in line
            ), f"case {case} ({_CASE_NAMES[case]}) unexpectedly rejected on fallback: {line}"

    if selection == "all":
        concurrent = _CONCURRENT_RE.findall(out)
        assert len(concurrent) == 2, f"expected two concurrent sub-tests, found {len(concurrent)}:\n{out[-2000:]}"
        for done, total, failed in concurrent:
            assert failed == "0", f"concurrent I/O reported {failed} failed operations"
            assert done == total, f"concurrent I/O completed {done}/{total}"

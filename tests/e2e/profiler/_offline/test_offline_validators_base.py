# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline tests of tests/common/profiler/validators/base.py (no GPU).

Run: ``pytest tests/e2e/profiler -m hw.cpu_only --no-gpu``.
"""

from __future__ import annotations

import sys

import pytest

from tests.common.profiler.validators.base import (
    IMPORTANT_ENV_KEYS,
    Checks,
    ValidatorBlockedError,
    effective_env,
    options_to_validate,
    require_pandas,
)
from tests.common.profiler.verdict import BLOCKED, FAIL, PASS, outcome

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

KNOWN = {"fixed_later": "a defect that is fixed in a later build"}


# ---------------------------------------------------------------------------------------------------------------------
# effective_env
# ---------------------------------------------------------------------------------------------------------------------


def test_effective_env_keeps_only_the_diagnostic_keys():
    env = effective_env(environ={"PATH": "/bin", "HOME": "/root", "ROCR_VISIBLE_DEVICES": "0,1", "SECRET_TOKEN": "x"})
    assert env == {"PATH": "/bin", "ROCR_VISIBLE_DEVICES": "0,1"}
    assert set(env) <= set(IMPORTANT_ENV_KEYS)


def test_effective_env_extra_overrides_and_expands_variables():
    env = effective_env(
        {"LD_LIBRARY_PATH": "/opt/rocm/lib:$PATH_EXTRA", "HIP_VISIBLE_DEVICES": 3, "OTHER": "no"},
        environ={"LD_LIBRARY_PATH": "/old", "PATH_EXTRA": "/extra"},
    )
    # the shell would not know PATH_EXTRA here (it is not in the process env), so only known names expand
    assert env["HIP_VISIBLE_DEVICES"] == 3
    assert "OTHER" not in env
    assert env["LD_LIBRARY_PATH"].startswith("/opt/rocm/lib:")


def test_effective_env_expandvars_uses_process_environment(monkeypatch):
    monkeypatch.setenv("PHASE_C_TEST_DIR", "/work")
    assert effective_env({"LD_PRELOAD": "$PHASE_C_TEST_DIR/lib.so"}, environ={})["LD_PRELOAD"] == "/work/lib.so"


# ---------------------------------------------------------------------------------------------------------------------
# options_to_validate
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ([], []),
        (["kernel-trace"], ["kernel-trace"]),
        (["hip-compiler-trace", "hip-runtime-trace"], ["hip-trace"]),
        (["hip-runtime-trace"], ["hip-runtime-trace"]),
        (["hsa-core-trace", "hsa-amd-trace"], ["hsa-trace"]),
        (["hsa-amd-trace", "kernel-trace"], ["hsa-amd-trace", "kernel-trace"]),
        (
            ["sys-trace"],
            [
                "hip-trace",
                "hsa-trace",
                "marker-trace",
                "rccl-trace",
                "rocdecode-trace",
                "rocjpeg-trace",
                "memory-copy-trace",
                "memory-allocation-trace",
                "scratch-memory-trace",
                "kernel-trace",
                "hipfile-trace",
            ],
        ),
        (
            ["runtime-trace"],
            [
                "hip-runtime-trace",
                "marker-trace",
                "rccl-trace",
                "rocdecode-trace",
                "rocjpeg-trace",
                "memory-copy-trace",
                "memory-allocation-trace",
                "scratch-memory-trace",
                "kernel-trace",
                "hipfile-trace",
            ],
        ),
    ],
)
def test_options_to_validate(given, expected):
    assert options_to_validate(given) == expected


def test_options_to_validate_lists_nothing_twice_and_does_not_change_the_input():
    given = ["kernel-trace", "sys-trace", "marker-trace"]
    out = options_to_validate(given)
    assert len(out) == len(set(out))
    assert given == ["kernel-trace", "sys-trace", "marker-trace"]
    assert out[:2] == ["kernel-trace", "marker-trace"]  # the options already present keep their place


def test_options_to_validate_sys_and_runtime_together():
    out = options_to_validate(["sys-trace", "runtime-trace"])
    assert {"hip-trace", "hsa-trace", "hip-runtime-trace"} <= set(out)
    assert not {"sys-trace", "runtime-trace"} & set(out)
    assert out.count("kernel-trace") == 1


# ---------------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------------


def test_checks_pass_and_fail_become_findings():
    c = Checks("out/kernel_trace.csv")
    assert c.check("has rows", True)
    assert not c.check("columns present", False, "missing: Kernel_Name")
    v = c.verdict(reason="csv")
    assert v.status == FAIL
    assert [(f.where, f.check, f.detail, f.known) for f in v.findings] == [
        ("out/kernel_trace.csv", "columns present", "missing: Kernel_Name", None)
    ]
    assert v.evidence["checks_passed"] == 1


def test_checks_option_prefixes_the_check_name():
    c = Checks("run")
    c.option("kernel-trace").check("rows", False, "0 rows")
    c.option("hip-trace").check("rows", True)
    assert [f.check for f in c.findings] == ["kernel-trace > rows"]


def test_checks_all_pass_is_pass():
    c = Checks("run")
    c.check("a", True)
    c.check("b", True)
    v = c.verdict()
    assert v.status == PASS
    assert v.findings == []
    assert v.evidence["checks_passed"] == 2


def test_checks_known_defect_key_is_kept_and_must_exist():
    c = Checks("run", known=KNOWN)
    c.check("column order", False, "swapped", known="fixed_later")
    assert c.findings[0].known == "fixed_later"
    with pytest.raises(KeyError, match="not in this validator's table"):
        c.check("x", False, "y", known="no_such_key")
    # a passing check never looks at the key
    assert c.check("fine", True, known="no_such_key")


def test_checks_blocked_keeps_findings_and_maps_to_a_skip():
    c = Checks("run")
    c.check("a", False, "bad")
    v = c.blocked("no rocpd database in the output directory")
    assert v.status == BLOCKED
    assert len(v.findings) == 1
    with pytest.raises(pytest.skip.Exception, match="BLOCKED: no rocpd database"):
        outcome(v, {})


def test_checks_known_only_failure_is_xfail_new_finding_is_fail():
    c = Checks("run", known=KNOWN)
    c.check("column order", False, "swapped", known="fixed_later")
    with pytest.raises(pytest.xfail.Exception):
        outcome(c.verdict(), KNOWN)
    c.check("rows", False, "0 rows")
    with pytest.raises(pytest.fail.Exception, match="rows"):
        outcome(c.verdict(), KNOWN)


# ---------------------------------------------------------------------------------------------------------------------
# pandas (optional)
# ---------------------------------------------------------------------------------------------------------------------


def test_require_pandas_without_pandas_is_blocked(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)  # `import pandas` raises ImportError
    with pytest.raises(ValidatorBlockedError, match="pandas is not installed"):
        require_pandas()


def test_check_field_with_pandas():
    pd = pytest.importorskip("pandas")
    c = Checks("run")
    s = pd.Series([1, 2, 3])
    assert c.check_field("positive", s, pd.Series.gt, 0)
    assert not c.check_field("at most 2", s, pd.Series.le, 2)
    assert c.check_field("not null", s, pd.Series.notna)
    assert c.check_field("compound", s, lambda x: (x > 0) & (x < 9), description="between 0 and 9")
    assert len(c.findings) == 1
    detail = c.findings[0].detail
    assert "expected <= 2" in detail
    assert "1 row(s) failed" in detail
    assert "[3]" in detail


def test_check_field_error_is_a_finding_not_a_crash():
    pd = pytest.importorskip("pandas")
    c = Checks("run")
    assert not c.check_field("bad op", pd.Series(["a"]), lambda x: x.no_such_method(), description="whatever")
    assert "check raised AttributeError" in c.findings[0].detail

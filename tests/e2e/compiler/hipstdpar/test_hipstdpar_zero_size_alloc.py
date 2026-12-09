# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hipstdpar_zero_size_alloc.py -- zero-size allocation under hipstdpar interposition.

Ported from:   private source withheld
Upstream ref:  private source withheld; approval recorded
Ported on:     2026-12-09
OSS license:   not applicable

Validates:
    1. The v1 interposer header ships, and __hipstdpar_aligned_alloc returns
       before hipMemAdvise when the requested size is zero.
    2. The probe calls the interposed __hipstdpar_* functions (v1 and v0), so a
       pass cannot come from a build where interposition did not happen.
    3. Every zero-size C++ allocation form returns a non-null pointer without
       throwing or crashing (v1 and v0).
    4. Every zero-size C allocation form returns what libc returns without
       interposition and never fails with ENOMEM (v1 and v0).

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/compiler/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.fast, runtime.medium
"""

from __future__ import annotations

import posixpath
import shlex

import pytest

from tests.e2e.compiler.hipstdpar import _header_audit as header_audit
from tests.e2e.compiler.hipstdpar._constants import (
    C_CASES,
    CXX_CASES,
    REFERENCE_VARIANT,
    REQUIRED_CALLS,
    V1_HEADER_RELPATH,
    VARIANTS,
)
from tests.e2e.compiler.hipstdpar._probe import interposed_calls, judge, run_probe


def _read_v1_header(target_executor, rock_dir: str) -> tuple[str, str]:
    """Return (path, text) of the v1 interposer header on the target node."""
    header = posixpath.join(rock_dir, V1_HEADER_RELPATH)
    result = target_executor.run(f"cat {shlex.quote(header)}", timeout=60.0)
    assert result.ok, (
        f"{header} is missing or unreadable (exit={result.exit_code}), so "
        f"--hipstdpar-interpose-alloc has no v1 interposer to audit:\n{result.stderr[:500]}"
    )
    return header, result.stdout


@pytest.mark.runtime.fast
def test_v1_interposer_header_is_installed(target_executor, rock_dir):
    """The headers under test ship the default (v1) allocation interposer."""
    _read_v1_header(target_executor, rock_dir)


@pytest.mark.runtime.fast
def test_aligned_alloc_returns_before_advising_a_zero_length_range(target_executor, rock_dir):
    """__hipstdpar_aligned_alloc returns a zero-size block before hipMemAdvise rejects the range."""
    header, text = _read_v1_header(target_executor, rock_dir)
    found = header_audit.audit(text)
    if not found.defined:
        pytest.fail(f"{header} no longer defines __hipstdpar_aligned_alloc; update _header_audit.py.")
    if not found.advises:
        pytest.fail(
            f"__hipstdpar_aligned_alloc in {header} no longer calls hipMemAdvise, so this audit "
            "no longer describes the code; update _header_audit.py."
        )
    assert found.guard is not None, (
        f"No zero-size guard before hipMemAdvise in __hipstdpar_aligned_alloc ({header}). "
        "Either a zero-size request reaches hipMemAdvise again, or the guard was rewritten in a form "
        "_header_audit.py does not recognise; the probe results tell the two apart."
    )


@pytest.mark.runtime.medium
@pytest.mark.parametrize("variant", VARIANTS)
def test_probe_calls_the_interposer(target_executor, rock_dir, probe_binaries, variant):
    """The probe really calls the interposed allocation functions."""
    calls = interposed_calls(target_executor, rock_dir, probe_binaries[variant])
    missing = sorted(REQUIRED_CALLS - calls)
    assert not missing, (
        f"The {variant} probe never calls {', '.join(missing)}; "
        "--hipstdpar-interpose-alloc did not rewrite those allocations."
    )


@pytest.mark.runtime.medium
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("case", CXX_CASES)
def test_cxx_zero_size_request_returns_a_pointer(target_executor, ld_path, probe_binaries, variant, case):
    """A zero-size C++ allocation neither throws nor crashes and returns a non-null pointer."""
    run = run_probe(target_executor, ld_path, probe_binaries[variant], case)
    problem = judge(run)
    assert problem is None, f"{case} with the {variant} interposer {problem}"


@pytest.mark.runtime.medium
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("case", C_CASES)
def test_c_zero_size_request_matches_libc(target_executor, ld_path, probe_binaries, variant, case):
    """A zero-size C allocation matches libc without interposition and never reports ENOMEM."""
    reference = run_probe(target_executor, ld_path, probe_binaries[REFERENCE_VARIANT], case)
    if not reference.passed:
        pytest.fail(f"{case} failed without interposition, so libc gives no baseline here: {reference.why()}")
    run = run_probe(target_executor, ld_path, probe_binaries[variant], case)
    problem = judge(run, reference)
    assert problem is None, f"{case} with the {variant} interposer {problem}"

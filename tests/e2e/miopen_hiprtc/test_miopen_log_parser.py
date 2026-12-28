# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the MIOpen log parser and the pass/fail rules (no GPU required).

CATEGORY_PROFILES for tests/e2e/miopen_hiprtc/ would inject hw.gpu / ci.nightly /
os.windows; every test here overrides those with function-level markers.

Explicit markers on every test:
    hw.cpu_only, ci.pr, os.both, runtime.fast
"""

from __future__ import annotations

import pytest

from tests.e2e.miopen_hiprtc._checks import HiprtcRun, collect_fallback_problems, collect_problems, describe
from tests.e2e.miopen_hiprtc._constants import BATCHNORM_CALLS
from tests.e2e.miopen_hiprtc._miopen_log import parse_miopen_log

_COMPILED = """\
MIOpen: miopenStatus_t __cdecl miopenBatchNormForwardTrainingActivation_V2(miopenHandle_t, int)
MIOpen: Info2 [LoadBinary] Unable to load binary for: "MIOpenBatchNormFwdTrainSpatial.cpp.obj"; args: -DA=1
MIOpen: Info [LogOptions] -DMIOPEN_USE_FP16=0 -I"C:\\rocm\\include" -isystem C:\\sdk\\include
MIOpen: Info2 [SaveBinary] Saving binary for: "MIOpenBatchNormFwdTrainSpatial.cpp.obj"; args: -DA=1
MIOpen: miopenStatus_t __cdecl miopenBatchNormBackward(miopenHandle_t, int)
"""

_FAILED = """\
MIOpen: miopenStatus_t __cdecl miopenBatchNormForwardTrainingActivation_V2(miopenHandle_t, int)
MIOpen: Info2 [LoadBinary] Unable to load binary for: "MIOpenNeuron.cpp.obj"; args: -DLITE
MIOpen: Error [BuildHip] HIPRTC status = HIPRTC_ERROR_COMPILATION (6), source file: MIOpenNeuron.cpp
In file included from C:\\tmp\\include\\vector_types.hpp:8:
C:\\tmp\\include\\miopen_type_traits.hpp:151:10: fatal error: 'type_traits' file not found
"""

_OPERATOR_OK = {
    "op": "batchnorm2d",
    "forward_ok": True,
    "grads_ok": True,
    "grads_finite": True,
    "input_grad_nonzero": True,
    "cache_files_after": 2,
}

_TRAINING_OK = {
    "op": "training_loop",
    "losses": [1.0, 0.5],
    "losses_finite": True,
    "loss_decreased": True,
    "cache_files_after": 3,
}


def _run(text: str, result: dict | None = None, exit_code: int = 0) -> HiprtcRun:
    return HiprtcRun(exit_code=exit_code, result=result or dict(_OPERATOR_OK), log=parse_miopen_log(text), stderr=text)


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_parser_reads_compiled_kernels_and_options() -> None:
    """Quoted kernel names, option lines, include flags and API calls are all extracted."""
    log = parse_miopen_log(_COMPILED)
    assert log.missed == ("MIOpenBatchNormFwdTrainSpatial.cpp.obj",)
    assert log.saved == log.missed
    assert not log.uncompiled
    assert not log.failures
    assert log.include_paths == ("C:\\rocm\\include", "C:\\sdk\\include")
    assert log.calls_matching(BATCHNORM_CALLS[0]) == 1
    assert log.calls_matching(BATCHNORM_CALLS[1]) == 1


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_parser_reports_compile_failure() -> None:
    """A failed HIPRTC build shows up as failure lines, an include chain and an uncompiled kernel."""
    log = parse_miopen_log(_FAILED)
    assert log.uncompiled == ("MIOpenNeuron.cpp.obj",)
    assert any("HIPRTC_ERROR_COMPILATION" in line for line in log.failures)
    assert any("'type_traits' file not found" in line for line in log.failures)
    assert log.include_chain == ("C:\\tmp\\include\\vector_types.hpp:8:",)


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_accept_a_compiled_run() -> None:
    """A run that compiled its kernels and called both batch-norm directions has no problems."""
    assert collect_problems(_run(_COMPILED), BATCHNORM_CALLS) == []


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_accept_a_training_run() -> None:
    """A training-loop result with decreasing finite losses and a populated cache is accepted."""
    assert collect_problems(_run(_COMPILED, dict(_TRAINING_OK)), BATCHNORM_CALLS) == []


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_flag_a_failed_run_with_diagnostics() -> None:
    """A compile failure is reported with the compiler evidence in the message."""
    run = _run(_FAILED, {"error": "Traceback\nRuntimeError: miopenStatusUnknownError"}, exit_code=1)
    problems = collect_problems(run, BATCHNORM_CALLS)
    message = describe(run, problems)
    assert "workload exited with code 1" in message
    assert "miopenStatusUnknownError" in message
    assert "kernels never built: MIOpenNeuron.cpp.obj" in message
    assert "'type_traits' file not found" in message
    assert "vector_types.hpp" in message


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_reject_a_run_that_never_compiled() -> None:
    """A run with no cache miss does not prove the runtime-compile path was exercised."""
    cached = 'MIOpen: Info2 [LoadBinary] Successfully loaded binary for: "MIOpenNeuron.cpp.obj"; args:\n'
    assert any("no kernel was compiled" in problem for problem in collect_problems(_run(cached), ()))


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_fallback_checks_flag_miopen_use() -> None:
    """With MIOpen disabled, any batch-norm call is a problem."""
    assert collect_fallback_problems(_run(""), BATCHNORM_CALLS) == []
    assert collect_fallback_problems(_run(_COMPILED), BATCHNORM_CALLS)


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_flag_a_missing_backward_call() -> None:
    """A completed run that never called the backward entry point is reported."""
    forward_only = "\n".join(_COMPILED.splitlines()[:4])
    problems = collect_problems(_run(forward_only), BATCHNORM_CALLS)
    assert problems == ["MIOpen call not seen: " + BATCHNORM_CALLS[1]]


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_flag_missing_result_fields() -> None:
    """A missing required result flag is a problem, not a silent pass."""
    incomplete = {"op": "batchnorm2d", "forward_ok": True, "cache_files_after": 1}
    problems = collect_problems(_run(_COMPILED, incomplete), ())
    assert "grads_ok is missing from the workload result" in problems
    assert "grads_finite is missing from the workload result" in problems
    assert "input_grad_nonzero is missing from the workload result" in problems


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_flag_empty_cache_after_success() -> None:
    """A successful compile that left the cache empty is reported."""
    empty_cache = dict(_OPERATOR_OK, cache_files_after=0)
    problems = collect_problems(_run(_COMPILED, empty_cache), BATCHNORM_CALLS)
    assert "kernel cache stayed empty after a successful compile" in problems


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_parser_ignores_benign_not_found_lines() -> None:
    """Informational lines about absent database files are not compile failures."""
    text = "MIOpen: Info [FindDb] user database file not found, creating it\n"
    assert not parse_miopen_log(text).failures

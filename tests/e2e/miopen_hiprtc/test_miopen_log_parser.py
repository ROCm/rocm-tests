# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the MIOpen log parser and the pass/fail rules (no GPU required).

CATEGORY_PROFILES for tests/e2e/miopen_hiprtc/ would inject hw.gpu / ci.nightly /
os.windows; every test here overrides those with function-level markers.

Platform:
    Any host; no GPU and no ROCm PyTorch required.

Components:
    ``_miopen_log.parse_miopen_log``, ``_checks.collect_problems`` /
    ``collect_fallback_problems`` / ``describe``.

Portability:
    Verdict: portable.
    Rationale: pure string/result checks; ``os.both`` and ``hw.cpu_only``.

Markers (explicit on every test):
    hw.cpu_only, layer.math_lib, ci.pr, os.both, runtime.fast
"""

from __future__ import annotations

import pytest

from tests.e2e.miopen_hiprtc._checks import HiprtcRun, collect_fallback_problems, collect_problems, describe
from tests.e2e.miopen_hiprtc._constants import BATCHNORM_CALLS, GRU_MODE, LSTM_MODE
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
    "losses_match": True,
    "loss_decreased": True,
    "cache_files_after": 3,
}


def _run(text: str, result: dict | None = None, exit_code: int = 0) -> HiprtcRun:
    return HiprtcRun(exit_code=exit_code, result=result or dict(_OPERATOR_OK), log=parse_miopen_log(text), stderr=text)


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_parser_reads_compiled_kernels_and_options() -> None:
    """Quoted kernel names, option lines, include flags and API calls are all extracted.

    Platform:
        Any host; CPU-only.
    Components:
        ``parse_miopen_log`` for LoadBinary / LogOptions / SaveBinary / API lines.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    log = parse_miopen_log(_COMPILED)
    assert log.missed == ("MIOpenBatchNormFwdTrainSpatial.cpp.obj",), f"missed={log.missed!r}"
    assert log.saved == log.missed, f"saved={log.saved!r} missed={log.missed!r}"
    assert not log.uncompiled, f"uncompiled={log.uncompiled!r}"
    assert not log.failures, f"failures={log.failures!r}"
    assert log.include_paths == ("C:\\rocm\\include", "C:\\sdk\\include"), f"include_paths={log.include_paths!r}"
    assert log.calls_matching(BATCHNORM_CALLS[0]) == 1, f"forward calls={log.calls_matching(BATCHNORM_CALLS[0])}"
    assert log.calls_matching(BATCHNORM_CALLS[1]) == 1, f"backward calls={log.calls_matching(BATCHNORM_CALLS[1])}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_parser_reports_compile_failure() -> None:
    """A failed HIPRTC build shows up as failure lines, an include chain and an uncompiled kernel.

    Platform:
        Any host; CPU-only.
    Components:
        ``parse_miopen_log`` for BuildHip / include-chain / uncompiled kernels.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    log = parse_miopen_log(_FAILED)
    assert log.uncompiled == ("MIOpenNeuron.cpp.obj",), f"uncompiled={log.uncompiled!r}"
    assert any("HIPRTC_ERROR_COMPILATION" in line for line in log.failures), f"failures={log.failures!r}"
    assert any("'type_traits' file not found" in line for line in log.failures), f"failures={log.failures!r}"
    assert log.include_chain == ("C:\\tmp\\include\\vector_types.hpp:8:",), f"include_chain={log.include_chain!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_accept_a_compiled_run() -> None:
    """A run that compiled its kernels and called both batch-norm directions has no problems.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` against a successful BatchNorm cold-cache result.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    problems = collect_problems(_run(_COMPILED), BATCHNORM_CALLS)
    assert problems == [], f"unexpected problems={problems!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_accept_a_training_run() -> None:
    """A training-loop result with decreasing finite losses and a populated cache is accepted.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` against a successful training-loop result.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    problems = collect_problems(_run(_COMPILED, dict(_TRAINING_OK)), BATCHNORM_CALLS)
    assert problems == [], f"unexpected problems={problems!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_flag_a_failed_run_with_diagnostics() -> None:
    """A compile failure is reported with the compiler evidence in the message.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` and ``describe`` for HIPRTC failure diagnostics.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    run = _run(_FAILED, {"error": "Traceback\nRuntimeError: miopenStatusUnknownError"}, exit_code=1)
    problems = collect_problems(run, BATCHNORM_CALLS)
    message = describe(run, problems)
    assert "workload exited with code 1" in message, message
    assert "miopenStatusUnknownError" in message, message
    assert "kernels never built: MIOpenNeuron.cpp.obj" in message, message
    assert "'type_traits' file not found" in message, message
    assert "vector_types.hpp" in message, message
    assert "missing from the workload result" not in message, message


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_parser_counts_each_build_of_a_kernel() -> None:
    """A kernel built with one option set but not another is still reported as uncompiled.

    Platform:
        Any host; CPU-only.
    Components:
        ``MiopenLog.uncompiled`` for a kernel name with several option sets.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    second_miss = (
        'MIOpen: Info2 [LoadBinary] Unable to load binary for: "MIOpenBatchNormFwdTrainSpatial.cpp.obj"; -DA=2\n'
    )
    log = parse_miopen_log(_COMPILED + second_miss)
    assert log.uncompiled == ("MIOpenBatchNormFwdTrainSpatial.cpp.obj",), f"uncompiled={log.uncompiled!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_tell_gru_from_lstm() -> None:
    """A run that only used the GRU mode does not count as LSTM coverage.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` with expected RNN modes.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    run = _run(_COMPILED + f"MIOpen(HIP): \trnnMode = {GRU_MODE}\n")
    problems = collect_problems(run, (), (GRU_MODE, LSTM_MODE))
    assert problems == [f"MIOpen RNN mode not seen: {LSTM_MODE}"], f"problems={problems!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_do_not_claim_a_compile_that_never_happened() -> None:
    """An empty cache is not blamed on a successful compile when no kernel was built.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` for a run that bypassed MIOpen.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    problems = collect_problems(_run("", dict(_OPERATOR_OK, cache_files_after=0)), ())
    expected = ["no kernel was compiled; MIOpen was not used or the cache was not empty"]
    assert problems == expected, f"problems={problems!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_reject_a_run_that_never_compiled() -> None:
    """A run with no cache miss does not prove the runtime-compile path was exercised.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` when only a successful LoadBinary is logged.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    cached = 'MIOpen: Info2 [LoadBinary] Successfully loaded binary for: "MIOpenNeuron.cpp.obj"; args:\n'
    problems = collect_problems(_run(cached), ())
    assert any("no kernel was compiled" in problem for problem in problems), f"problems={problems!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_fallback_checks_flag_miopen_use() -> None:
    """With MIOpen disabled, any batch-norm call is a problem.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_fallback_problems`` for MIOpen-disabled control runs.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    clean = collect_fallback_problems(_run(""), BATCHNORM_CALLS)
    dirty = collect_fallback_problems(_run(_COMPILED), BATCHNORM_CALLS)
    assert clean == [], f"unexpected problems on empty log={clean!r}"
    assert dirty, f"expected MIOpen-use problems, got {dirty!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_flag_a_missing_backward_call() -> None:
    """A completed run that never called the backward entry point is reported.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` when only the forward MIOpen API appears.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    forward_only = "\n".join(_COMPILED.splitlines()[:4])
    problems = collect_problems(_run(forward_only), BATCHNORM_CALLS)
    expected = ["MIOpen call not seen: " + BATCHNORM_CALLS[1]]
    assert problems == expected, f"problems={problems!r} expected={expected!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_flag_missing_result_fields() -> None:
    """A missing required result flag is a problem, not a silent pass.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` for incomplete workload result dicts.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    incomplete = {"op": "batchnorm2d", "forward_ok": True, "cache_files_after": 1}
    problems = collect_problems(_run(_COMPILED, incomplete), ())
    assert "grads_ok is missing from the workload result" in problems, f"problems={problems!r}"
    assert "grads_finite is missing from the workload result" in problems, f"problems={problems!r}"
    assert "input_grad_nonzero is missing from the workload result" in problems, f"problems={problems!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_checks_flag_empty_cache_after_success() -> None:
    """A successful compile that left the cache empty is reported.

    Platform:
        Any host; CPU-only.
    Components:
        ``collect_problems`` when ``cache_files_after`` is zero.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    empty_cache = dict(_OPERATOR_OK, cache_files_after=0)
    problems = collect_problems(_run(_COMPILED, empty_cache), BATCHNORM_CALLS)
    assert "kernel cache stayed empty after a successful compile" in problems, f"problems={problems!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.layer.math_lib
@pytest.mark.ci.pr
@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_parser_ignores_benign_not_found_lines() -> None:
    """Informational lines about absent database files are not compile failures.

    Platform:
        Any host; CPU-only.
    Components:
        ``parse_miopen_log`` false-positive filter for FindDb messages.
    Portability:
        Verdict: portable.
        Rationale: no GPU; ``os.both``.
    """
    text = "MIOpen: Info [FindDb] user database file not found, creating it\n"
    failures = parse_miopen_log(text).failures
    assert not failures, f"failures={failures!r}"

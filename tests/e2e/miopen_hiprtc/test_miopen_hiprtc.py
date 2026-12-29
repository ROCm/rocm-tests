# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MIOpen kernels built at runtime through HIPRTC, starting from an empty kernel cache.

Each test runs a PyTorch operator forward and backward on a Windows node with fresh MIOpen
cache directories. It passes only when MIOpen was called, every kernel it needed missed the
cache and was compiled, no compile failure was logged, and the GPU result matches the CPU.
On failure the message carries the HIPRTC options, include paths and compiler output.
The node's toolchain (clean or with MSVC build tools and Windows SDK) and GPU are recorded
on every test.

Platform:
    Windows GPU node with ROCm for Windows and a Python that has ROCm PyTorch
    (``ROCM_TEST_TORCH_PYTHON``). The framework Linux PyTorch provisioner is not used.

Components:
    MIOpen, HIPRTC / COMGR, PyTorch BatchNorm2d / GRU / LSTM.

Portability:
    Verdict: Windows-only.
    Rationale: ``os.windows``; the cold-cache HIPRTC path under test is the Windows
    regression. Drive pytest from a Windows host (or Windows coordinator).

Markers (explicit on every test; profile is not relied on alone):
    hw.gpu, layer.math_lib, ci.nightly, e2e.stack, os.windows, runtime.medium
"""

from __future__ import annotations

import pytest

from tests.e2e.miopen_hiprtc._checks import HiprtcRun, collect_fallback_problems, collect_problems, describe
from tests.e2e.miopen_hiprtc._constants import BATCHNORM_CALLS, GRU_MODE, LSTM_MODE, RNN_CALLS


def _assert_compiled(run: HiprtcRun, expected_calls: tuple[str, ...], rnn_modes: tuple[int, ...] = ()) -> None:
    problems = collect_problems(run, expected_calls, rnn_modes)
    assert not problems, describe(run, problems)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.e2e.stack
@pytest.mark.os.windows
@pytest.mark.runtime.medium
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_batchnorm2d_fwd_bwd_cold_cache(run_workload, dtype: str) -> None:
    """BatchNorm2d forward and backward compile their MIOpen kernels at runtime.

    Platform:
        Windows GPU; input dtype parametrized as float32 and float16. The weights stay
        float32, the only weight type PyTorch routes to MIOpen batch norm.
    Components:
        MIOpen BatchNorm forward/backward, HIPRTC cold cache.
    Portability:
        Verdict: Windows-only.
        Rationale: ``os.windows``; requires ``ROCM_TEST_TORCH_PYTHON``.
    """
    _assert_compiled(run_workload("batchnorm2d", dtype), BATCHNORM_CALLS)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.e2e.stack
@pytest.mark.os.windows
@pytest.mark.runtime.medium
def test_gru_fwd_bwd_cold_cache(run_workload) -> None:
    """A two-layer GRU forward and backward compile their MIOpen kernels at runtime.

    Platform:
        Windows GPU.
    Components:
        MIOpen RNN path for GRU, HIPRTC cold cache.
    Portability:
        Verdict: Windows-only.
        Rationale: ``os.windows``; requires ``ROCM_TEST_TORCH_PYTHON``.
    """
    _assert_compiled(run_workload("gru"), RNN_CALLS, (GRU_MODE,))


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.e2e.stack
@pytest.mark.os.windows
@pytest.mark.runtime.medium
def test_lstm_fwd_bwd_cold_cache(run_workload) -> None:
    """A two-layer LSTM forward and backward compile their MIOpen kernels at runtime.

    Platform:
        Windows GPU.
    Components:
        MIOpen RNN path for LSTM, HIPRTC cold cache.
    Portability:
        Verdict: Windows-only.
        Rationale: ``os.windows``; requires ``ROCM_TEST_TORCH_PYTHON``.
    """
    _assert_compiled(run_workload("lstm"), RNN_CALLS, (LSTM_MODE,))


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.e2e.stack
@pytest.mark.os.windows
@pytest.mark.runtime.medium
def test_batchnorm_gru_lstm_training_loop_cold_cache(run_workload) -> None:
    """A BatchNorm2d, GRU and LSTM model trains for several steps with the same losses as on the CPU.

    Platform:
        Windows GPU.
    Components:
        MIOpen BatchNorm + GRU + LSTM under one training loop, HIPRTC cold cache.
    Portability:
        Verdict: Windows-only.
        Rationale: ``os.windows``; requires ``ROCM_TEST_TORCH_PYTHON``.
    """
    _assert_compiled(run_workload("training_loop"), BATCHNORM_CALLS + RNN_CALLS, (GRU_MODE, LSTM_MODE))


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.e2e.stack
@pytest.mark.os.windows
@pytest.mark.runtime.medium
@pytest.mark.parametrize("op", ["batchnorm2d", "gru", "lstm"])
def test_miopen_disabled_uses_native_kernels(run_workload, op: str) -> None:
    """With MIOpen disabled in PyTorch the operator runs without any MIOpen call.

    Platform:
        Windows GPU; operator parametrized as batchnorm2d, gru, lstm.
    Components:
        PyTorch native kernels with MIOpen/cuDNN disabled.
    Portability:
        Verdict: Windows-only.
        Rationale: ``os.windows``; requires ``ROCM_TEST_TORCH_PYTHON``.
    """
    run = run_workload(op, disable_cudnn=True)
    problems = collect_fallback_problems(run, BATCHNORM_CALLS + RNN_CALLS)
    assert not problems, describe(run, problems)

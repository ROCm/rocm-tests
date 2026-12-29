# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Constants for the MIOpen runtime-compilation tests."""

from __future__ import annotations

# Required: absolute path to the Python on the execution node that has ROCm PyTorch.
PYTHON_ENV_VAR = "ROCM_TEST_TORCH_PYTHON"

# Optional: "clean" or "dev_tools". The run fails when the node is not in that configuration,
# so each CI job can pin the toolchain it is meant to cover.
TOOLCHAIN_ENV_VAR = "ROCM_TEST_WINDOWS_TOOLCHAIN"
TOOLCHAIN_LABELS = ("clean", "dev_tools")

RESULT_PREFIX = "MIOPEN_HIPRTC_RESULT="

# A cold run compiles every kernel the operator needs, which can take several minutes.
RUN_TIMEOUT_SECS = 1500.0

# MIOpen C API entry points that show up in the MIOpen function-call log.
BATCHNORM_CALLS = (r"miopenBatchNorm\w*Forward\w*", r"miopenBatchNorm\w*Backward\w*")
RNN_CALLS = (r"miopenRNN\w*Forward\w*", r"miopenRNN\w*Backward\w*")

# miopenRNNMode_t values. LSTM and GRU share the RNN entry points; only the logged mode tells them apart.
LSTM_MODE = 2
GRU_MODE = 3

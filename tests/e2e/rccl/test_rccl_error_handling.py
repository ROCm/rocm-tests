# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rccl_error_handling.py -- RCCL signal-handler error path validation.

Validate RCCL's *built-in* SIGSEGV signal handler, which is gated by the
RCCL_ENABLE_SIGNALHANDLER env var. The stub (src/rccl_error_handling/main.cpp)
calls ncclCommInitAll then dereferences a null pointer, raising SIGSEGV.
RCCL — not the stub — owns the handler:

    RCCL_ENABLE_SIGNALHANDLER=1 -> RCCL intercepts the fault and logs
                                   "Inside handler function signal"
    RCCL_ENABLE_SIGNALHANDLER=0 -> handler bypassed; the process dies of SIGSEGV

Single-GPU: ncclCommInitAll(&comm, 1, NULL) uses one device, so hw.gpu is
declared per function and overrides the hw.multi_gpu profile default.
"""

import shlex

import pytest

_SIGSEGV_EXIT_CODES = (139, -11)


@pytest.mark.hw.gpu
@pytest.mark.runtime.fast
def test_rccl_error_handling_with_signal_handler(
    target_executor,
    ld_path: dict,
    rccl_lib_present,
    rccl_error_handling_binary: str,
):
    """RCCL_ENABLE_SIGNALHANDLER=1: RCCL intercepts the SIGSEGV and logs its marker."""
    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(
        f"env RCCL_ENABLE_SIGNALHANDLER=1 LD_LIBRARY_PATH={ld} {rccl_error_handling_binary}",
        timeout=120,
    )
    combined = result.stdout + result.stderr
    assert "Inside handler function signal" in combined, (
        "RCCL signal handler did not intercept the fault — "
        "'Inside handler function signal' not found.\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )


@pytest.mark.hw.gpu
@pytest.mark.runtime.fast
def test_rccl_error_handling_no_signal_handler(
    target_executor,
    ld_path: dict,
    rccl_lib_present,
    rccl_error_handling_binary: str,
):
    """RCCL_ENABLE_SIGNALHANDLER=0: handler bypassed; the process must die of SIGSEGV.

    The ``bash -c '...; exit $?'`` wrapper keeps a shell to report the signal; otherwise
    SSH returns exit -1 for a signal death.
    """
    ld = ld_path["LD_LIBRARY_PATH"]
    inner = f"env RCCL_ENABLE_SIGNALHANDLER=0 LD_LIBRARY_PATH={ld} {rccl_error_handling_binary}; exit $?"
    result = target_executor.run(f"bash -c {shlex.quote(inner)}", timeout=120)
    combined = result.stdout + result.stderr
    assert result.exit_code in _SIGSEGV_EXIT_CODES or "Segmentation fault" in combined, (
        f"expected SIGSEGV from the deliberate null dereference with the handler disabled, "
        f"got exit={result.exit_code}:\nstdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )

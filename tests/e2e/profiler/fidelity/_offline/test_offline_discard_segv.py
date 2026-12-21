# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of rpo_65's known defects per configuration: the 'too small (size=0)' abort of a discard run, and the
SIGSEGV of the 1 MiB discard run (a Strix Halo CI job on the 2026-12-17 nightly); any other configuration, signal or
exit stays new; and rpo_16's ring-buffer run: a SIGSEGV is the signal-pool crash only when its crash output names
``pool<...>::release(``. No GPU required."""

from __future__ import annotations

import pytest

from tests.e2e.profiler.fidelity import _case_discard_buffer_policy as m
from tests.e2e.profiler.fidelity._cases import KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

ABORT = "F1217 buffer.hpp:163] buffer 48657 too small (size=0) to hold an object of type rocprofiler_buffer_record"


def test_keys_by_configuration_and_signature():
    assert m.SEGV_KEY in KNOWN_DEFECTS
    assert m.known_key("discard_8192", "aborted", -6, ABORT) == m.KNOWN
    assert m.known_key("discard_1048576", "aborted", -11, "") == m.SEGV_KEY
    assert m.known_key("discard_1048576", "aborted", 139, "") == m.SEGV_KEY
    # another signal, another configuration, or a loss: new
    assert m.known_key("discard_1048576", "aborted", -6, "") is None
    assert m.known_key("discard_8192", "aborted", -11, "") is None
    assert m.known_key("lossless_8192", "aborted", -11, "") is None
    assert m.known_key("discard_1048576", "unreported_loss_5", 0, "") is None


def test_16_ring_run_sigsegv_is_the_signal_pool_crash_only_with_its_frame():
    import types

    from tests.e2e.profiler.fidelity import _case_perfetto_fill_policy as pf
    from tests.e2e.profiler.fidelity._util import run_exit

    assert 'run_exit(rr, "ring", known=(SIGNAL_POOL_RELEASE,))' in __import__("inspect").getsource(pf.run)
    crash = (
        "*** SIGSEGV received at time=1797561056 on cpu 2 ***\n"
        "PC: @     0x77d9f179bd54  (unknown)  rocprofiler::common::container::pool<>::release()\n"
    )

    def rr(rc, out):
        return types.SimpleNamespace(label="ring", rc=rc, output=out, timed_out=False, stalled=False)

    assert run_exit(rr(-11, crash), "ring", known=(pf.SIGNAL_POOL_RELEASE,)).known == "signal_pool_release_crash"
    assert (
        run_exit(
            rr(-11, "*** SIGSEGV received ***\nPC: @ 0x1 (unknown) other()\n"), "ring", known=(pf.SIGNAL_POOL_RELEASE,)
        ).known
        is None
    )
    assert run_exit(rr(-6, crash), "ring", known=(pf.SIGNAL_POOL_RELEASE,)).known is None

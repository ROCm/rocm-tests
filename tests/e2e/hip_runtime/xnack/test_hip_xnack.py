# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Target-id xnack and sramecc bit-extract builds.

Instinct GPUs only. The gfx id is the last ``rocm_agent_enumerator`` line and
the xnack mode comes from the first rocminfo line that mentions xnack. One
result per check, built and run once (``hip_xnack_run`` in ``conftest.py``):

- ``test_hip_xnack_compile[<variant>.s]``: the assembly names this gfx id and
  the requested feature string.
- ``test_hip_xnack_exec[XNACK_ON_<feature>]`` / ``[XNACK_OFF_<feature>]``: the
  binary exits 0 when the feature matches the rocminfo target and 1 otherwise,
  in the pass that ran with that xnack mode. The second pass runs after flipping
  ``HSA_XNACK``, follows whatever mode rocminfo then reports, and updates the
  first pass's results: a feature passed earlier stays passed unless its binary
  exits with neither 0 nor 1. When both passes report the same mode, the first
  pass's results stand and the other mode's cases skip.

Directory profile ``tests/e2e/hip_runtime`` injects ``hw.gpu``,
``layer.runtime``, ``ci.nightly``, ``e2e.stack``, and ``os.linux``.
``runtime.*`` is declared on the tests.
"""

from __future__ import annotations

import pytest


@pytest.mark.runtime.medium
def test_hip_xnack_compile(xnack_compile_failure: str | None):
    """The assembly file targets this gfx id with the requested feature string."""
    assert xnack_compile_failure is None, xnack_compile_failure


@pytest.mark.runtime.medium
def test_hip_xnack_exec(xnack_exec_failure: str | None):
    """The binary's exit code follows the xnack mode rocminfo reports for the pass run in this mode."""
    assert xnack_exec_failure is None, xnack_exec_failure

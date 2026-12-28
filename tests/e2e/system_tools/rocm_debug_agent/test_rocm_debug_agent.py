# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocm_debug_agent.py -- rocm-debug-agent self-test.

Runs the rocm-debug-agent ``run-test.py`` suite on the GPU node through
``debug_agent_output`` (see ``conftest.py``). cmake and git are installed when
missing; the wheel install clones and builds the tests with them.

Validates:
    1. The output does not report a core dump.
    2. The output carries the pass marker for the resolved runner.
    3. ``run-test.py`` exits 0.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/system_tools/rocm_debug_agent/:
    hw.gpu, layer.driver, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.medium
"""

from __future__ import annotations

import pytest

from framework.plugins.os_deps_plugin import OS_DEPS


@OS_DEPS("cmake", "git")
@pytest.mark.runtime.medium
def test_rocm_debug_agent(debug_agent_output) -> None:
    """The rocm-debug-agent self-test must pass and must not core-dump."""
    runner, text, exit_code = debug_agent_output
    assert "core dumped" not in text.lower(), f"rocm-debug-agent dumped core:\n{text[-2000:]}"
    assert any(
        marker in text for marker in runner.pass_markers
    ), f"missing pass marker {runner.pass_markers}:\n{text[-2000:]}"
    assert exit_code == 0, f"run-test.py exited {exit_code} after the pass marker:\n{text[-2000:]}"

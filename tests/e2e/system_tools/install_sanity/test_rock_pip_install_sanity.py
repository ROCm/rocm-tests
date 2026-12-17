# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ROCm pip install sanity: every shipped tool runs from the pip-installed tree.

Passes when the base ``rocm`` wheels installed (if installed fresh), an
in-place tree has amd-smi, hipcc and rocminfo, no tool fails a sample command
or the version-output rule, and at least one tool passes. A version probe
fails its tool only when the binary cannot run: timeout, signal, exit
126/127, or a shared-library loader error; other exit codes are not checked.
Reported but not failing: device-wheel gaps, other tools absent from the
tree, ldd gaps, and amd-smi packaging checks. Tools wheels never ship (tests,
benches, RDC) count as SKIP.
"""

import logging

import pytest

from tests.e2e.system_tools.install_sanity._sanity_reports import (
    log_sanity,
    missing_core,
    sanity_problems,
    summary_line,
)

logger = logging.getLogger(__name__)


@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.soak
def test_rock_pip_install_sanity(pip_install, install_sanity):
    """Version probe and samples of each ROCm tool in the pip tree."""
    detail = pip_install.detail
    if not pip_install.ok:
        pytest.fail(
            f"pip install failed (install={detail.get('install_ok')}, device_extras={detail.get('device_extras_ok')}, "
            f"layout={detail.get('layout_ok')}, prefix={pip_install.prefix or 'unresolved'}) "
            f"build={detail.get('build_version') or '?'} index={detail.get('index_url')}:\n  "
            + "\n  ".join(detail.get("errors") or ["no detail"])
        )
    if pip_install.mode == "download" and not detail.get("layout_ok"):
        logger.warning("device wheels incomplete (advisory): %s", detail.get("device_installs"))
    report = install_sanity(pip_install)
    log_sanity(pip_install.mode, report)
    summary, details = summary_line(report), "\n  ".join(sanity_problems(report))
    if pip_install.mode == "in_place":
        assert not missing_core(report), f"{summary}: tree lacks core tools {missing_core(report)}\n  {details}"
    assert report["counts"]["FAIL"] == 0, f"{summary}\n  {details}"
    assert report["counts"]["PASS"] > 0, f"{summary}: no tool passed\n  {details}"

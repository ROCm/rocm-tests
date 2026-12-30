# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ROCm tarball install sanity: every shipped tool runs from the tarball tree.

Passes when the tarball (if downloaded) has the expected layout, an in-place
tree has amd-smi, hipcc and rocminfo, no tool fails a sample command or the
version-output rule, and at least one tool passes. A version probe fails its
tool only when the binary cannot run: timeout, signal, exit 126/127, or a
shared-library loader error; other exit codes are not checked. Reported but
not failing: other tools absent from the tree, ldd gaps, and amd-smi
packaging checks.
"""

import pytest

from tests.e2e.system_tools.install_sanity._sanity_reports import (
    log_sanity,
    missing_core,
    sanity_problems,
    summary_line,
)


@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.soak
def test_rock_tar_install_sanity(tar_install, install_sanity):
    """Version probe and samples of each ROCm tool in the tarball tree."""
    if not tar_install.ok:
        detail = tar_install.detail
        pytest.fail(
            f"tarball install failed (download={detail.get('download_ok')}, extract={detail.get('extract_ok')}, "
            f"layout={detail.get('layout_ok')}) url={detail.get('url') or detail.get('index_url')}:\n  "
            + "\n  ".join(detail.get("errors") or ["no detail"])
        )

    report = install_sanity(tar_install)
    log_sanity(tar_install.mode, report)
    summary, details = summary_line(report), "\n  ".join(sanity_problems(report))
    if tar_install.mode == "in_place":
        assert not missing_core(report), f"{summary}: tree lacks core tools {missing_core(report)}\n  {details}"
    assert report["counts"]["FAIL"] == 0, f"{summary}\n  {details}"
    assert report["counts"]["PASS"] > 0, f"{summary}: no tool passed\n  {details}"

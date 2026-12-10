# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Runs the hipFile suites under tests/e2e/hipFile/ from the repo-root configuration.

The shared harness in ``common/hftest`` provides its ``--hf-*`` options, fixtures and report hooks
as the pytest plugin ``hftest.plugin``. A suite's ``run.sh`` loads that plugin with ``-p`` next to
the suite's own ``run.ini``, and this file is then outside the run. Under the repo-root
configuration this file provides the same options, fixtures and hooks, scoped to the hipFile tests,
and writes the hipFile report under ``output/hipfile/``. On a host where the harness cannot load
(no ROCm, no libhipfile), only its markers are declared here and the suites skip with the import
error.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

_COMMON = os.path.join(os.path.dirname(os.path.realpath(__file__)), "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

try:
    from hftest import plugin as _hf
except (ImportError, OSError, RuntimeError, AttributeError):
    _hf = None

if _hf is not None:
    from hftest.plugin import (  # noqa: F401
        _requirements,
        cfg,
        env_info,
        fastpath,
        gpus,
        health_watch,
        pytest_addoption,
        pytest_report_header,
        pytest_runtest_call,
        pytest_runtest_makereport,
        pytest_sessionfinish,
        rec,
        scratch,
    )

    def pytest_configure(config: pytest.Config) -> None:
        """Default the hipFile report to output/hipfile/<timestamp>, then configure the harness."""
        if not config.getoption("--hf-results"):
            config.option.hf_results = os.path.join(
                str(config.rootpath), "output", "hipfile", time.strftime("%Y%m%d-%H%M%S")
            )
        _hf.pytest_configure(config)

else:

    def pytest_configure(config: pytest.Config) -> None:
        """Declare the harness markers, which the test modules use even when the harness is absent."""
        for marker in (
            "scenario(id)",
            "p1",
            "p2",
            "p3",
            "needs_fastpath",
            "needs_root",
            "destructive",
            "multi_gpu(n)",
            "external",
            "emulated",
            "slow",
        ):
            config.addinivalue_line("markers", f"{marker}: hipFile harness marker (harness not loaded)")

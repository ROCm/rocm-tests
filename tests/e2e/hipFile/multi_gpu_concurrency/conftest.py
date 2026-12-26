# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys

from _pytest.mark.structures import MarkDecorator
import pytest

_SUITE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.realpath(os.path.join(_SUITE, "..", "common")))


def _dotted_mark(self, name):
    return getattr(pytest.mark, f"{self.mark.name}.{name}")


# run.sh runs without the repo-root conftest, which enables @pytest.mark.<dim>.<value> markers.
if not hasattr(MarkDecorator, "__getattr__"):
    MarkDecorator.__getattr__ = _dotted_mark

try:
    from hftest import runner
except (ImportError, OSError, RuntimeError, AttributeError):
    runner = None  # the test module skips with the import error

if runner is not None:
    # The harness plugin registers <rootdir>/workers, which is this directory only under run.sh;
    # a run from the repository root registers it here.
    runner.add_worker_dir(os.path.join(_SUITE, "workers"))


def pytest_addoption(parser):
    g = parser.getgroup("multi_gpu_concurrency")
    g.addoption(
        "--hf-mc-drives",
        type=int,
        default=8,
        help="NVMe namespaces for HF-MC-01/03/04/05 (one XFS filesystem and one file each, one "
        "GPU per namespace); needs --hf-allow-destructive",
    )
    g.addoption(
        "--hf-mc-file-gib",
        type=int,
        default=8,
        help="Size of the file on each NVMe namespace",
    )
    g.addoption(
        "--hf-mc-seconds",
        type=float,
        default=3.0,
        help="Measurement time of each IOPS / memory run (HF-MC-04, HF-MC-05)",
    )


def _standalone(config):
    """True for run.sh runs, which load hftest.plugin with -p and run only this suite."""
    return config.pluginmanager.has_plugin("hftest.plugin")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """A run in which every selected test was skipped has tested nothing: do not exit 0.

    Some skips are legitimate (one GPU, no drive with GPUs on two NUMA nodes, scratch not on LVM
    without claimed drives), but only next to tests that ran. A run in which everything was
    skipped has a scratch directory that is not fastpath-capable and a single GPU, or a
    selection (-k) of tests that all need hardware this host does not have. run.sh runs only;
    under the repo-root configuration other areas' results share the session.
    """
    if not _standalone(session.config) or exitstatus != 0 or session.config.getoption("collectonly"):
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    stats = getattr(reporter, "stats", {})
    ran = sum(len(stats.get(k, [])) for k in ("passed", "failed", "error"))
    if ran or not stats.get("skipped"):
        return
    reporter.write_sep(
        "=",
        "no test ran: every selected test was skipped, so nothing was tested",
        red=True,
        bold=True,
    )
    session.exitstatus = pytest.ExitCode.NO_TESTS_COLLECTED

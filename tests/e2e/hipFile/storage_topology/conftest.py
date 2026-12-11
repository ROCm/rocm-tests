# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys

from _pytest.mark.structures import MarkDecorator
import pytest

sys.path.insert(0, os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "common")))


def _dotted_mark(self, name):
    return getattr(pytest.mark, f"{self.mark.name}.{name}")


# run.sh runs without the repo-root conftest, which enables @pytest.mark.<dim>.<value> markers.
if not hasattr(MarkDecorator, "__getattr__"):
    MarkDecorator.__getattr__ = _dotted_mark

NEED_ARGS = (
    "the NVMe scenarios need two mandatory arguments, and this run is missing: {missing}.\n"
    "  --hf-allow-destructive  confirms that the drives you list may be wiped "
    "(env: HFTEST_ALLOW_DESTRUCTIVE=1)\n"
    "  --hf-nvme-devices <serial1>,<serial2>,...  the blank NVMe namespaces to destroy, as "
    "controller serials or kernel names (env: HFTEST_NVME_DEVICES)\n"
    "List candidates with `lsblk -d -o NAME,SERIAL,MODEL,SIZE,MOUNTPOINTS`. Nothing was touched "
    "and no test ran. See storage_topology/README.md, 'How to run'."
)


def pytest_addoption(parser):
    g = parser.getgroup("storage_topology")
    g.addoption(
        "--hf-next-ais-check",
        default=os.environ.get("HFTEST_NEXT_AIS_CHECK"),
        help="A newer ais-check (e.g. from the hipFile develop tree) whose verdicts are "
        "reported next to the installed one, and which turns a regression into a finding where "
        "it agrees with the measurement. Default: none; summary.md records the path and commit "
        "used, or 'not used'",
    )
    g.addoption(
        "--hf-member-gib",
        type=int,
        default=16,
        help="Size of each array member partition / logical volume (GiB)",
    )
    g.addoption(
        "--hf-nvmeof-traddr",
        default=os.environ.get("HFTEST_NVMEOF_TRADDR"),
        help="Local IPv4 address on an RDMA port for the nvmet-rdma target (HF-STO-13). "
        "Default: the first ACTIVE RDMA link's address; HF-STO-13 is skipped when there is none",
    )


def _standalone(config):
    """True for run.sh runs, which load hftest.plugin with -p and run only this suite."""
    return config.pluginmanager.has_plugin("hftest.plugin")


def _missing_mandatory(config):
    missing = []
    if not config.getoption("--hf-allow-destructive"):
        missing.append("--hf-allow-destructive")
    devices = (config.getoption("--hf-nvme-devices") or "").split(",")
    if not any(d.strip() for d in devices):
        missing.append("--hf-nvme-devices")
    return missing


def pytest_collection_modifyitems(config, items):
    """Stop the run, with a non-zero exit code, when the mandatory arguments are missing.

    Skipping every NVMe scenario would end in exit code 0, a pass for a run that tested nothing.
    Listing or collecting tests (--collect-only, --help) is not affected. Under the repo-root
    configuration this check is off, so a run of other areas is never stopped: the scenarios are
    skipped unless GPU state mutations are allowed, and then fail at setup naming what is missing.
    """
    if not _standalone(config) or config.getoption("collectonly"):
        return
    if not any(item.get_closest_marker("destructive") for item in items):
        return
    missing = _missing_mandatory(config)
    if missing:
        raise pytest.UsageError(NEED_ARGS.format(missing=" and ".join(missing)))


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """A run in which every selected test was skipped has tested nothing: do not exit 0.

    Some skips are legitimate (fewer drives than a scenario needs, no md linear personality, no
    RDMA port for HF-STO-13), but only next to tests that ran. A run in which everything was
    skipped has a scratch directory that is not fastpath-capable, or a selection in which every
    test needs more drives than were cleared (or MD linear, or an RDMA port). A missing
    passwordless sudo or no usable drive does not end up here: the pool fixture fails instead.
    run.sh runs only; under the repo-root configuration other areas' results share the session.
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

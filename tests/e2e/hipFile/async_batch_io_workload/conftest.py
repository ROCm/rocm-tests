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
    g = parser.getgroup("async_batch_io_workload")
    g.addoption(
        "--hf-ab-drives",
        type=int,
        default=6,
        help="NVMe namespaces for the HF-AB-04 throughput comparison (one filesystem and one "
        "file per namespace); needs --hf-allow-destructive",
    )
    g.addoption(
        "--hf-ab-fs",
        default="xfs",
        choices=("xfs", "ext4"),
        help="Filesystem for the HF-AB-04 namespaces",
    )
    g.addoption(
        "--hf-ab-file-gib",
        type=int,
        default=2,
        help="Size of each HF-AB-04 file on an NVMe namespace",
    )

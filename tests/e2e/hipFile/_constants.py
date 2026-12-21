# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Constants for tests/e2e/hipFile/."""

from __future__ import annotations

import os
import pathlib

# hipFile is built from the ROCm/rocm-systems monorepo (projects/hipfile).
HIPFILE_MONOREPO_URL = "https://github.com/ROCm/rocm-systems.git"
HIPFILE_SUBPATH = "projects/hipfile"
HIPFILE_REF = os.environ.get("ROCM_TEST_HIPFILE_REF", "release/therock-10.2")

# Environment variable naming an NVMe-backed ext4 mount point on the target node.
NVME_PATH_ENV = "ROCM_TEST_HIPFILE_NVME_PATH"

# Absolute so the build and the sync_dirs upload do not depend on the directory pytest was started from.
SRC_DIR = str(pathlib.Path(__file__).resolve().parent / "src")
BINARY_NAME = "hipFile_system_test"

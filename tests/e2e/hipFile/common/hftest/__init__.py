# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared harness for the hipFile system-level test suites.

Every suite under ``tests/e2e/hipFile/<suite>/`` imports this package
through its ``conftest.py``; the package itself carries no suite-specific logic.
"""

HARNESS_VERSION = "1.0.0"

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofiler (rocprofv3) overhead measurement suite."""

MARKER_PREFIX = "rpo:"
MEASURE_RANGE = MARKER_PREFIX + "measure"
WARMUP_RANGE = MARKER_PREFIX + "warmup"
SETUP_RANGE = MARKER_PREFIX + "setup"
ITER_RANGE = MARKER_PREFIX + "iter"

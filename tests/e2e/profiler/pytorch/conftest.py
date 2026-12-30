# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- PyTorch sub-area of tests/e2e/profiler: case modules, known defects and node-side drivers."""

from __future__ import annotations

import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.pytorch._cases import CONDITIONAL_KNOWN, GRAPH_STAGE, KNOWN_DEFECTS

# per-run repeat count and the case and mode selections of the drivers (comma lists), from the controller to the node
FORWARD_ENV = (
    "ROCM_TEST_PROFILER_REPEATS",
    "ROCM_TEST_PROFILER_FEATURES_CASES",
    "ROCM_TEST_PROFILER_FEATURES_MODES",
    "ROCM_TEST_PROFILER_MOMENTS_CASES",
    "ROCM_TEST_PROFILER_MOMENTS_MODES",
    "ROCM_TEST_PROFILER_INTERACTION_CASES",
    "ROCM_TEST_PROFILER_INTERACTION_MODES",
    "ROCM_TEST_PROFILER_PROBE_CASES",
    "ROCM_TEST_PROFILER_PROBE_MODES",
    "ROCM_TEST_PROFILER_ATTACH_CASES",
    "ROCM_TEST_PROFILER_SPM_MAX",
    "ROCM_TEST_PROFILER_SEED",
)
# races a run can simply not hit (logged when not seen, not listed as "not reproduced")
INTERMITTENT_KNOWN = (
    "collection_period_hang",
    "tprof_graph_last_replay_lost",
    "signal_pool_crash_pmc",
    "shared_output_database",
    "profiler_start_stop_other_thread",
    "stream_create_pending_callback_hang",
    "signal_flush_exit_race",
)


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    """Cases from this package, judged against the area's and this sub-area's known defects; drivers staged (with the
    fidelity sub-area's, for the shared graph sessions runner)."""
    return SubArea.here(
        __file__,
        known_defects=KNOWN_DEFECTS,
        conditional_known=CONDITIONAL_KNOWN,
        intermittent_known=INTERMITTENT_KNOWN,
        stage=("drivers", GRAPH_STAGE),
        forward_env=FORWARD_ENV,
    )

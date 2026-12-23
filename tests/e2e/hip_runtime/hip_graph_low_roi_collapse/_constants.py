# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Constants for the HIP graph low-ROI collapse tests."""

from __future__ import annotations

import pathlib

TOOLS_DIR = pathlib.Path(__file__).parent / "tools"
SRC_DIR = "tests/e2e/hip_runtime/hip_graph_low_roi_collapse/src"
SUBDIR = "hip_runtime/hip_graph_low_roi_collapse"

WORKLOADS = (
    "collapse_correctness",
    "tiny_graph_deps",
    "barrier_cost_sweep",
    "launch_latency",
    "topology_collapse",
    "aql_gap_stress",
)

# PyFR is installed from PyPI into a throwaway venv and the couette flow case is cloned
# at runtime; neither is vendored. The case ref is pinned so the mesh and config cannot
# change under the test.
PYFR_VERSION = "3.1"
PYFR_CASES_URL = "https://github.com/PyFR/PyFR-Test-Cases.git"
PYFR_CASES_REF = "5099b2ea7ac5e668ab369ee0875f24cc3d9a7d82"
PYFR_CASE_SUBDIR = "2d-couette-flow"

# Exit codes the venv setup script uses for "this node lacks a prerequisite".
NO_PYTHON = 77
NO_MPICC = 78

# PyFR 3.1 declares Requires-Python >=3.12; mpi4py needs MPI headers to build.
VENV_SCRIPT = """
set -eu
VENV={venv}
HAVE=
if [ -x "$VENV/bin/pyfr" ]; then
  HAVE=$("$VENV/bin/pip" show pyfr 2>/dev/null | sed -n 's/^Version: //p')
fi
if [ "$HAVE" = "{version}" ]; then
  exit 0
fi
PY=
for c in python3.14 python3.13 python3.12 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
    PY=$c
    break
  fi
done
[ -n "$PY" ] || exit {no_python}
command -v mpicc >/dev/null 2>&1 || exit {no_mpicc}
rm -rf "$VENV"
"$PY" -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet "pyfr=={version}"
"""

#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MPI rank wrapper of the feature-combination runner: exports TEST_SIZE and TEST_RANK (the OpenMPI rank in reverse
order, so a profiler that uses them shows it in its file names), prints "RANKMAP pid=<pid> custom=<rank> mpi=<rank>"
and execs the command (same pid).

  rank_env.py <command> [args...]
"""

import os
import sys


def main(argv):
    size = int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1"))
    mpi = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
    os.environ["TEST_SIZE"] = str(size)
    os.environ["TEST_RANK"] = str(size - 1 - mpi)
    print(f"RANKMAP pid={os.getpid()} custom={size - 1 - mpi} mpi={mpi}", flush=True)
    os.execvp(argv[0], argv)  # nosec B606 - the profiled command, as mpirun passed it


if __name__ == "__main__":
    main(sys.argv[1:])

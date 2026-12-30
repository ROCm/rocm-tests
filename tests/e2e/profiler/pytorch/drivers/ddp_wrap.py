# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torchrun worker wrapper: runs ddp.py, under rocprofv3 when this rank is selected.

PROF_ARGS (rocprofv3 options, empty = no profiler), PROF_RANKS ("all" or a comma list of LOCAL_RANK values), CASE_OUT
(rocprofv3 output goes to CASE_OUT/rank<LOCAL_RANK>), DDP_DIR (directory of ddp.py), ROCPROFV3 (the rocprofv3 to use).
"""

import os
import shlex
import sys

args = shlex.split(os.environ.get("PROF_ARGS", ""))
ranks = os.environ.get("PROF_RANKS", "")
local = os.environ.get("LOCAL_RANK", "")
script = os.path.join(os.environ["DDP_DIR"], "ddp.py")
if args and (ranks == "all" or local in ranks.split(",")):
    rpv3 = os.environ.get("ROCPROFV3", "rocprofv3")
    out = os.path.join(os.environ["CASE_OUT"], f"rank{local}")
    os.execvp(rpv3, [rpv3, *args, "-d", out, "-o", "run", "--", sys.executable, script])  # nosec B606 - fixed argv
os.execv(sys.executable, [sys.executable, script])  # nosec B606 - fixed argv

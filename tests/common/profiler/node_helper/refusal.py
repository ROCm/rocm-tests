# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What counts as rocprofv3 refusing an option set: the one definition every profiler test uses.

Refused = the run exited with a non-zero status that is neither a time-out or kill, a crash signal nor "could not
start", it printed a refusal message, and the profiled program did not start. Anything else is not a refusal: exit 0
(accepted), 124 or 137 (stopped by a time limit), 129-192 or a negative status (killed by a signal: abort, SIGILL,
SIGTRAP, SIGBUS, SIGSEGV, ...), 126 or 127 (the command could not start), no message (a silent failure), or the program
ran (refused too late).

A refusal message is a line with refusal phrasing (mutually exclusive, not compatible, incompatible, not supported,
cannot be enabled/combined/used/specified, cannot specify, not allowed with, conflicts with) that comes from rocprofv3
or the SDK: it carries rocprofv3's own prefix (``[rocprofv3] Fatal error:``, ``rocprofv3: error:``, ``Fatal error:``),
a glog error line (``E1212 10:20:30...``) or names an option (``--pmc``). "cannot open ..." and other I/O errors are
not refusals.

Standard library only (staged to the GPU node and imported by the controller, Python 3.10 or newer).
"""

from __future__ import annotations

from dataclasses import dataclass
import re

PHRASE = re.compile(
    r"mutually exclusive|not compatible|incompatible|not supported|cannot be (?:enabled|combined|used|specified)"
    r"|cannot specify|not allowed with|conflicts? with",
    re.I,
)
SOURCE = re.compile(r"\[rocprofv3\]|rocprofv3(?:\.py)?: error|Fatal error|(?:^|\s)[EF]\d{4} \d\d:\d\d|--[a-z]")
TIME_LIMIT_RCS = frozenset({124, 137})
NOT_STARTED_RCS = frozenset({126, 127})


def is_message(line: str) -> bool:
    """A refusal line: refusal phrasing from rocprofv3 or the SDK (see the module docstring)."""
    return bool(PHRASE.search(line) and SOURCE.search(line))


@dataclass(frozen=True)
class Refusal:
    refused: bool
    why: str  # refused, accepted, time_limit(rc), crashed(rc), not_started(rc), no_message(rc), program_ran(rc)
    message: str = ""  # the first refusal line


def crashed(rc: int) -> bool:
    """rc is a signal exit: shell form 128 + N for N in 1..64, or Python's negative form."""
    return rc < 0 or 128 < rc <= 128 + 64


def refusal_outcome(rc: int | None, text: str, *, program_ran: bool = False) -> Refusal:
    """Classify one run that was expected to be refused (rc in shell form; None when there is no exit status)."""
    line = next((ln.strip() for ln in text.splitlines() if is_message(ln)), "")
    if rc is None:
        return Refusal(False, "no_exit_status", line)
    if rc == 0:
        return Refusal(False, "accepted", line)
    if rc in TIME_LIMIT_RCS:
        return Refusal(False, f"time_limit(rc{rc})", line)
    if crashed(rc):
        return Refusal(False, f"crashed(rc{rc})", line)
    if rc in NOT_STARTED_RCS:
        return Refusal(False, f"not_started(rc{rc})", line)
    if program_ran:
        return Refusal(False, f"program_ran(rc{rc})", line)
    if not line:
        return Refusal(False, f"no_message(rc{rc})", line)
    return Refusal(True, "refused", line[:300])

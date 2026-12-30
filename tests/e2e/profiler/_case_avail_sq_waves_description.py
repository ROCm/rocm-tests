# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The SQ_WAVES description rocprofiler-sdk gives users (rocprofv3-avail info --pmc SQ_WAVES; the same text is in
rocprofv3 -L and in every rocpd database's counter description).

The ROCm counter reference defines SQ_WAVES as waves sent to the sequencers including both new and restored wavefronts,
and the counts of a preempted dispatch follow it. Oracle: the description mentions restored waves and does not claim
that the sum of SQ_WAVES values is the number of waves started. "Only counts new waves" alone is ambiguous ("new" can
mean since the start of collection): reported, not judged. A GPU without SQ_WAVES is not applicable; rocprofv3-avail
failing is INFRA_ERROR.
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext

WRONG = (
    (
        "sum_is_waves_started",
        re.compile(r"sum of all SQ_WAVES values will give the total number of waves started", re.I),
    ),
)
AMBIGUOUS = (("new_waves_only", re.compile(r"only counts new waves", re.I)),)


def description(txt: str) -> str:
    """The SQ_WAVES description from rocprofv3-avail info --pmc output: the text after 'Description' up to the next
    field ('Name:', 'Block:', 'Dimensions:', ... at the start of a line) or a blank line."""
    m = re.search(r"Description\s*[:=]?\s*(.*?)(?=\n\s*\n|\n\s*[A-Z][\w ]{1,20}:\s|\Z)", txt, re.S)
    return " ".join(m.group(1).split()) if m else ""


def judge(desc: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(failed, reported) = [(name, detail)]."""
    bad = [(n, rx.pattern) for n, rx in WRONG if rx.search(desc)]
    if not re.search(r"restor", desc, re.I):
        bad.append(("restored_waves_not_mentioned", "the description does not say that restored waves are counted"))
    rep = [(n, rx.pattern) for n, rx in AMBIGUOUS if rx.search(desc)]
    return bad, rep


def run(ctx: CaseContext) -> Verdict:
    avail = ctx.facts().get("rocprofv3_avail") or ""
    if not avail:  # only the build under test's own tool (facts: $ROCM_PATH/bin, never PATH)
        return missing_tool("rocprofv3-avail", rock=True, detail=f"no {ctx.node.rock_dir}/bin/rocprofv3-avail")
    rr = ctx.run(
        [avail, "info", "--pmc", "SQ_WAVES"],
        cwd=ctx.work,
        timeout=300,
        no_core=False,
        stderr_after=True,
        label="avail_info_sq_waves",
    )
    if rr.rc != 0:
        return Verdict(INFRA_ERROR, reason=f"rocprofv3-avail info --pmc SQ_WAVES failed (rc {rr.rc})")
    if "SQ_WAVES" not in rr.output:
        return Verdict(UNSUPPORTED, reason="SQ_WAVES is not listed on this GPU")
    desc = description(rr.output)
    if not desc:
        return Verdict(INFRA_ERROR, reason="no Description field in the rocprofv3-avail output")
    ctx.log(f"SQ_WAVES description: {desc}")
    bad, rep = judge(desc)
    return Verdict.from_findings(
        [Finding("", n, d, "sq_waves_description") for n, d in bad],
        reported=[f"{n}: {d} (ambiguous wording, not judged)" for n, d in rep],
        evidence={"description": desc, "description_words": len(desc.split())},
    ).mark_checked("sq_waves_description")

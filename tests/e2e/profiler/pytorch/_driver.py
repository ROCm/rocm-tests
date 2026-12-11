# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Driver cases: run one node-side driver (``drivers/<script>``) that runs and judges its own configurations, and turn
its ``PROFILER_CASE_VERDICT`` line into the test's Verdict.

The driver's line: {"status", "evidence", "new": [labels], "known": [labels ending in "(<known-defect key>)"],
"reported": [...], "checked": [known-defect keys whose checks ran]} ("checked" optional: without it the case marks
nothing as checked). Status PASS / FAIL / INCONCLUSIVE / INFRA_ERROR map to the same verdicts, SKIP_UNSUPPORTED to
UNSUPPORTED (TEST PLATFORM skip), SKIP_NO_TOOL to BLOCKED. A driver without a verdict line is INFRA_ERROR, and so is a
driver whose exit status disagrees with its verdict line (``with_driver_rc``: the drivers exit 0 after PASS or a skip,
1 after FAIL, 2 otherwise; anything else is a crash of the test's own driver after its verdict, as a lab command that
exits non-zero is INFRA_ERROR).
"""

from __future__ import annotations

import json
import posixpath
import re

from tests.common.profiler.verdict import (
    BLOCKED,
    FAIL,
    INCONCLUSIVE,
    INFRA_ERROR,
    PASS,
    UNSUPPORTED,
    Finding,
    Verdict,
)
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._context import CaseContext

LINE = re.compile(r"^PROFILER_CASE_VERDICT (\{.*\})\s*$", re.M)
TAG = re.compile(r"\(([a-z][a-z0-9_]*)\)")
HW_KEYS = (
    "gfx",
    "family",
    "avail_ok",
    "pcs_methods",
    "pcs_busy",
    "spm",
    "att",
    "xnack",
    "cu_count",
    "num_xcc",
    "se_count",
    "se_per_xcc",
)
STATUS = {
    "PASS": PASS,
    "FAIL": FAIL,
    "INCONCLUSIVE": INCONCLUSIVE,
    "INFRA_ERROR": INFRA_ERROR,
    "SKIP_UNSUPPORTED": UNSUPPORTED,
    "SKIP_NO_TOOL": BLOCKED,
}


def known_key(label: str, known: set[str]) -> str | None:
    """The known-defect key a known label ends with: the last parenthesised key of the known table."""
    keys = [k for k in TAG.findall(label) if k in known]
    return keys[-1] if keys else None


def split_label(label: str) -> tuple[str, str]:
    """(where, check) of 'mode:case:check(tag)' or 'case/mode:check(tag)'."""
    base = label.split("(", 1)[0]
    where, _, check = base.rpartition(":")
    return where, check or base


def parse(output: str, known: set[str]) -> Verdict:
    """The Verdict of a driver's output (its last verdict line)."""
    lines = LINE.findall(output)
    if not lines:
        tail = "\n".join(output.strip().splitlines()[-15:])
        return Verdict(INFRA_ERROR, reason=f"the driver printed no verdict line; last output:\n{tail}")
    doc = json.loads(lines[-1])
    v = _parse(doc, known)
    if isinstance(doc.get("checked"), list):
        v.mark_checked(*(k for k in doc["checked"] if k in known))
    return v


def _parse(doc: dict, known: set[str]) -> Verdict:
    ev = doc.get("evidence", {})
    status = STATUS.get(doc.get("status", ""), INFRA_ERROR)
    reported = [str(x) for x in doc.get("reported", [])]
    if status != FAIL:
        reason = str(ev.get("reason", "")) if status != PASS else ""
        for label in doc.get("known", []):
            reported.append(f"known (verdict {doc.get('status')}): {label}")
        return Verdict(status, reason=reason or doc.get("status", ""), evidence=ev, reported=reported)
    findings = []
    for label in doc.get("new", []):
        where, check = split_label(label)
        findings.append(Finding(where, check, label))
    for label in doc.get("known", []):
        where, check = split_label(label)
        # a label whose tag is not a key of the known tables stays untagged, so it fails the test as new
        findings.append(Finding(where, check, label, known=known_key(label, known)))
    if not findings:
        findings.append(Finding("", "fail_without_findings", json.dumps(ev)[:600]))
    return Verdict(FAIL, findings=findings, evidence=ev, reported=reported)


# the exit status a driver gives after each verdict (``drivers/_driver_common.verdict``)
DRIVER_RC = {PASS: 0, UNSUPPORTED: 0, BLOCKED: 0, FAIL: 1, INCONCLUSIVE: 2, INFRA_ERROR: 2}


def with_driver_rc(v: Verdict, rc: int | None, printed: bool) -> Verdict:
    """*v* with ``driver_rc`` in its evidence; INFRA_ERROR when the driver printed a verdict line and its exit status is
    not the one that verdict gives (a crash of the driver after the line). *printed*: a verdict line was found."""
    v.evidence["driver_rc"] = rc
    if not printed or rc == DRIVER_RC.get(v.status):
        return v
    return Verdict(
        INFRA_ERROR,
        reason=f"the driver exited {rc} after printing verdict {v.status} (expected exit {DRIVER_RC.get(v.status)})",
        evidence=dict(v.evidence, driver_verdict=v.status),
        reported=[*v.reported, *(f"driver finding (not judged: driver crashed): {f.detail}" for f in v.findings)],
    )


def driver_env(ctx: CaseContext) -> dict[str, str]:
    """Variables every driver gets: test id, GPU target and hardware facts, node helper and build directories."""
    hw = ctx.hw()
    env = {
        "PROFILER_TEST_ID": ctx.case.id,
        "PROFILER_TEST_GPU_ARCH": str(hw.get("gfx", "")),
        "PROFILER_TEST_HW": json.dumps({k: hw.get(k) for k in HW_KEYS}),
        "PROFILER_TEST_NODE_HELPER": posixpath.dirname(ctx.node.helper),
        "ROCPROFV3": ctx.rocprofv3,
        "PYTHONDONTWRITEBYTECODE": "1",
        "ROCM_TEST_PROFILER_SEED": str(rounds.seed()),  # the area's session seed: run orders differ per session
    }
    if ctx.build_dir:
        env["PROFILER_TEST_BUILD"] = ctx.build_dir
    return env

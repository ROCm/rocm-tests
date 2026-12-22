# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Map a profiler test's verdict to a pytest outcome.

A case collects findings (check failures) and tags each one that is a known product defect with a key of the area's
defect table (plain-English descriptions). Mapping:

  PASS                                  pass (reported items are logged and attached)
  FAIL, every finding known             pytest.xfail naming the defects (shown as KNOWN_ISSUE)
  FAIL with a finding not known         pytest.fail listing the new findings and the known ones
  UNSUPPORTED                           pytest.skip("TEST PLATFORM: ...")
  BLOCKED (missing privilege, missing   pytest.skip("BLOCKED: ...")
  node tool)
  INFRA_ERROR (workload fails without   pytest.fail: the test could not judge the profiler (a tool or component of the
  any profiler, missing ROCm tool)      --rock-dir build missing, failed build, workload broken)
  INCONCLUSIVE                          pytest.skip("INCONCLUSIVE: ...") with the numbers as report metrics

Missing tools (one rule for every case, ``missing_tool``): anything that belongs to the ROCm build under test
(``--rock-dir``: rocprofv3, rocprofv3-avail, rocprof-sys, rocprof-compute, the thread-trace decoder, ROCm libraries
and their HIP CMake packages) is INFRA_ERROR, because that build is incomplete; a component that only some ROCm builds
ship (the -tests package's rccl-tests, the SDK's test sources) or only newer releases ship (hipFile) is UNSUPPORTED. A
tool of the node (cmake, the host compiler, MPI, perf, bpftrace, docker, traced, the Perfetto trace processor, gdb) is
BLOCKED: a documented precondition of the node, named in the reason.

A PASS that carries findings is an error of the case (pytest.fail), like a FAIL without findings.

Known defects not reproduced: a case marks the known-defect keys whose check ran in this run (``Verdict.checked``,
``mark_checked``) and the keys that cannot occur here with the reason (``mark_not_applicable``: another GPU family,
a configuration this node skipped). When the test passes or xfails, every checked key without a finding gets the
reported line "known defect not reproduced in this run: ..." (verdict JSON, log, the test item's user property
``NOT_REPRODUCED_PROPERTY``, the session's terminal summary), except keys the area lists as intermittent: those are
logged as "not seen in this run (intermittent)" only. A case that marks nothing gets no such line; its expected keys
without a finding are logged as unconfirmed (the case did not say whether their checks ran). The outcome never
changes: a fixed defect shows up in the summary until its key is removed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import json
import logging

import pytest

from framework.reporting.allure_reporter import attach_json, report_metric

logger = logging.getLogger("rocm.test")

PASS = "PASS"
FAIL = "FAIL"
UNSUPPORTED = "UNSUPPORTED"
BLOCKED = "BLOCKED"
INFRA_ERROR = "INFRA_ERROR"
INCONCLUSIVE = "INCONCLUSIVE"

# user property of a test item: the known-defect keys of its case that did not reproduce in the run (comma-separated)
NOT_REPRODUCED_PROPERTY = "profiler_known_defects_not_reproduced"
NOT_REPRODUCED_TITLE = "Profiler known defects not reproduced"


@dataclass(frozen=True)
class Finding:
    """One failed check: where (config / run), which check, the evidence, and the known-defect key if any."""

    where: str
    check: str
    detail: str
    known: str | None = None

    def label(self) -> str:
        return f"{self.where}:{self.check}" if self.where else self.check


@dataclass
class Verdict:
    """A case's result before it is turned into a pytest outcome."""

    status: str
    reason: str = ""
    findings: list[Finding] = field(default_factory=list)
    reported: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    checked: set[str] | None = None  # known-defect keys whose check ran in this run (None: the case did not say)
    not_applicable: dict[str, str] = field(default_factory=dict)  # key -> why the defect cannot occur in this run

    @classmethod
    def from_findings(cls, findings: list[Finding], **kw) -> Verdict:
        return cls(FAIL if findings else PASS, findings=list(findings), **kw)

    def mark_checked(self, *keys: str) -> Verdict:
        """The checks that can show these known defects ran in this run."""
        self.checked = set(self.checked or ()) | set(keys)
        return self

    def mark_not_applicable(self, key: str, why: str) -> Verdict:
        """The known defect *key* cannot occur in this run (why: GPU family, configuration not run, ...)."""
        self.not_applicable[key] = why
        return self


def missing_tool(name: str, *, rock: bool, detail: str = "") -> Verdict:
    """The verdict for a missing tool under the module's rule: *rock* = the tool belongs to the --rock-dir build
    (INFRA_ERROR), else a node tool (BLOCKED)."""
    if rock:
        return Verdict(
            INFRA_ERROR,
            reason=f"{name} is missing from the ROCm build under test (--rock-dir)" + (f": {detail}" if detail else ""),
        )
    return Verdict(BLOCKED, reason=f"node tool {name} is not available" + (f": {detail}" if detail else ""))


def exit_findings(checks: Iterable) -> list[Finding]:
    """Findings of node_helper.exit_status checks (profiled runs; unprofiled failures belong in an INFRA_ERROR reason,
    ``ExitReport.control_reason``)."""
    return [Finding(c.where, c.check, c.detail, c.known) for c in checks]


def summarize(findings: list[Finding], limit: int = 40) -> str:
    """Findings grouped by label with counts, one per line."""
    counts: dict[str, list[Finding]] = {}
    for f in findings:
        counts.setdefault(f.label(), []).append(f)
    lines = [f"  {lbl} ({len(fs)}x): {fs[0].detail}" for lbl, fs in list(counts.items())[:limit]]
    if len(counts) > limit:
        lines.append(f"  ... {len(counts) - limit} more")
    return "\n".join(lines)


def not_reproduced(v: Verdict, expected: Iterable[str], known_defects: Mapping[str, str]) -> list[str]:
    """Known-defect keys without a finding, when the outcome is a pass or an xfail (PASS, or FAIL whose findings all
    carry a defined key): the case's checked keys (``Verdict.checked``) or, when it marked none, its *expected* keys;
    not-applicable keys are left out. None for other outcomes, where the case may have stopped before its checks."""
    if v.status not in (PASS, FAIL) or (v.status == FAIL and not v.findings):
        return []
    if any(not f.known or f.known not in known_defects for f in v.findings):
        return []
    seen = {f.known for f in v.findings}
    pool = set(expected) if v.checked is None else set(v.checked) & set(known_defects)
    return sorted(pool - seen - set(v.not_applicable))


def classify_not_reproduced(
    v: Verdict, expected: Iterable[str], known_defects: Mapping[str, str], intermittent: Iterable[str] = ()
) -> dict[str, list[str]]:
    """{reported: checked keys not reproduced (summary line), intermittent: checked intermittent keys not seen (log
    only), unconfirmed: expected keys not seen when the case marked no checks (log only)}."""
    keys = not_reproduced(v, expected, known_defects)
    if v.checked is None:
        return {"reported": [], "intermittent": [], "unconfirmed": keys}
    flaky = set(intermittent)
    return {
        "reported": [k for k in keys if k not in flaky],
        "intermittent": [k for k in keys if k in flaky],
        "unconfirmed": [],
    }


def not_reproduced_line(key: str, known_defects: Mapping[str, str]) -> str:
    return (
        f"known defect not reproduced in this run: {key} ({known_defects.get(key, 'not in the known-defect table')}); "
        "intermittent defects can simply not occur in one run"
    )


def not_reproduced_rows(stats: Mapping[str, Iterable]) -> list[tuple[str, str]]:
    """(test id, keys) of every call-phase report in pytest's terminal statistics that carries
    ``NOT_REPRODUCED_PROPERTY``, once per test (a report can be listed under more than one statistics key), in report
    order."""
    rows: dict[str, str] = {}
    for reports in stats.values():
        for r in reports:
            if getattr(r, "when", None) != "call" or getattr(r, "nodeid", None) in rows:
                continue
            for name, value in getattr(r, "user_properties", ()):
                if name == NOT_REPRODUCED_PROPERTY:
                    rows[r.nodeid] = str(value)
                    break
    return list(rows.items())


def conclude(
    v: Verdict,
    known_defects: Mapping[str, str],
    expected: Iterable[str] = (),
    item=None,
    intermittent: Iterable[str] = (),
) -> None:
    """Turn the verdict into the test's outcome (returns only on PASS). *expected*: the known-defect keys the case can
    report; *intermittent*: keys that can simply not occur in one run. Checked keys that did not reproduce become
    reported lines and a user property of *item* (the pytest item); see the module docstring."""
    for k, val in v.metrics.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            report_metric(k, val)
        else:  # a mode that gave no value (crashed, not run) has no number to report
            logger.info("metric %s has no value (%r)", k, val)
    nr = classify_not_reproduced(v, expected, known_defects, intermittent)
    missing = nr["reported"]
    reported = [*v.reported, *(not_reproduced_line(k, known_defects) for k in missing)]
    doc = json.dumps(
        {
            "status": v.status,
            "reason": v.reason,
            "findings": [f.__dict__ for f in v.findings],
            "reported": reported,
            "known_not_reproduced": missing,
            "known_not_seen_intermittent": nr["intermittent"],
            "known_unconfirmed": nr["unconfirmed"],
            "known_checked": sorted(v.checked) if v.checked is not None else None,
            "known_not_applicable": v.not_applicable,
            "evidence": v.evidence,
        },
        indent=1,
        default=str,
    )
    logger.info("PROFILER_VERDICT %s", doc)
    attach_json(doc, name="profiler_verdict")
    for r in reported:
        logger.info("REPORTED (not judged): %s", r)
    for k in nr["intermittent"]:
        logger.info("known defect not seen in this run (intermittent): %s", k)
    if nr["unconfirmed"]:
        logger.info(
            "known defects without a finding whose checks the case did not mark as run: %s",
            ", ".join(nr["unconfirmed"]),
        )
    if missing and item is not None:
        item.user_properties.append((NOT_REPRODUCED_PROPERTY, ", ".join(missing)))
    outcome(v, known_defects)


def outcome(v: Verdict, known_defects: Mapping[str, str]) -> None:
    """Raise the pytest outcome of the verdict (returns only on PASS)."""
    if v.status == PASS:
        if v.findings:
            pytest.fail(f"PASS with findings (a case error): {v.reason}\n{summarize(v.findings)}")
        return
    if v.status == UNSUPPORTED:
        pytest.skip(f"TEST PLATFORM: {v.reason}")
    if v.status == BLOCKED:
        pytest.skip(f"BLOCKED: {v.reason}")
    if v.status == INCONCLUSIVE:
        pytest.skip(f"INCONCLUSIVE: {v.reason}")
    if v.status == INFRA_ERROR:
        pytest.fail(f"INFRA_ERROR (the profiler could not be judged): {v.reason}")
    if v.status != FAIL:
        pytest.fail(f"unknown verdict {v.status!r}: {v.reason}")
    if not v.findings:
        pytest.fail(f"FAIL without findings: {v.reason}")
    unknown_keys = sorted({f.known for f in v.findings if f.known and f.known not in known_defects})
    if unknown_keys:
        pytest.fail(f"findings tagged with undefined known-defect keys {unknown_keys}:\n{summarize(v.findings)}")
    new = [f for f in v.findings if not f.known]
    known = [f for f in v.findings if f.known]
    if new:
        pytest.fail(
            f"{len(new)} new finding(s) (not a known defect):\n{summarize(new)}"
            + (f"\nalso known:\n{summarize(known)}" if known else "")
        )
    keys = sorted({f.known for f in known if f.known})
    pytest.xfail("Known defect(s): " + " | ".join(known_defects[k] for k in keys) + f"\nobserved:\n{summarize(known)}")

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Parsers for the pytest summary line and the JUnit XML report of a ``test_transformers.py`` run.

The verdict uses both. The summary line is pytest's own count of the run, and the JUnit report
(``pytest --junitxml``) is the per-case record that names what failed. :func:`reconcile` requires the
two to agree, so a report cut short by a crash, or a misread summary, is never taken as a clean run.

JUnit counts are taken per element, not per case: a failing subtest adds a ``<failure>`` to its
parent's case while the parent's own pass still counts as passed, and a class teardown error adds an
``<error>`` to the case of the test that passed before it. A non-strict XPASS is a clean case, which
the summary counts as ``xpassed``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from xml.etree import ElementTree

# pytest's final line, e.g. "==== 2 failed, 9000 passed, 3 skipped in 1800.12s (0:30:00) ====".
_SUMMARY_RE = re.compile(r"^=+ (?P<body>.+?) in [\d.]+s\b.*=+$", re.MULTILINE)
_COUNT_RE = re.compile(r"(\d+) ([a-z][a-z ]*[a-z])")
_COUNTED = {
    "passed": "passed",
    "failed": "failed",
    "error": "errors",
    "errors": "errors",
    "skipped": "skipped",
    "xfailed": "xfailed",
    "xpassed": "xpassed",
}

# pytest's JUnit writer records a failed report that carries an xfail reason as this <skipped>.
_UNEXPECTED_PASS = "xfail-marked test passes unexpectedly"


@dataclass
class PytestSummary:
    """Counts from pytest's summary line. Deselected, warnings, reruns and passed subtests are not counted."""

    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    xfailed: int = 0
    xpassed: int = 0

    @property
    def ran(self) -> int:
        """Cases that reached a pass or fail verdict."""
        return self.passed + self.xpassed + self.failed + self.errors


@dataclass
class JunitReport:
    """Element counts from a pytest JUnit XML report.

    Attributes:
        cases:         ``<testcase>`` elements.
        clean:         Cases with no ``<failure>``, ``<error>`` or ``<skipped>`` child.
        failures:      ``<failure>`` elements, plus ``<skipped>`` elements for unexpected passes.
        errors:        ``<error>`` elements (setup and teardown errors).
        skipped:       ``<skipped>`` elements for skips.
        xfailed:       ``<skipped type="pytest.xfail">`` elements.
        failed_names:  Node ids of cases with a failure, for diagnostics.
        errored_names: Node ids of cases with an error, for diagnostics.
    """

    cases: int = 0
    clean: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    xfailed: int = 0
    failed_names: list[str] = field(default_factory=list, repr=False)
    errored_names: list[str] = field(default_factory=list, repr=False)


def parse_summary(output: str) -> PytestSummary | None:
    """Parse the last pytest summary line in *output*.

    Args:
        output: pytest's terminal output.

    Returns:
        The counts, or ``None`` when *output* has no summary line (pytest did not finish).
    """
    matches = list(_SUMMARY_RE.finditer(output))
    if not matches:
        return None
    summary = PytestSummary()
    for number, category in _COUNT_RE.findall(matches[-1].group("body")):
        name = _COUNTED.get(category)
        if name is not None:
            setattr(summary, name, getattr(summary, name) + int(number))
    return summary


def _case_id(case: ElementTree.Element) -> str:
    """Return a readable node id for a ``<testcase>`` element."""
    classname = case.get("classname", "")
    name = case.get("name", "")
    return f"{classname}::{name}" if classname else name


def parse_junit_xml(xml_text: str) -> JunitReport | None:
    """Parse a pytest ``--junitxml`` report.

    Args:
        xml_text: The report content; empty when pytest exited before writing it.

    Returns:
        The element counts, or ``None`` when the report is empty or is not valid XML.
    """
    text = xml_text.strip()
    if not text:
        return None
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        return None

    report = JunitReport()
    for case in root.iter("testcase"):
        report.cases += 1
        outcomes = [child for child in case if child.tag in ("failure", "error", "skipped")]
        if not outcomes:
            report.clean += 1
        for child in outcomes:
            if child.tag == "error":
                report.errors += 1
                report.errored_names.append(_case_id(case))
            elif child.tag == "failure" or child.get("message") == _UNEXPECTED_PASS:
                report.failures += 1
                report.failed_names.append(_case_id(case))
            elif child.get("type") == "pytest.xfail":
                report.xfailed += 1
            else:
                report.skipped += 1
    return report


def reconcile(summary: PytestSummary, junit: JunitReport) -> str:
    """Compare the JUnit report with the summary line.

    Failures, errors, skips and xfails must match exactly. Clean cases must equal passed plus xpassed
    when nothing failed. Otherwise they may be fewer, because a failing subtest or a teardown error
    hides the pass of the case it is attached to.

    Args:
        summary: Counts from :func:`parse_summary`.
        junit:   Counts from :func:`parse_junit_xml`.

    Returns:
        ``""`` when they agree, else a description of every count that differs.
    """
    pairs = {
        "failed": (junit.failures, summary.failed),
        "errors": (junit.errors, summary.errors),
        "skipped": (junit.skipped, summary.skipped),
        "xfailed": (junit.xfailed, summary.xfailed),
    }
    problems = [f"{name}: JUnit {got}, summary {want}" for name, (got, want) in pairs.items() if got != want]
    passed = summary.passed + summary.xpassed
    clean_run = summary.failed == 0 and summary.errors == 0
    if junit.clean > passed or (clean_run and junit.clean != passed):
        problems.append(f"clean cases: JUnit {junit.clean}, summary passed+xpassed {passed}")
    return "; ".join(problems)

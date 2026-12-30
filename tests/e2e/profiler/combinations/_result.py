# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Controller-side reading of the node-side runner's result line (``COMBO_RESULT <json>``) into a case verdict."""

from __future__ import annotations

import ast
import json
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

RESULT_MARKER = "COMBO_RESULT "
STATUSES = {PASS, FAIL, INCONCLUSIVE, UNSUPPORTED, BLOCKED, INFRA_ERROR}
METRIC_RE = re.compile(r"^(.+)_(wall_x|kfd_queues|irqs)$")


def parse(output: str) -> dict | None:
    """The runner's last result line as a dict, or None when it printed none."""
    for line in reversed(output.splitlines()):
        if line.startswith(RESULT_MARKER):
            try:
                return json.loads(line[len(RESULT_MARKER) :])
            except ValueError:
                return None
    return None


def check_lines(res: dict) -> list[str]:
    """Every check as 'name: ok|FAIL detail [known=key]', then the checks that could not be made (NOT CHECKED: the run
    needed them; UNVERIFIED: the node hides their input, not counted)."""
    out = [
        f"{name}: {'ok' if ok else 'FAIL'} {detail}" + (f" known={known}" if known and not ok else "")
        for name, ok, detail, known in res.get("checks", [])
    ]
    out += [f"{name}: NOT CHECKED {why}" for name, why in res.get("unchecked", [])]
    out += [f"{name}: UNVERIFIED {why}" for name, why in res.get("unverified", [])]
    return out


def to_verdict(where: str, res: dict | None, *, rc: int, timed_out: bool, tail: str = "") -> Verdict:
    """Verdict of one runner invocation; *where* names the combination in every finding."""
    if res is None:
        if timed_out:
            return Verdict(FAIL, findings=[Finding(where, "runner_timed_out", f"rc={rc}; last output: {tail[-400:]}")])
        return Verdict(INFRA_ERROR, reason=f"the combination runner printed no result (rc {rc}): {tail[-800:]}")
    status = res.get("status", "")
    if status not in STATUSES:
        return Verdict(INFRA_ERROR, reason=f"unknown runner status {status!r}")
    ev = dict(res.get("evidence") or {})
    ev["checks"] = check_lines(res)
    metrics = {}
    for k, v in ev.items():
        m = METRIC_RE.match(k)
        if m and isinstance(v, (int, float)) and not isinstance(v, bool):
            metrics[f"{where}_{k}"] = float(v)
    findings = [
        Finding(where, name, str(detail), known or None) for name, ok, detail, known in res.get("checks", []) if not ok
    ]
    reported = list(res.get("reported") or [])
    checked = [str(k) for k in res.get("known_checked") or []]
    if status == FAIL and not findings:
        return Verdict(FAIL, reason="the runner says FAIL without a failed check", evidence=ev, reported=reported)
    if status == PASS and not res.get("checks"):
        return Verdict(INFRA_ERROR, reason="the runner says PASS without a check", evidence=ev, reported=reported)
    if status in (PASS, FAIL):
        return Verdict(
            status, findings=findings if status == FAIL else [], evidence=ev, reported=reported, metrics=metrics
        ).mark_checked(*checked)
    return Verdict(status, reason=str(res.get("reason", "")), evidence=ev, reported=reported, metrics=metrics)


def known_keys_in_source(text: str) -> set[str]:
    """Known-defect keys a runner source can tag checks with: string constants in the known argument of
    ``ch.add(name, ok, detail, known)``, in the values of KNOWN_GAPS, ROCPD_ONLY and KNOWN_ABORTS, and assigned to the
    names that carry a tag into such a call (known, known_rc, spm_att)."""
    tree = ast.parse(text)
    exprs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add":
            if len(node.args) >= 4:
                exprs.append(node.args[3])
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & {"KNOWN_GAPS", "ROCPD_ONLY", "KNOWN_ABORTS"} and isinstance(node.value, ast.Dict):
                exprs += node.value.values
            elif names & {"known", "known_rc", "spm_att"}:
                exprs.append(node.value)
    keys = set().union(*(_tag_values(e) for e in exprs))
    return {k for k in keys if re.fullmatch(r"[a-z][a-z0-9_]+", k)}


def _tag_values(e) -> set[str]:
    """The string values an expression can take (constants, both branches of a conditional, either side of or, dict
    values, the dict and default of .get()); conditions are not values."""
    if isinstance(e, ast.Constant):
        return {e.value} if isinstance(e.value, str) else set()
    if isinstance(e, ast.IfExp):
        return _tag_values(e.body) | _tag_values(e.orelse)
    if isinstance(e, ast.BoolOp):
        return set().union(*(_tag_values(v) for v in e.values))
    if isinstance(e, ast.Tuple):
        return set().union(*(_tag_values(v) for v in e.elts))
    if isinstance(e, ast.Dict):
        return set().union(*(_tag_values(v) for v in e.values))
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "get":
        return _tag_values(e.func.value) | (_tag_values(e.args[1]) if len(e.args) > 1 else set())
    return set()

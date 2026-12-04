# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""KPI / findings recorder with optional baseline comparison for regression tracking."""

import json
import os
import time


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else ("" if v is None else str(v))


class Recorder:
    def __init__(
        self,
        results_dir,
        suite="hipFile",
        title=None,
        baseline_path=None,
        tolerance=0.15,
        strict_perf=False,
    ):
        self.results_dir = results_dir
        self.suite = suite
        self.title = title or f"hipFile system tests: {suite}"
        self.tolerance = tolerance
        self.strict_perf = strict_perf
        self.entries = {}
        self.baseline = {}
        if baseline_path:
            with open(baseline_path) as f:
                self.baseline = json.load(f).get("kpis", {})
        os.makedirs(results_dir, exist_ok=True)

    def test(self, nodeid, sid):
        return TestRecord(self, nodeid, sid)

    def write(self, env_info):
        kpis = {}
        for rec in self.entries.values():
            for name, k in rec["kpis"].items():
                kpis[f"{rec['sid']}::{name}"] = k
        out = {
            "suite": self.suite,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "environment": env_info,
            "tests": self.entries,
            "kpis": kpis,
        }
        with open(os.path.join(self.results_dir, "results.json"), "w") as f:
            json.dump(out, f, indent=2, default=str)
        with open(os.path.join(self.results_dir, "summary.md"), "w") as f:
            f.write(self._markdown(env_info))
        return out

    def _sorted(self):
        return sorted(self.entries.items(), key=lambda x: (x[1]["sid"], x[0]))

    def _markdown(self, env_info):
        counts = {}
        for r in self.entries.values():
            counts[r.get("outcome", "?")] = counts.get(r.get("outcome", "?"), 0) + 1
        lines = [f"# {self.title}", ""]
        lines += [f"- **{k}:** {v}" for k, v in env_info.items()]
        lines += [
            "- **Outcomes:** " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
            "",
            "## Results",
            "",
            "| Scenario | Test | Outcome | Regressions | Findings |",
            "| --- | --- | --- | --- | --- |",
        ]
        for nodeid, r in self._sorted():
            short = nodeid.split("::", 1)[-1]
            outcome = r.get("outcome", "?") + (" (emulated)" if r.get("emulated") else "")
            lines.append(f"| {r['sid']} | `{short}` | {outcome} | " f"{len(r['regressions'])} | {len(r['findings'])} |")
        lines += ["", "## Regressions and findings", ""]
        for nodeid, r in self._sorted():
            if not (r["regressions"] or r["findings"] or r.get("skip_reason") or r.get("emulated")):
                continue
            lines.append(f"### {r['sid']} - `{nodeid.split('::', 1)[-1]}`")
            lines.append("")
            if r.get("emulated"):
                lines.append(f"- Emulated: {r['emulated']}")
            lines += [f"- **REGRESSION:** {x}" for x in r["regressions"]]
            lines += [f"- {x}" for x in r["findings"]]
            if r.get("skip_reason"):
                lines.append(f"- Skipped: {r['skip_reason']}")
            lines.append("")
        lines += [
            "## KPIs",
            "",
            "| Scenario | KPI | Value | Unit | Baseline | Change |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for _nodeid, r in self._sorted():
            for name, k in r["kpis"].items():
                base = k.get("baseline")
                change = (
                    ""
                    if base in (None, 0) or not isinstance(k["value"], (int, float))
                    else f"{(k['value'] - base) / base:+.1%}"
                )
                lines.append(
                    f"| {r['sid']} | {name} | {_fmt(k['value'])} | {k.get('unit', '')} | " f"{_fmt(base)} | {change} |"
                )
        return "\n".join(lines) + "\n"


class TestRecord:
    def __init__(self, rec, nodeid, sid):
        self.rec = rec
        self.data = rec.entries.setdefault(
            nodeid, {"sid": sid, "kpis": {}, "findings": [], "regressions": [], "info": {}}
        )

    def kpi(self, name, value, unit="", better=None):
        """Record a KPI. better='higher'|'lower' enables baseline regression checks."""
        entry = {"value": value, "unit": unit, "better": better}
        base = self.rec.baseline.get(f"{self.data['sid']}::{name}")
        if base is not None and isinstance(value, (int, float)) and better:
            b = base["value"]
            entry["baseline"] = b
            if b:
                change = (value - b) / b
                worse = change < -self.rec.tolerance if better == "higher" else change > self.rec.tolerance
                if worse:
                    msg = f"KPI `{name}` = {value:.4g}{unit} vs baseline {b:.4g}{unit} ({change:+.1%})"
                    self.data["regressions"].append(msg)
        self.data["kpis"][name] = entry
        return value

    def finding(self, text):
        """An observation worth reporting that does not fail the test."""
        self.data["findings"].append(text)

    def regression(self, text):
        """A product defect: the test keeps running, then fails once its body returns."""
        self.data["regressions"].append(text)

    def emulated(self, how):
        """Mark this run as a software emulation of the scenario's platform condition."""
        self.data["emulated"] = how

    def info(self, key, value):
        """Attach structured evidence (matrix rows, tool output excerpts) to results.json."""
        self.data["info"][key] = value
        return value

    @property
    def perf_regressions(self):
        return [r for r in self.data["regressions"] if r.startswith("KPI")]

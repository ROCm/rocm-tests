# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Run the zero-size probe through an executor and judge its verdict."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import shlex

from tests.e2e.compiler.hipstdpar._constants import (
    CASE_TIMEOUT_S,
    FAILURE_SIGNATURES,
    FAULT_PATTERNS,
    RESULT_PREFIX,
)

_FUNCTION_LINE = re.compile(r"^[0-9a-f]+ <(?P<name>[^>]+)>:$")
_CALL = re.compile(r"\bcall\w*\s+\S+\s+<(?P<callee>__hipstdpar_\w+?)(?:@\w+)?>")
# The interposer's own functions call one another, so only calls made from the
# program's own code show that allocations were rewritten.
_INTERPOSER_FUNCTION = re.compile(r"^(?:__hipstdpar_|_ZNK?6hipstd)|@plt$")


@dataclass(frozen=True)
class ProbeRun:
    """One probe process: its exit code, parsed verdict record and raw output."""

    case: str
    exit_code: int
    record: dict = field(default_factory=dict)
    output: str = ""

    @property
    def fault(self) -> str:
        """The first GPU fault banner in the output, if any."""
        for pattern in FAULT_PATTERNS:
            match = re.search(pattern, self.output, re.IGNORECASE)
            if match:
                return match.group(0)
        return ""

    @property
    def signature(self) -> str:
        """The first interposer failure string in the output, if any."""
        return next((text for text in FAILURE_SIGNATURES if text in self.output), "")

    @property
    def passed(self) -> bool:
        """True for a clean exit with a passing verdict and no fault banner."""
        return self.exit_code == 0 and self.record.get("status") == "pass" and not self.fault

    def returned_null(self):
        """Whether the probe saw a null pointer, or None when it printed no verdict."""
        return self.record.get("returned_null")

    def why(self) -> str:
        """One line describing how the run ended, for assertion messages."""
        if self.passed:
            return "passed"
        if self.exit_code < 0 or self.exit_code >= 128:
            return f"the process died (exit {self.exit_code}): {self.fault or _tail(self.output)}"
        if self.fault:
            return f"the GPU faulted (exit {self.exit_code}): {self.fault}"
        if not self.record:
            return f"exited {self.exit_code} without a verdict; last output: {_tail(self.output)}"
        parts = [str(self.record.get("reason", f"reported failure (exit {self.exit_code})"))]
        if self.record.get("what"):
            parts.append(f"what(): {self.record['what']}")
        return "; ".join(parts)


def _tail(text: str, lines: int = 3) -> str:
    kept = [line for line in text.strip().splitlines() if line.strip()][-lines:]
    return " | ".join(kept) if kept else "(no output)"


def parse_record(output: str, case: str) -> dict:
    """Return the last verdict record printed for ``case``, or an empty dict."""
    found: dict = {}
    for line in output.splitlines():
        index = line.find(RESULT_PREFIX)
        if index < 0:
            continue
        try:
            record = json.loads(line[index + len(RESULT_PREFIX) :].strip())
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("case") == case:
            found = record
    return found


def run_probe(executor, ld_path: dict, binary: str, case: str) -> ProbeRun:
    """Run one probe case in its own process on the target node."""
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    result = executor.run(
        f"env LD_LIBRARY_PATH={ld} {shlex.quote(binary)} {shlex.quote(case)}",
        timeout=CASE_TIMEOUT_S,
    )
    output = result.stdout + "\n" + result.stderr
    return ProbeRun(case, result.exit_code, parse_record(output, case), output)


def judge(run: ProbeRun, reference: ProbeRun | None = None) -> str | None:
    """Why ``run`` violates the zero-size contract, or None.

    With a ``reference`` run (libc without interposition), a null/non-null
    difference is also a violation.
    """
    if run.signature:
        return f"printed '{run.signature}'; {run.why()}"
    if not run.passed:
        return run.why()
    if reference is not None and run.returned_null() != reference.returned_null():
        return (
            f"returned {_null(run.returned_null())} where libc without interposition "
            f"returns {_null(reference.returned_null())}"
        )
    return None


def _null(flag) -> str:
    return "null" if flag else "a non-null pointer"


def interposed_calls(executor, rock_dir: str, binary: str) -> set[str]:
    """The ``__hipstdpar_*`` functions the program's own code in ``binary`` calls.

    Disassembles on the target node (llvm-objdump from the ROCm install, else
    the system objdump) and keeps only function headers and interposer calls.
    """
    rock = shlex.quote(rock_dir)
    target = shlex.quote(binary)
    pattern = "^[0-9a-f]+ <.*>:$|__hipstdpar_"
    script = (
        "tool=objdump; "
        f"for d in lib/llvm/bin llvm/bin; do [ -x {rock}/$d/llvm-objdump ] && "
        f'tool={rock}/$d/llvm-objdump && break; done; dis=$(mktemp) && "$tool" -d --no-show-raw-insn {target} '
        f'> "$dis" && {{ grep -E {shlex.quote(pattern)} "$dis" || true; }}; '
        'rc=$?; rm -f "$dis"; exit $rc'
    )
    result = executor.run(f"bash -c {shlex.quote(script)}", timeout=CASE_TIMEOUT_S)
    assert result.ok, f"could not disassemble {binary} (exit={result.exit_code}):\n{result.stderr[:500]}"
    calls: set[str] = set()
    caller = ""
    for line in result.stdout.splitlines():
        function = _FUNCTION_LINE.match(line)
        if function:
            caller = function.group("name")
            continue
        call = _CALL.search(line)
        if call and caller and not _INTERPOSER_FUNCTION.search(caller):
            calls.add(call.group("callee"))
    return calls

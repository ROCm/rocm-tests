# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pass/fail rules and failure diagnostics for the MIOpen runtime-compilation tests."""

from __future__ import annotations

from dataclasses import dataclass
import json

from tests.e2e.miopen_hiprtc._miopen_log import MiopenLog

# Operator workloads must publish every flag; a missing flag is a problem, not a silent pass.
_OPERATOR_FLAGS = ("forward_ok", "grads_ok", "grads_finite", "input_grad_nonzero")
_TRAINING_FLAGS = ("losses_finite", "losses_match", "loss_decreased")
_STDERR_TAIL_CHARS = 3000
_MAX_LISTED = 8


@dataclass(frozen=True)
class HiprtcRun:
    """One workload run: process outcome, the workload's own result and the parsed MIOpen log."""

    exit_code: int
    result: dict
    log: MiopenLog
    stderr: str

    @property
    def gpu_arch(self) -> str:
        """GPU architecture reported by the node, or ``unknown``."""
        return str(self.result.get("gpu_arch") or "unknown")

    @property
    def toolchain(self) -> str:
        """Toolchain configuration of the node: ``clean``, ``dev_tools``, ``partial`` or ``unknown``."""
        return str((self.result.get("toolchain") or {}).get("label") or "unknown")


def _required_flags(result: dict) -> tuple[str, ...]:
    """Return the result flags this workload is expected to publish."""
    if "losses" in result or result.get("op") == "training_loop":
        return _TRAINING_FLAGS
    return _OPERATOR_FLAGS


def _result_flag_problems(result: dict) -> list[str]:
    """Return problems for missing or false result flags."""
    problems = []
    for flag in _required_flags(result):
        if flag not in result:
            problems.append(f"{flag} is missing from the workload result")
        elif result[flag] is not True:
            problems.append(f"{flag} is false")
    return problems


def _outcome_problems(run: HiprtcRun) -> list[str]:
    """Return problems with the process outcome, or with the result flags when the workload finished."""
    problems = []
    if run.exit_code != 0:
        problems.append(f"workload exited with code {run.exit_code}")
    error = str(run.result.get("error") or "").strip()
    if error:
        problems.append(f"workload error: {error.splitlines()[-1]}")
    elif not run.result:
        problems.append("workload printed no result line")
    else:
        problems.extend(_result_flag_problems(run.result))
    return problems


def _compile_failure_problems(log: MiopenLog) -> list[str]:
    if not log.failures:
        return []
    return [f"runtime compilation reported {len(log.failures)} failure line(s)"]


def collect_problems(
    run: HiprtcRun, expected_calls: tuple[str, ...], expected_rnn_modes: tuple[int, ...] = ()
) -> list[str]:
    """Return every reason the run does not prove a working runtime-compiled MIOpen path."""
    problems = _outcome_problems(run)
    log = run.log
    problems.extend(_compile_failure_problems(log))
    if not log.missed:
        problems.append("no kernel was compiled; MIOpen was not used or the cache was not empty")
    if log.uncompiled:
        problems.append(f"kernels never built: {', '.join(log.uncompiled[:_MAX_LISTED])}")
    if run.exit_code == 0 and not run.result.get("error"):
        problems.extend(
            f"MIOpen call not seen: {pattern}" for pattern in expected_calls if not log.calls_matching(pattern)
        )
        problems.extend(f"MIOpen RNN mode not seen: {mode}" for mode in expected_rnn_modes if mode not in log.rnn_modes)
        if log.saved and int(run.result.get("cache_files_after") or 0) <= 0:
            problems.append("kernel cache stayed empty after a successful compile")
    return problems


def collect_fallback_problems(run: HiprtcRun, unexpected_calls: tuple[str, ...]) -> list[str]:
    """Return every reason a run with MIOpen disabled still used MIOpen or failed."""
    problems = _outcome_problems(run)
    if run.log.missed or run.log.loaded:
        problems.append("MIOpen looked up kernels although it is disabled")
    problems.extend(f"MIOpen call seen: {pattern}" for pattern in unexpected_calls if run.log.calls_matching(pattern))
    problems.extend(_compile_failure_problems(run.log))
    return problems


def describe(run: HiprtcRun, problems: list[str]) -> str:
    """Build the failure message: problems first, then the compiler evidence."""
    result = run.result
    lines = [
        "MIOpen workload check failed:",
        *(f"  - {problem}" for problem in problems),
        "",
        f"gpu: {result.get('device')} ({run.gpu_arch})  toolchain: {run.toolchain}  "
        f"torch: {result.get('torch')}  hip: {result.get('hip')}",
        f"kernels: {len(run.log.missed)} missed, {len(run.log.saved)} saved, {len(run.log.loaded)} loaded",
        f"cache files after: {result.get('cache_files_after')}",
    ]
    if run.log.compile_options:
        lines += ["HIPRTC options:", *(f"  {option}" for option in run.log.compile_options[:_MAX_LISTED])]
    lines.append(f"include paths: {list(run.log.include_paths) or 'none logged'}")
    if run.log.include_chain:
        lines += ["include chain:", *(f"  {entry}" for entry in run.log.include_chain)]
    if run.log.failures:
        lines += ["failure lines:", *(f"  {line}" for line in run.log.failures)]
    lines.append(f"environment: {json.dumps(result.get('environment', {}), indent=2)}")
    lines.append(f"stderr tail:\n{run.stderr[-_STDERR_TAIL_CHARS:]}")
    return "\n".join(lines)

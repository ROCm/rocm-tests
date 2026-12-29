# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_jax_profiling.py -- TP-JAX-01..06: jax.profiler with rocprofiler-sdk on one ROCm GPU.

Runs LLM inference (4 to 8 billion parameters) in JAX and checks the trace that ``jax.profiler`` records through the
ROCm profiling libraries, and what the tracing costs:

* TP-JAX-01 ``trace``: the trace holds GPU kernel dispatches with names and valid timestamps for the prefill and every
  decode step, the ROCm profiler library is loaded, and the traced pass gives the same token ids as the untraced one
* TP-JAX-02 ``decode_steady_state``: decode overhead (15 % and 2.0 us per dispatch)
* TP-JAX-03 ``prefill_length_sweep``: prefill overhead for prompts of 512, 2048 and 8192 tokens (5 %)
* TP-JAX-04 ``trace_start_stop_cost``: no hang and no failure over trace start, stop and serialization
* TP-JAX-05 ``idle_and_dormant_overhead``: overhead with the SDK loaded but not tracing, and after a trace (1 %)
* TP-JAX-06 ``annotation_overhead``: cost of ``TraceAnnotation`` and ``StepTraceAnnotation`` (2 %)

Precondition: pytest runs in an environment that has JAX for ROCm, normally a ``rocm/jax`` container that was pulled and
started beforehand (commands in ``README.md``). This test never calls docker; without JAX it skips with ``BLOCKED``.

The work is done by the node-side driver ``drivers/jax_profiling.py``. This module selects the case's arguments, runs
the driver through ``ProfilerNode`` (group kill on timeout, GPU selected by the framework) and maps its exit code and
JSON report to a ``Verdict``.

Markers: the ``tests/e2e/profiler`` profile supplies ``hw.gpu``, ``layer.debug_stack``, ``e2e.stack``, and ``os.linux``.
This test declares ``ci.weekly`` and ``runtime.medium``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
import pathlib
import re

import pytest

from tests.common.profiler import gpu_idle
from tests.common.profiler.command import join
from tests.common.profiler.node import ProfilerNode, library_path, stage_dir
from tests.common.profiler.verdict import BLOCKED, FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict, conclude
from tests.e2e.profiler import _hf

DRIVERS = pathlib.Path(__file__).resolve().parent / "drivers"
DRIVER = "jax_profiling.py"
DEFAULT_MODEL = "qwen25_7b_q4km"  # preset of the driver: architecture only, random weights, no model files
MODEL_ENV = "JAX_TEST_MODEL"
REPEATS_ENV = "ROCM_TEST_PROFILER_REPEATS"
TRACE_REPORT = "jax_kernel_summary.json"
OVERHEAD_REPORT = "jax_overhead_scenarios.json"
EXIT_PREREQ = 2
# the driver's message for a ROCm build without a profiling library: that build is incomplete, not the node
NO_PROFILER_LIB = "JAX cannot trace through a ROCm profiling tool"
METRIC_KEYS = (
    "overhead_pct",
    "ci95_low_pct",
    "ci95_high_pct",
    "us_per_dispatch",
    "kernels_per_step",
    "hangs",
    "failures",
)


@dataclass(frozen=True)
class JaxCase:
    """One driver scenario: its arguments, the limit of one JAX process and the limit of the whole run (seconds)."""

    id: str
    scenario: str
    args: tuple[str, ...] = ()
    repeats: bool = True
    worker_timeout: int = 900
    timeout: int = 3600

    @property
    def report(self) -> str:
        return TRACE_REPORT if self.scenario == "default" else OVERHEAD_REPORT


RANDOM = ("--weights", "random")  # the overhead depends on the kernels, not on the values
CASES = (
    JaxCase("tp_jax_01_trace", "default", repeats=False, worker_timeout=1800),
    JaxCase("tp_jax_02_decode_steady_state", "decode_steady_state", (*RANDOM, "--max-new-tokens", "129")),
    JaxCase("tp_jax_03_prefill_length_sweep", "prefill_length_sweep", (*RANDOM, "--prefill-lens", "512,2048,8192")),
    JaxCase("tp_jax_04_trace_start_stop", "trace_start_stop_cost", (*RANDOM, "--sweep-tokens", "8,64,256"), False),
    JaxCase("tp_jax_05_idle_and_dormant", "idle_and_dormant_overhead", (*RANDOM, "--max-new-tokens", "65")),
    JaxCase("tp_jax_06_annotation", "annotation_overhead", (*RANDOM, "--max-new-tokens", "65")),
)


def resolve_rock_dir(request: pytest.FixtureRequest, environ: Mapping[str, str] | None = None) -> str:
    """Optional ROCm prefix from ``--rock-dir`` or env (including ``ROCM_PATH``); empty lets the driver auto-detect."""
    env = os.environ if environ is None else environ
    cli = request.config.getoption("--rock-dir", default=None)
    return str(cli or env.get("ROCK_DIR") or env.get("ROCM_TEST_THEROCK_ROCK_DIR") or env.get("ROCM_PATH") or "")


def driver_args(case: JaxCase, work: str, rock_dir: str = "", environ: Mapping[str, str] | None = None) -> list[str]:
    """Command line of the driver for *case*."""
    env = os.environ if environ is None else environ
    args = ["--scenario", case.scenario, "--model", env.get(MODEL_ENV) or DEFAULT_MODEL, *case.args]
    if case.repeats and env.get(REPEATS_ENV):
        args += ["--repeats", env[REPEATS_ENV]]
    if rock_dir:
        args += ["--rocm-path", rock_dir]
    return [*args, "--work-dir", work, "--timeout", str(case.worker_timeout)]


def flatten_metrics(scenario: Mapping) -> dict[str, float]:
    """The numbers of an overhead scenario, with the prompt length or phase in the name where there are several."""
    parts = [("", scenario)]
    parts += [(f"prompt{p['prompt_len']}_", p) for p in scenario.get("points", ())]
    parts += [(f"{k}_", scenario[k]) for k in ("sdk_idle", "post_trace") if k in scenario]
    return {f"{pre}{k}": part[k] for pre, part in parts for k in METRIC_KEYS if k in part}


def judge(case: JaxCase, rc: int, timed_out: bool, output: str, report: Mapping | None) -> Verdict:
    """Verdict of one driver run from its exit code, output and JSON report."""
    evidence = {"scenario": case.scenario, "rc": rc, "report": report, "output_tail": output[-3000:]}
    scenario = ((report or {}).get("scenarios") or [{}])[0] if case.scenario != "default" else {}
    metrics = flatten_metrics(scenario)
    lines = [ln.strip() for ln in output.splitlines()]
    reported = [ln for ln in lines if ln.startswith("WARN ")]

    def verdict(status: str, reason: str = "", findings: list[Finding] | None = None) -> Verdict:
        return Verdict(status, reason, findings or [], reported, evidence, metrics)

    if timed_out:
        return verdict(FAIL, findings=[Finding(case.id, "timeout", f"no exit within {case.timeout} s")])
    if rc == EXIT_PREREQ:
        why = next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("PREREQUISITE:")), "")
        if not why:
            return verdict(INFRA_ERROR, f"the driver rejected its arguments: {output[-500:]}")
        return verdict(INFRA_ERROR if NO_PROFILER_LIB in why else BLOCKED, why)
    if rc != 0:
        why = next((ln for ln in reversed(lines) if re.match(r"(RESULT: )?FAIL\b", ln)), output[-500:])
        return verdict(FAIL, findings=[Finding(case.id, "driver_exit", f"exit {rc}: {why}")])
    if not report:
        return verdict(INFRA_ERROR, f"the driver passed but {case.report} is missing or unreadable")
    if case.scenario == "default":
        return verdict(PASS)
    status = scenario.get("verdict")
    if status == INCONCLUSIVE:
        return verdict(INCONCLUSIVE, f"the confidence interval spans the limit ({metrics}); raise {REPEATS_ENV}")
    if status != PASS:
        return verdict(INFRA_ERROR, f"exit 0 with scenario verdict {status!r}")
    return verdict(PASS)


def read_report(node: ProfilerNode, path: str) -> dict | None:
    """The driver's JSON report, None when it is missing or not JSON."""
    try:
        doc = json.loads(node.sh(f"cat {join([path])}", timeout=60).stdout or "")
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
@pytest.mark.parametrize("jax_case", CASES, ids=lambda c: c.id)
def test_jax_profiling(jax_case: JaxCase, request, target_executor, framework_config) -> None:
    """TP-JAX-01..06: jax.profiler records an LLM inference on one GPU correctly and within the overhead limits."""
    rock_dir = resolve_rock_dir(request)
    inherited_ld = os.environ.get("LD_LIBRARY_PATH", "")
    node = ProfilerNode(
        target_executor,
        rock_dir=rock_dir,
        ld_library_path=library_path(rock_dir, inherited_ld) if rock_dir else inherited_ld,
        log_dir=pathlib.Path(framework_config.framework.artifact_dir) / "profiler" / jax_case.id,
        extra_env=_hf.offline_env(),
    )
    probe = node.sh(f"{node.python} -c 'import jax, jaxlib, numpy; print(jax.__version__)'")
    if "DRY_RUN=1" in (probe.stdout or ""):
        return
    if not probe.ok:
        why = (probe.stderr or probe.stdout or "").strip()[-500:]
        reason = f"{node.python} cannot import JAX; run pytest inside the ROCm JAX container (README.md): {why}"
        conclude(Verdict(BLOCKED, reason), {})

    gpu_idle.precheck(node)
    driver = f"{stage_dir(target_executor, DRIVERS)}/{DRIVER}"
    work = node.mkdtemp("jax")
    try:
        run = node.run(
            [node.python, driver, *driver_args(jax_case, work, rock_dir)],
            cwd=work,
            timeout=jax_case.timeout,
            label=jax_case.id,
        )
        verdict = judge(jax_case, run.rc, run.timed_out, run.output, read_report(node, f"{work}/{jax_case.report}"))
        verdict.evidence["jax"] = (probe.stdout or "").strip()
        if run.kfd_leftover:
            verdict.reported.append(f"processes still on the GPU after the run: {list(run.kfd_leftover)}")
        conclude(verdict, {}, item=request.node)
    finally:
        if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1":
            node.sh(f"rm -rf {join([work])}")

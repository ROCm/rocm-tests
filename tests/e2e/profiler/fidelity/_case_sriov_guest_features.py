# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The rocprofv3 feature set inside an SR-IOV guest (a virtual machine with one virtual function per GPU).

19 configurations (API traces, kernel, copy, allocation, scratch, graph, event and KFD traces, system trace, counters,
PC sampling, thread trace, SPM, combinations) on feat_app, on the GPU under test. Each configuration must either
produce its data (the records it produces on bare metal: the application's 1,100 k_compute kernels, 400 copies,
counter events, thread-trace files, ...) or exit non-zero with an error message. Oracle: every configuration has a
result; none exits 0 with its data missing; a non-zero exit prints an error. Configurations that exit 0 with data
missing are split into "after a warning" and "nothing printed" (the warning's first line is logged). Which features a
virtual function supports is reported. Configurations the matrix skips because the GPU lacks the feature (PC sampling,
SPM, thread trace) are listed, not counted as missing; so is spm_ok when the shared per-boot SPM budget refuses its
session (it takes one before the matrix runs; reported). Runs only in a virtual machine (``systemd-detect-virt --vm``,
which does not count a container as one, else the CPU's hypervisor flag); ROCM_TEST_PROFILER_SRIOV_FORCE=1 runs it
anywhere.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._feat_matrix import CFGS, SPM_CFG, feat_matrix, rows, with_spm_budget

FORCE_ENV = "ROCM_TEST_PROFILER_SRIOV_FORCE"
LOUD = re.compile(r"error|not supported|unsupported|fail", re.I)
WARN = re.compile(r"^[WEF]\d{4} |\[rocprofv3\] Warning|not supported|unsupported", re.M)
# lines every run prints: the result-file notice, the per-queue replacement notice, timing lines, start-up notices
GENERIC = re.compile(
    r"Opened result file|queue_controller\.cpp|replacing hsa_amd_queue_create|simple_timer\.cpp|HSA initialized|"
    r"SQL database|tool initialization|tool finalization|output generation"
)


def _kern(f: str, k: str) -> bool:
    return "k_compute=1100" in k


def _num(f: str, key: str) -> int:
    m = re.search(rf"{key}=(\d+)", f)
    return int(m.group(1)) if m else 0


EXPECT = {
    "kt": _kern,
    "scratch": _kern,
    "graph": _kern,
    "event": _kern,
    "runtime": _kern,
    "sys": _kern,
    "hip": lambda f, k: "HIP_RUNTIME_API" in f,
    "hip_runtime": lambda f, k: "HIP_RUNTIME_API" in f,
    "hsa": lambda f, k: "HSA_CORE_API" in f,
    "marker": lambda f, k: "MARKER_CORE_RANGE_API" in f,
    "copy": lambda f, k: _num(f, "memory_copies") >= 400,
    "alloc": lambda f, k: _num(f, "memory_allocations") > 0,
    "kfd": lambda f, k: "KFD_" in f,
    "pmc": lambda f, k: _kern(f, k) and _num(f, "rocpd_pmc_event") > 0,
    "c_pmc_kt": lambda f, k: _kern(f, k) and _num(f, "rocpd_pmc_event") > 0,
    "c_pcs_kt": _kern,
    "att": lambda f, k: ".att:" in f,
    "spm_ok": lambda f, k: _num(f, "rocpd_sample") > 0,
    "pcs_1ms": lambda f, k: True,  # exit code only
}


SKIPPED = re.compile(r"^feat (\S+) skipped=unsupported\(([^)]*)\)", re.M)


def hw_skipped(text: str) -> dict[str, str]:
    """{configuration: feature} the matrix skipped because the GPU lacks the feature."""
    return dict(SKIPPED.findall(text or ""))


def classify(
    r: dict[str, tuple[int, str, str]], skipped: dict[str, str] | None = None
) -> tuple[list[str], list[str], list[str], list[str]]:
    """(works, refused_with_error 'name:rcN', silent_loss, not_run); hardware-skipped configurations are in none."""
    works, loud, silent, missing = [], [], [], []
    for c, fn in EXPECT.items():
        if c in (skipped or {}):
            continue
        if c not in r:
            missing.append(c)
            continue
        rc, f, k = r[c]
        if rc != 0:
            loud.append(f"{c}:rc{rc}")
        elif fn(f, k):
            works.append(c)
        else:
            silent.append(c)
    return works, loud, silent, missing


def first_warning(log: str) -> str:
    for m in WARN.finditer(log or ""):
        line = (log or "")[m.start() :].split("\n", 1)[0]
        if not GENERIC.search(line):
            return line[:100]
    return ""


def verdict_of(works, loud, silent, missing, no_message, warned, quiet) -> tuple[str, str]:
    if not works and not loud:
        return INFRA_ERROR, "the feature matrix gave no rows"
    if missing:
        return INFRA_ERROR, f"configurations without a result: {','.join(missing)}"
    if not silent:
        if no_message:
            return "FAIL", "non_zero_exit_without_an_error_message"
        return "PASS", ""
    if not quiet:
        return "FAIL", "configurations_exit_0_with_their_data_missing_after_a_warning"
    return "FAIL", "configurations_exit_0_with_their_data_missing_and_nothing_printed"


def vm_guest(ctx: CaseContext) -> str:
    """The virtual machine the node runs in, 'none' on bare metal. A container is not a virtual machine:
    ``systemd-detect-virt --vm`` leaves containers out (and names the hypervisor from inside a container in a guest);
    without the tool the CPU's hypervisor flag decides."""
    vr = ctx.sh("if command -v systemd-detect-virt >/dev/null; then systemd-detect-virt --vm; else echo no_tool; fi")
    lines = (vr.stdout or "").strip().splitlines()
    virt = lines[-1].strip() if lines else ""
    if virt and virt != "no_tool":
        return virt
    return "hypervisor_cpu_flag" if ctx.sh("grep -qw hypervisor /proc/cpuinfo").ok else "none"


def run(ctx: CaseContext) -> Verdict:
    virt = vm_guest(ctx)
    if virt == "none" and os.environ.get(FORCE_ENV) != "1":
        return Verdict(UNSUPPORTED, reason=f"not a virtual machine guest ({FORCE_ENV}=1 runs it anyway)")
    ids = ctx.sh(
        'for d in /sys/bus/pci/devices/*; do [ "$(cat $d/vendor 2>/dev/null)" = 0x1002 ] && '
        "{ c=$(cat $d/class); [ $c = 0x120000 ] || [ $c = 0x038000 ]; } && cat $d/device; done | sort -u"
    )
    gpu_ids = ",".join(x for x in (ids.stdout or "").split() if x)
    gpu = (ctx.facts().get("rocr_visible_devices") or "0").split(",")[0]
    fm = ctx.path("fm")
    names, spm_skip = with_spm_budget(ctx, CFGS, "profiler fidelity SR-IOV guest case")
    text = feat_matrix(ctx, fm, gpu, names)
    r, skipped = rows(text), hw_skipped(text)
    if spm_skip:
        skipped[SPM_CFG] = "spm_budget_used"
    works, loud, silent, missing = classify(r, skipped)
    no_message = []
    for c in loud:
        n = c.split(":", 1)[0]
        log = ctx.sh(f"cat {join([fm + '/' + n + '/app.log'])} 2>/dev/null").stdout
        if not LOUD.search(log or ""):
            no_message.append(n)
    warned, quiet = [], []
    for c in silent:
        w = first_warning(ctx.sh(f"cat {join([fm + '/' + c + '/app.log'])} 2>/dev/null").stdout)
        if w:
            warned.append(c)
            ctx.log(f"{c}: exit 0, data missing, first warning line: {w}")
        else:
            quiet.append(c)
    ctx.rm(fm)
    ev = {
        "virt": virt,
        "gpu_device_ids": gpu_ids,
        "works": len(works),
        "refused_with_error": loud,
        "silent_loss": silent,
        "not_run": missing,
        "not_on_this_gpu": ",".join(f"{c}({f})" for c, f in sorted(skipped.items())) or "-",
        "no_message_for": no_message,
        "exit0_with_a_warning": warned,
        "exit0_nothing_printed": quiet,
    }
    ctx.log(str(ev))
    status, why = verdict_of(works, loud, silent, missing, no_message, warned, quiet)
    if status == INFRA_ERROR:
        return Verdict(INFRA_ERROR, reason=why, evidence=ev)
    reported = [spm_skip] if spm_skip else []
    if status == "FAIL":
        f = Finding("", why, f"silent={silent} no_message={no_message}")
        return Verdict.from_findings([f], evidence=ev, reported=reported)
    return Verdict.from_findings([], evidence=ev, reported=reported)

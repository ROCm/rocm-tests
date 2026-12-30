# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The one case module of the feature-coverage sub-area: run a case's node-side driver and judge its console text.

Steps: the case's gates (GPU features from the hardware profile, readable kernel log, host tools, root or passwordless
sudo), the driver command with its placeholders filled in, the driver run on the node under the area's run wrapper (or
its console text reused from an earlier case of the session that ran the same driver command on the same GPUs), the
case's oracle on that text, then the lab judgement on top: a ``LAB_INFRA_ERROR`` line, an oracle exception, a driver
that did not exit 0 or a run the driver reports with exit 126/127 or a loader error (it never started) is INFRA_ERROR;
a stuck SPM session is a known defect; a node-wide measurement taken while other processes used a GPU is INCONCLUSIVE.

Placeholders in ``LabCase.args`` / ``LabCase.env``: ``{R}`` ROCm directory, ``{O}`` the case's work directory, ``{G}``
and ``{G2}`` the first and second GPU the framework gave the test (ROCr index), ``{HW}`` the hardware facts file,
``{B}`` the shared build directory, ``{D}`` the sub-area's staged ``drivers`` directory, ``{S}`` the area's ``src``.

A case with ``as_root`` runs its driver as root (``ctx.run(..., as_root=True)``: root, else passwordless sudo, with only
the node's base variables, PATH, ROCR_VISIBLE_DEVICES and the case's own variables passed by name). The driver is the
staged copy of this repository's ``drivers/`` directory, which the test user can write: run such cases only on a test
node whose user you trust.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from typing import TYPE_CHECKING

from tests.common.profiler import hw_profile
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.risky import risky_allowed
from tests.common.profiler.verdict import (
    BLOCKED,
    FAIL,
    INCONCLUSIVE,
    INFRA_ERROR,
    PASS,
    UNSUPPORTED,
    Finding,
    Verdict,
    missing_tool,
)
from tests.e2e.profiler._torch_env import torch_precondition as area_torch_precondition

if TYPE_CHECKING:
    from tests.e2e.profiler._context import CaseContext
    from tests.e2e.profiler.coverage._cases import LabCase

# counters the drivers ask for by their CDNA name; the controller resolves each to this GPU's name or ''
DRIVER_COUNTERS = (
    "SQ_WAVES",
    "SQ_WAVES_RESTORED",
    "SQ_BUSY_CYCLES",
    "GRBM_COUNT",
    "GRBM_GUI_ACTIVE",
    "TCC_HIT_sum",
    "TCC_MISS_sum",
    "TCC_REQ_sum",
    "TA_BUSY_avr",
)
SPM_STUCK = "spm_session_stuck"
VERDICT_MAP = {
    "PASS": PASS,
    "FAIL": FAIL,
    "INCONCLUSIVE": INCONCLUSIVE,
    "SKIP_UNSUPPORTED": UNSUPPORTED,
    "SKIP_NO_TOOL": BLOCKED,
    "SKIP_BLOCKED": BLOCKED,
    "INFRA_ERROR": INFRA_ERROR,
}


class LabCache:
    """Console text of driver commands run in this session, by command key: cases that share one driver command (the
    same driver, arguments, environment, GPUs and ROCm) judge the first run's text instead of running it again."""

    def __init__(self) -> None:
        self.runs: dict[str, tuple[int, str, str]] = {}

    def get(self, key: str) -> tuple[int, str, str] | None:
        return self.runs.get(key)

    def put(self, key: str, rc: int, text: str, who: str) -> None:
        self.runs[key] = (rc, text, who)


def hw_facts(hw: dict) -> dict:
    """What the drivers need from the hardware profile (written to the node as ``{HW}``)."""
    return {
        "gfx": hw.get("gfx", ""),
        "family": hw.get("family", ""),
        "pcs_methods": [m for m in ("host_trap", "stochastic") if hw_profile.supports(f"pcs_{m}", hw)],
        "spm": hw_profile.supports("spm", hw),
        "att": hw_profile.supports("att", hw),
        "xnack": hw_profile.supports("xnack", hw),
        "se_all": hw_profile.se_mask("all", hw),
        "wave_size": hw.get("wave_size", 64),
        "cu_count": hw.get("cu_count", 0),
        "mem_gb": hw.get("mem_gb", 0),
        "num_xcc": hw.get("num_xcc", 1),
        "counters": {c: hw_profile.counter(c, hw) for c in DRIVER_COUNTERS},
    }


def gpus_of(ctx: CaseContext) -> list[str]:
    v = (ctx.facts().get("rocr_visible_devices") or "0").split(",")
    return [x.strip() for x in v if x.strip()] or ["0"]


# tools of ``LabCase.needs`` that belong to the ROCm build under test (its bin directory), and those only a -tests build
# of ROCm ships; the others are node tools
ROCK_TOOLS = frozenset({"rocgdb", "rocprof-sys-run", "rocprof-sys-attach", "rocprof-compute", "rocpd"})
TESTS_PACKAGE_TOOLS = frozenset({"all_reduce_perf"})


def missing_tools(ctx: CaseContext, needs: tuple[str, ...]) -> list[str]:
    """Host tools of the case not found on the node (PATH with the ROCm bin directory first)."""
    out = []
    for x in needs:
        r = ctx.sh(f"PATH={shlex.quote(ctx.node.rock_dir + '/bin')}:$PATH command -v {shlex.quote(x)} >/dev/null")
        if not r.ok:
            out.append(x)
    return out


def substitute(template: str, subst: dict) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: subst.get(m.group(1), m.group(0)), template)


def cache_key(c: LabCase, subst: dict, gpus: list[str]) -> str:
    """Key of a driver command's output: driver, argument, later-step and environment templates, GPUs, ROCm, risky
    opt-in and the SPM budget limit (a driver skips configurations by them)."""
    import os

    parts = [
        c.driver,
        "|".join(c.args),
        "|".join(f"{d} {' '.join(a)}" for d, a in c.then),
        "|".join(c.env),
        ",".join(gpus),
        subst["R"],
        f"risky={int(risky_allowed(c.id))}",
        f"spm_max={os.environ.get('ROCM_TEST_PROFILER_SPM_MAX', '')}",
        f"perf_level={os.environ.get('ROCM_TEST_PROFILER_PERF_LEVEL', '')}",
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


NOT_STARTED_RC = re.compile(r"(?<![\w.])rc=(126|127)\b")
LOADER_ERROR = re.compile(r"error while loading shared libraries")


def not_started(text: str) -> str:
    """The first configuration line of a driver's console whose program never ran (exit 126/127: loader, exec or
    lookup failure, or a loader message), shortened; '' when every run started."""
    for line in text.splitlines():
        if NOT_STARTED_RC.search(line) or LOADER_ERROR.search(line):
            words = line.split()
            rc = NOT_STARTED_RC.search(line)
            note = LOADER_ERROR.search(line)
            return "_".join([*words[:2], rc.group(0) if rc else "", "loader_error" if note else ""]).strip("_")[:120]
    return ""


def judge(c: LabCase, text: str, rc: int) -> tuple[str, dict]:
    """Verdict and evidence of one driver run (a broken run of the test itself is INFRA_ERROR, never a PASS or a
    defect: a 'LAB_INFRA_ERROR <reason>' line, an oracle exception, a driver that exited non-zero, or a profiler or
    program run that never started: exit 126/127 or a loader error)."""
    m = re.search(r"^LAB_INFRA_ERROR (.*)$", text, re.M)
    if m:
        return "INFRA_ERROR", {"reason": m.group(1).strip()[:300], "driver_rc": rc}
    try:
        v, ev = c.oracle(text)
    except Exception as e:
        return "INFRA_ERROR", {"reason": f"oracle_error:{type(e).__name__}:{e}"[:300], "driver_rc": rc}
    ev = dict(ev, driver_rc=rc)
    if rc != 0 and v in ("PASS", "FAIL", "INCONCLUSIVE"):
        ev = {k: x for k, x in ev.items() if k not in ("known", "new", "kind")}
        return "INFRA_ERROR", dict(ev, reason=f"driver_exited_{rc}(partial_output)", oracle_verdict=v)
    never_ran = not_started(text)
    if never_ran and v in ("PASS", "FAIL", "INCONCLUSIVE"):
        ev = {k: x for k, x in ev.items() if k not in ("known", "new", "kind")}
        return "INFRA_ERROR", dict(ev, reason=f"a_run_of_the_driver_did_not_start({never_ran})", oracle_verdict=v)
    stuck = re.search(r"^spm_leftover pids=\[([^\]]*)\]", text, re.M)
    if stuck and v in ("PASS", "FAIL", "INCONCLUSIVE"):
        ev = dict(ev, spm_leftover=stuck.group(1))
        ev.setdefault("known", []).append(f"{SPM_STUCK}:pids={stuck.group(1)}")
        return "FAIL", ev
    if c.idle and v in ("PASS", "FAIL"):
        rx = r"^idle_check (\S+) scope=\S+ foreign=\[([^\]]*)\]"
        busy = [f"{m.group(1)}:{m.group(2).strip()}" for m in re.finditer(rx, text, re.M) if m.group(2).strip()]
        if busy:
            moved = {f"oracle_{k}": ev.pop(k) for k in ("known", "new", "kind") if k in ev}
            return "INCONCLUSIVE", dict(
                ev,
                **moved,
                oracle_verdict=v,
                other_gpu_processes=";".join(busy)[:300],
                reason="other_GPU_processes_during_the_measurement(node-wide_counts)",
            )
        if not re.search(r"^idle_check ", text, re.M):
            ev["idle_check"] = "not_run"
        unverified = re.findall(r"^idle_check \S+ .*\bverified=no\(([^)]*)\)", text, re.M)
        if unverified:
            ev["idle_check"] = f"unverified({unverified[0]};a_GPU_process_can_be_missing_from_KFD_sysfs)"
    return v, ev


def to_verdict(c: LabCase, v: str, ev: dict) -> Verdict:
    """The lab verdict as the area's Verdict: known items become known findings, ``new`` a new finding, a FAIL with
    neither one new finding; numbers of a measurement become report metrics."""
    status = VERDICT_MAP.get(v, INFRA_ERROR)
    notes = [str(x) for x in ev.pop("reported", [])]
    ran = [str(k) for k in ev.pop("checked", [])]
    na = {str(k): str(w) for k, w in (ev.pop("not_applicable", None) or {}).items()}
    metrics = {}
    if v == "PASS":
        for k, x in ev.items():
            if isinstance(x, int | float) and not isinstance(x, bool):
                metrics[f"{c.sid}_{k}"] = float(x)
    if status != FAIL:
        reason = str(ev.get("reason", "")) or (f"oracle verdict {v}" if status != PASS else "")
        return _marked(Verdict(status, reason=reason, reported=notes, evidence=ev, metrics=metrics), ran, na)
    findings = []
    for item in ev.get("known", []):
        key, _, detail = str(item).partition(":")
        findings.append(Finding(c.sid, detail or key, detail or key, key))
    if ev.get("new"):
        findings.append(Finding(c.sid, "new", str(ev["new"])))
    if not findings:
        summary = " ".join(f"{k}={x}" for k, x in ev.items())[:500]
        findings.append(Finding(c.sid, "failed", summary))
    return _marked(Verdict(FAIL, findings=findings, reported=notes, evidence=ev), ran, na)


def _marked(v: Verdict, ran: list[str], na: dict[str, str]) -> Verdict:
    v.mark_checked(*ran)
    for key, why in na.items():
        v.mark_not_applicable(key, why)
    return v


def write_node_file(ctx: CaseContext, path: str, text: str) -> None:
    r = ctx.sh(f"printf '%s' {shlex.quote(text)} > {shlex.quote(path)}")
    if not r.ok:
        raise RuntimeError(f"cannot write {path} on the node: {r.stderr[-300:]}")


def torch_precondition(ctx: CaseContext) -> Verdict | None:
    """None when the provisioned PyTorch can run a PyTorch case, else the area's one PyTorch rule (_torch_env): no
    PyTorch or not a ROCm build UNSUPPORTED, a broken import or a ROCm PyTorch without a GPU INFRA_ERROR, built for
    another HIP than the profiler under test (or not verifiable) UNSUPPORTED."""
    return area_torch_precondition(ctx, ("torch",))


def program_precondition(ctx: CaseContext, c: LabCase) -> Verdict | None:
    """None when every optional program the case cannot run without (``LabCase.needs_programs``) was built; else
    ``CaseContext.missing_optional``: UNSUPPORTED naming the build's skip reason (a library or compiler this ROCm
    lacks), INFRA_ERROR when CMake meant to build it (its compilation failed)."""
    for p in c.needs_programs:
        v = ctx.missing_optional(p)
        if v is not None:
            return v
    return None


def run(ctx: CaseContext) -> Verdict:
    c: LabCase = ctx.case  # type: ignore[assignment]
    hw = ctx.hw()
    lacking = [f for f in c.features if not hw_profile.supports(f, hw)]
    if lacking:
        return Verdict(UNSUPPORTED, reason=f"{lacking[0]} not supported on {hw.get('gfx') or 'this GPU'}")
    if c.klog and not ctx.node.klog().get("readable"):
        return Verdict(BLOCKED, reason="kernel log not readable (needs passwordless sudo or kernel.dmesg_restrict=0)")
    missing = missing_tools(ctx, c.needs)
    rock = [x for x in missing if x in ROCK_TOOLS]
    if rock:  # the missing-tool rule (verdict module): the ROCm build under test is incomplete
        return missing_tool(",".join(rock), rock=True, detail="needed by the case")
    tests_pkg = [x for x in missing if x in TESTS_PACKAGE_TOOLS]
    if tests_pkg:
        return Verdict(UNSUPPORTED, reason=f"{','.join(tests_pkg)} is in a -tests build of ROCm only, not in this one")
    if missing:
        return missing_tool(",".join(missing), rock=False, detail="needed by the case")
    if c.root:
        require_root_or_sudo(ctx.facts(), c.description)
    if c.nonroot and int(ctx.facts().get("euid", -1)) == 0:
        return Verdict(
            UNSUPPORTED, reason="needs a node user that is not root (the case checks what a normal user gets)"
        )
    v = torch_precondition(ctx) if c.torch else None
    if v:
        return v
    v = program_precondition(ctx, c)
    if v:
        return v
    gpus = gpus_of(ctx)
    subst = {
        "R": ctx.node.rock_dir,
        "O": ctx.work,
        "G": gpus[0],
        "G2": gpus[1] if len(gpus) > 1 else gpus[0],
        "HW": ctx.path("hw.json"),
        "B": ctx.build_dir or "",
        "D": ctx.staged.get("drivers", ""),
        "S": ctx.src,
        "PY": ctx.torch_python or ctx.node.python,
    }
    write_node_file(ctx, subst["HW"], json.dumps(hw_facts(hw)))
    cache: LabCache | None = getattr(ctx, "lab_cache", None)
    key = cache_key(c, subst, gpus)
    hit = cache.get(key) if cache and c.share else None
    if hit:
        rc, text, who = hit
        ctx.log(f"reusing the console text of the same driver command run for {who}")
    else:
        rc, text = run_steps(ctx, c, subst)
        if cache is not None:
            cache.put(key, rc, text, c.id)
    ctx.log(text[-20000:])
    v, ev = judge(c, f"lab_gfx={hw.get('gfx', '')}\n" + text, rc)
    return to_verdict(c, v, ev)


def run_steps(ctx: CaseContext, c: LabCase, subst: dict) -> tuple[int, str]:
    """The case's driver, then each ``then`` step while the previous one exited 0, then every ``always`` step (state
    the driver may have left behind when it was stopped); their console texts joined."""
    env = dict(x.split("=", 1) for x in (substitute(e, subst) for e in c.env))
    env["PYTHONPATH"] = subst["D"]
    if risky_allowed(c.id):
        # also enables the configurations a non-risky case skips unless allowed (thread-trace options that can reset
        # the node)
        env["PROFILER_TEST_ALLOW_RISKY"] = "1"
    rc, text = 0, ""
    for i, (driver, args) in enumerate(((c.driver, c.args), *c.then)):
        if rc != 0:
            break
        argv = [subst["PY"] if c.torch_driver else ctx.node.python, f"{subst['D']}/{driver}"]
        argv += [substitute(a, subst) for a in args]
        rr = ctx.run(
            argv, cwd=ctx.work, timeout=c.timeout, env=env, label=f"{c.sid}_{i}", kfd_wait=60.0, as_root=c.as_root
        )
        rc, text = rr.rc, text + rr.output
        if rr.timed_out:
            text += f"\nLAB_INFRA_ERROR driver_timed_out_after_{c.timeout:.0f}s\n"
    for i, (driver, args) in enumerate(c.always):
        argv = [ctx.node.python, f"{subst['D']}/{driver}", *(substitute(a, subst) for a in args)]
        rr = ctx.run(argv, cwd=ctx.work, timeout=300, env=env, label=f"{c.sid}_always_{i}", kfd_wait=0.0)
        text += rr.output
    facts = ctx.facts()
    if c.root and int(facts.get("euid", -1)) != 0:
        # root-run tools leave root-owned output in the work directory; give it back so the cleanup can remove it
        owner = f"{int(facts.get('euid', 0))}:{int(facts.get('gid', 0))}"
        ctx.run(["chown", "-R", owner, ctx.work], cwd=ctx.work, timeout=300, kfd_wait=0.0, as_root=True, label="chown")
    return rc, text

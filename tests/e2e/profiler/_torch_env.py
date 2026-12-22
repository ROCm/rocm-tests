# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch preconditions of every profiler case that runs PyTorch (cached per session): the modules import, torch is a
ROCm build that sees a GPU, and torch runs on the HIP of the profiler under test.

Outcomes, one rule for the area and every sub-area:

  a module the case needs is not installed (a node tool)                     BLOCKED
  torch is not a ROCm build                                                  UNSUPPORTED (TEST PLATFORM)
  an import raises (not a missing module), the probe crashes, or a ROCm       INFRA_ERROR (the environment is broken)
  torch sees no GPU
  torch's HIP and the --rock-dir HIP differ, or neither can be compared       UNSUPPORTED, with both versions or why

Stack check: torch's HIP version (``torch.version.hip``, major.minor.patch) must equal ``<rock-dir>/bin/hipconfig
--version`` in every component both print, the build id too when both have a non-zero one. When hipconfig cannot be
read, the libamdhip64 the torch process mapped (``/proc/self/maps``) must lie under --rock-dir. rocprofv3 and
rocprofiler-sdk must belong to the ROCm the application runs on: a PyTorch wheel that brings its own ROCm runtime runs
on that runtime, so a --rock-dir of another build cannot profile it. How the check was decided is in
``TorchPre.stack``. Cases that run a probe of their own (``probe``) judge its output with ``stack_mismatch``, the same
stack rule.
"""

from __future__ import annotations

from dataclasses import dataclass
import posixpath
import re

from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext

PROBE = r"""
import importlib, sys
for m in sys.argv[1:]:
    try:
        importlib.import_module(m)
    except ModuleNotFoundError as e:
        print("PROBE_MISSING", m, (e.name or m).replace(" ", "_"), flush=True)
        sys.exit(3)
    except BaseException as e:
        print("PROBE_IMPORT_ERROR", m, type(e).__name__, str(e).replace("\n", " ")[:200], flush=True)
        sys.exit(4)
import torch
print("TORCH_HIP", torch.version.hip, "TORCH", torch.__version__, flush=True)
if torch.version.hip:
    print("TORCH_GPU", "yes" if torch.cuda.is_available() else "no", flush=True)
    if torch.cuda.is_available():
        torch.ones(1, device="cuda")
    with open("/proc/self/maps") as fh:
        libs = sorted({ln.split()[-1] for ln in fh if "libamdhip64" in ln and "/" in ln})
    for p in libs:
        print("TORCH_LIB", p, flush=True)
"""
# appended to a case's own probe code: the lines classify() and stack_mismatch() read
VERSION_PRINT = (
    "; import torch as _t; print('TORCH_HIP', _t.version.hip, 'TORCH', _t.__version__, flush=True)"
    "; _m = open('/proc/self/maps').read() if _t.version.hip else ''"
    "; [print('TORCH_LIB', _p, flush=True) for _p in sorted({_l.split()[-1] for _l in _m.splitlines()"
    " if 'libamdhip64' in _l and '/' in _l})]"
)
VERSION = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?(?:[-.+]([0-9A-Za-z]+))?")


@dataclass(frozen=True)
class TorchPre:
    """status '' (the case can run), UNSUPPORTED or INFRA_ERROR; reason; stack: how the stack check was decided."""

    status: str
    reason: str = ""
    stack: str = ""

    def verdict(self) -> Verdict | None:
        if not self.status:
            return None
        return Verdict(self.status, reason=self.reason, evidence={"stack_check": self.stack} if self.stack else {})


_SEEN: dict[tuple, TorchPre] = {}
_HIPCONFIG: dict[tuple, str] = {}


def parse_version(text: str) -> tuple[list[str], str] | None:
    """([major, minor, patch...], build id or '') of a HIP version string, None when it is not one."""
    m = VERSION.match(text.strip())
    if not m:
        return None
    nums = [x for x in m.groups()[:3] if x is not None]
    build = m.group(4) or ""
    return nums, "" if set(build) <= {"0"} else build


def compare_versions(torch_hip: str, rock_hip: str) -> str:
    """'' when the two HIP versions agree in every component both have, else why not."""
    a, b = parse_version(torch_hip), parse_version(rock_hip)
    if a is None or b is None:
        return f"cannot compare HIP versions {torch_hip!r} and {rock_hip!r}"
    n = min(len(a[0]), len(b[0]))
    if a[0][:n] != b[0][:n]:
        return f"PyTorch runs HIP {torch_hip}, the profiler under test (--rock-dir) belongs to HIP {rock_hip}"
    if a[1] and b[1] and a[1] != b[1]:
        return (
            f"PyTorch runs HIP build {torch_hip}, the profiler under test (--rock-dir) belongs to HIP build {rock_hip}"
        )
    return ""


def stack_check(hip: str, ver: str, probe_out: str, hipconfig_out: str, rock_dir: str) -> TorchPre:
    """The stack part of classify(): torch HIP vs the --rock-dir hipconfig version, else the mapped libamdhip64."""
    lines = [x for x in hipconfig_out.strip().splitlines() if x.strip() and not x.startswith("PROFILER_NODE_RESULT")]
    rock_hip = lines[-1].strip() if lines and parse_version(lines[-1]) else ""
    libs = re.findall(r"^TORCH_LIB (\S+)", probe_out, re.M)
    root = posixpath.normpath(rock_dir) + "/"
    under = [p for p in libs if posixpath.normpath(p).startswith(root)]
    if rock_hip:
        why = compare_versions(hip, rock_hip)
        if why:
            return TorchPre(
                UNSUPPORTED, f"{why} (torch {ver}); a profiler must match the application's ROCm", "mismatch"
            )
        where = "libamdhip64 under --rock-dir" if under else f"libamdhip64 {libs[0] if libs else 'not mapped'}"
        return TorchPre("", stack=f"match(torch HIP {hip}, --rock-dir hipconfig {rock_hip}; {where})")
    if under:
        return TorchPre("", stack=f"match(hipconfig not readable; torch maps {under[0]} under --rock-dir)")
    why = (
        f"stack check unverified: {rock_dir}/bin/hipconfig --version gave no version and torch maps "
        f"{libs[0] if libs else 'no libamdhip64'} (not under --rock-dir)"
    )
    return TorchPre(UNSUPPORTED, why, "unverified")


def classify(rc: int, probe_out: str, hipconfig_out: str, rock_dir: str, interp: str) -> TorchPre:
    """The precondition from the probe's output and the --rock-dir hipconfig output (pure; see the module docstring)."""
    m = re.search(r"^PROBE_MISSING (\S+) (\S+)", probe_out, re.M)
    if m:
        return TorchPre(BLOCKED, f"Python module {m.group(2)} (needed for {m.group(1)}) is not installed in {interp}")
    m = re.search(r"^PROBE_IMPORT_ERROR (\S+) (.*)$", probe_out, re.M)
    if m:
        return TorchPre(INFRA_ERROR, f"import {m.group(1)} fails in {interp}: {m.group(2)[:200]}")
    t = re.search(r"^TORCH_HIP (\S+) TORCH (\S+)", probe_out, re.M)
    if rc != 0 or not t:
        last = probe_out.strip().splitlines()[-1][:200] if probe_out.strip() else f"exit {rc}"
        return TorchPre(INFRA_ERROR, f"the PyTorch probe failed in {interp} (rc {rc}): {last}")
    hip, ver = t.group(1), t.group(2)
    if hip == "None":
        return TorchPre(UNSUPPORTED, f"torch {ver} in {interp} is not a ROCm build")
    if re.search(r"^TORCH_GPU no", probe_out, re.M):
        return TorchPre(INFRA_ERROR, f"the ROCm PyTorch (torch {ver}, HIP {hip}) in {interp} sees no GPU")
    return stack_check(hip, ver, probe_out, hipconfig_out, rock_dir)


def hipconfig_version(ctx: CaseContext) -> str:
    """Output of ``<rock-dir>/bin/hipconfig --version`` ('' when it fails or is not installed; then the stack check
    uses the mapped libamdhip64), cached per node and --rock-dir."""
    key = (ctx.facts().get("hostname"), ctx.node.rock_dir)
    if key not in _HIPCONFIG:
        hc_path = posixpath.join(ctx.node.rock_dir, "bin", "hipconfig")
        if ctx.run(["test", "-x", hc_path], cwd=ctx.work, timeout=60, no_core=False, label="hipconfig_exists").rc:
            # a missing hipconfig is not a failed command of the case: the mapped-libamdhip64 fallback decides
            _HIPCONFIG[key] = ""
            return ""
        hc = ctx.run(
            [hc_path, "--version"],
            cwd=ctx.work,
            timeout=120,
            no_core=False,
            label="hipconfig",
        )
        _HIPCONFIG[key] = hc.output if hc.rc == 0 else ""
    return _HIPCONFIG[key]


def check(ctx: CaseContext, modules: tuple[str, ...] = ("torch",)) -> TorchPre:
    """The precondition of a case that needs *modules* (torch is always probed), cached per node, GPU set, interpreter
    and modules."""
    facts = ctx.facts()
    key = (facts.get("hostname"), facts.get("rocr_visible_devices"), ctx.torch_python, ctx.node.rock_dir, modules)
    if key not in _SEEN:
        mods = [m for m in modules if m != "torch"]
        rr = ctx.run(
            [ctx.torch_python, "-c", PROBE, "torch", *mods],
            cwd=ctx.work,
            timeout=300,
            no_core=False,
            stderr_after=True,
            label="probe",
        )
        _SEEN[key] = classify(rr.rc, rr.output, hipconfig_version(ctx), ctx.node.rock_dir, ctx.torch_python)
        ctx.log(f"PyTorch precondition: {_SEEN[key]}")
    return _SEEN[key]


def torch_precondition(
    ctx: CaseContext, modules: tuple[str, ...] = ("torch",), extra: str = "", what: str = ""
) -> Verdict | None:
    """None when the case can run, else its verdict (BLOCKED, UNSUPPORTED or INFRA_ERROR, see the module docstring).
    *extra* (Python code the case needs at import time, e.g. a name of a recent PyTorch) must run too: an ImportError,
    ModuleNotFoundError or AttributeError (the module or name is not in the installed version) is UNSUPPORTED, any
    other failure INFRA_ERROR."""
    v = check(ctx, tuple(modules) or ("torch",)).verdict()
    if v is not None or not extra:
        return v
    rr = ctx.run([ctx.torch_python, "-c", extra], cwd=ctx.work, timeout=600, no_core=False, label="import_probe")
    if rr.rc == 0:
        return None
    return extra_failure(rr.rc, rr.output, what or extra, str(ctx.torch_python))


def extra_failure(rc: int, output: str, what: str, interp: str) -> Verdict:
    """The verdict of import-time code that failed (see torch_precondition)."""
    last = output.strip().splitlines()[-1][:200] if output.strip() else f"exit {rc}"
    if re.search(r"\b(ModuleNotFoundError|ImportError|AttributeError)\b", output):
        return Verdict(UNSUPPORTED, reason=f"{what} not available in {interp}: {last}")
    return Verdict(INFRA_ERROR, reason=f"{what} fails in {interp}: {last}")


def stack_note(ctx: CaseContext, modules: tuple[str, ...] = ("torch",)) -> str:
    """How the stack check was decided for a case that passed its precondition (for the evidence)."""
    return check(ctx, tuple(modules) or ("torch",)).stack


def probe(ctx: CaseContext, code: str) -> tuple[int, str]:
    """Run a case's own import probe in the PyTorch environment; its output also has the lines stack_mismatch reads
    (torch's HIP version and the libamdhip64 it mapped)."""
    rr = ctx.run(
        [ctx.torch_python, "-c", code + VERSION_PRINT],
        cwd=ctx.work,
        timeout=300,
        no_core=False,
        stderr_after=True,
        label="probe",
    )
    return rr.rc, rr.output


def stack_mismatch(ctx: CaseContext, probe_output: str) -> str:
    """'' when the PyTorch of a probe's output runs on the HIP of --rock-dir (stack_check: every version component both
    print, the build id, else the mapped libamdhip64), else why the profiler of --rock-dir cannot profile it (also when
    the check cannot be made: 'stack check unverified: ...')."""
    t = re.search(r"^TORCH_HIP (\S+) TORCH (\S+)", probe_output, re.M)
    if not t:
        return "stack check unverified: the probe printed no torch HIP version"
    if t.group(1) == "None":
        return f"torch {t.group(2)} is not a ROCm build"
    return stack_check(t.group(1), t.group(2), probe_output, hipconfig_version(ctx), ctx.node.rock_dir).reason

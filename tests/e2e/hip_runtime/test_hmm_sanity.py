# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hmm_sanity.py -- rocminfo and hipInfo report the reserved GPU's XNACK mode.

With ``HSA_XNACK`` unset the GPU's target ID must end in ``xnack-``; with ``HSA_XNACK=1`` it must
end in ``xnack+``. rocminfo is checked on its ISA ``Name:`` lines and hipInfo on ``gcnArchName:``.
Each tool needs at least one matching line per GPU agent that rocminfo lists, and any ``FAIL`` or
``ABORT`` line fails. ``hw.gpu`` reserves one GPU, so only that GPU is checked.

Validates:
    1. rocminfo and hipInfo report ``xnack-`` with ``HSA_XNACK`` unset.
    2. rocminfo and hipInfo report ``xnack+`` with ``HSA_XNACK=1``.

Platform: gfx906, gfx908, gfx90a, gfx942 and gfx950; other GPUs skip. The arch comes from
``--gpu-arch``, else from rocminfo. Only gfx90a, gfx942 and gfx950 switch XNACK per process. MI50
(gfx906) and MI100 (gfx908) keep their boot-time XNACK mode, so their ``HSA_XNACK=1`` cases skip.
The ``xnack-off`` cases skip on an APU (MI300A) and on a host booted with ``amdgpu.noretry=0``,
where XNACK is on without ``HSA_XNACK``.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu, layer.runtime, ci.comprehensive, e2e.stack, os.linux

Explicit markers:
    runtime.fast
"""

from __future__ import annotations

import re
import shlex

import pytest

_CASES = [
    pytest.param("rocminfo", False, id="rocminfo-xnack-off"),
    pytest.param("rocminfo", True, id="rocminfo-xnack-on"),
    pytest.param("hipinfo", False, id="hipinfo-xnack-off"),
    pytest.param("hipinfo", True, id="hipinfo-xnack-on"),
]

# Target-ID patterns, keyed by (tool, HSA_XNACK=1).
_TARGET_RE = {
    ("rocminfo", False): re.compile(r"Name:\s*.+:xnack-"),
    ("rocminfo", True): re.compile(r"Name:\s*.+:xnack\+"),
    ("hipinfo", False): re.compile(r"gcnArchName:\s*.+:xnack-"),
    ("hipinfo", True): re.compile(r"gcnArchName:\s*.+:xnack\+"),
}
_GPU_AGENT_RE = re.compile(r"Device Type:\s*GPU")
_GPU_NAME_RE = re.compile(r"Name:\s*(gfx[0-9a-f]+)")
# Instinct targets from MI50 (gfx906) on; their target IDs carry the XNACK mode.
_SUPPORTED_ARCHS = frozenset({"gfx906", "gfx908", "gfx90a", "gfx942", "gfx950"})
# amdgpu switches XNACK per process only on these; gfx906 and gfx908 keep the boot-time mode.
_XNACK_PER_PROCESS_ARCHS = frozenset({"gfx90a", "gfx942", "gfx950"})
_APU_RE = re.compile(r"Memory Properties:\s*APU")


def _xnack_on_by_default(target_executor, rocminfo_out: str) -> str | None:
    """Why XNACK is on with ``HSA_XNACK`` unset on this node, or ``None``."""
    if _APU_RE.search(rocminfo_out):
        return "the GPU is an APU"
    noretry = target_executor.run("cat /sys/module/amdgpu/parameters/noretry", timeout=30.0)
    if noretry.ok and (noretry.stdout or "").strip() == "0":
        return "amdgpu runs with noretry=0"
    return None


@pytest.mark.runtime.fast
@pytest.mark.parametrize(("tool", "xnack"), _CASES)
def test_hmm_sanity(
    target_executor,
    ld_path: dict,
    rock_dir: str,
    gpu_arch: str | None,
    hip_info_binary: str,
    tool: str,
    xnack: bool,
) -> None:
    """The reserved GPU reports the requested XNACK mode in rocminfo or hipInfo."""
    library_path = f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}"
    rocminfo = f"{rock_dir}/bin/rocminfo"
    agents = target_executor.run(shlex.join(["env", library_path, rocminfo]), timeout=120.0)
    assert agents.ok, f"rocminfo failed (exit={agents.exit_code}):\n{(agents.stderr or agents.stdout or '')[-2000:]}"
    gpus = len(_GPU_AGENT_RE.findall(agents.stdout or ""))
    assert gpus > 0, f"rocminfo lists no GPU agent:\n{(agents.stdout or '')[-2000:]}"
    named = _GPU_NAME_RE.search(agents.stdout or "")
    assert named, f"rocminfo lists no GPU agent with a gfx name:\n{(agents.stdout or '')[-2000:]}"

    arch = (gpu_arch or named.group(1)).split(":", 1)[0]
    if arch not in _SUPPORTED_ARCHS:
        pytest.skip(f"{arch} is not one of the supported targets ({', '.join(sorted(_SUPPORTED_ARCHS))})")
    if xnack and arch not in _XNACK_PER_PROCESS_ARCHS:
        pytest.skip(f"{arch} keeps its boot-time XNACK mode, so HSA_XNACK=1 cannot switch it")
    on_by_default = None if xnack else _xnack_on_by_default(target_executor, agents.stdout or "")
    if on_by_default:
        pytest.skip(f"{on_by_default}, so XNACK is on with HSA_XNACK unset")

    binary = rocminfo if tool == "rocminfo" else hip_info_binary
    xnack_env = ["HSA_XNACK=1"] if xnack else ["-u", "HSA_XNACK"]
    result = target_executor.run(shlex.join(["env", *xnack_env, library_path, binary]), timeout=120.0)
    output = (result.stdout or "") + (result.stderr or "")
    assert result.ok, f"{tool} failed (exit={result.exit_code}):\n{output[-2000:]}"

    found = len(_TARGET_RE[(tool, xnack)].findall(result.stdout or ""))
    mode = "xnack+" if xnack else "xnack-"
    xnack_lines = "\n".join(line for line in output.splitlines() if "xnack" in line)
    assert found >= gpus, (
        f"{tool} {'with' if xnack else 'without'} HSA_XNACK=1 reports {found} {mode} target(s) "
        f"for {gpus} GPU agent(s):\n{xnack_lines[:2000]}"
    )
    bad = [line for line in output.splitlines() if "FAIL" in line or "ABORT" in line]
    assert not bad, f"{tool} printed FAIL/ABORT:\n" + "\n".join(bad[:20])

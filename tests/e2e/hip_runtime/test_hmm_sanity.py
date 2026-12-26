# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hmm_sanity.py -- rocminfo and hipInfo report every GPU's XNACK mode.

With ``HSA_XNACK`` unset the GPUs' target IDs must end in ``xnack-``; with ``HSA_XNACK=1`` they must
end in ``xnack+``. rocminfo is checked on its ISA ``Name:`` lines and hipInfo on ``gcnArchName:``.
Each tool needs at least one matching line per GPU agent that rocminfo lists, and any ``FAIL`` or
``ABORT`` line fails. ``gpu_count("all")`` reserves every GPU on the node, so all of them are checked.

Validates:
    1. rocminfo and hipInfo report ``xnack-`` with ``HSA_XNACK`` unset.
    2. rocminfo and hipInfo report ``xnack+`` with ``HSA_XNACK=1``.

Platform: MI200 through MI355 (gfx90a, gfx94x, gfx95x) other than APUs (MI300A); other GPUs skip.
The arch comes from ``--gpu-arch``, else from rocminfo.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    hw.multi_gpu, gpu_count("all"), runtime.fast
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
_SUPPORTED_ARCH_PREFIXES = ("gfx90a", "gfx94", "gfx95")
_APU_RE = re.compile(r"Memory Properties:\s*APU")


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("all")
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
    """Every GPU on the node reports the requested XNACK mode in rocminfo or hipInfo."""
    library_path = f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}"
    rocminfo = f"{rock_dir}/bin/rocminfo"
    agents = target_executor.run(shlex.join(["env", library_path, rocminfo]), timeout=120.0)
    assert agents.ok, f"rocminfo failed (exit={agents.exit_code}):\n{(agents.stderr or agents.stdout or '')[-2000:]}"
    gpus = len(_GPU_AGENT_RE.findall(agents.stdout or ""))
    assert gpus > 0, f"rocminfo lists no GPU agent:\n{(agents.stdout or '')[-2000:]}"
    named = _GPU_NAME_RE.search(agents.stdout or "")
    assert named, f"rocminfo lists no GPU agent with a gfx name:\n{(agents.stdout or '')[-2000:]}"

    arch = (gpu_arch or named.group(1)).split(":", 1)[0]
    if not arch.startswith(_SUPPORTED_ARCH_PREFIXES):
        pytest.skip(f"{arch} is not an MI200 to MI355 target (gfx90a, gfx94x, gfx95x)")
    if _APU_RE.search(agents.stdout or ""):
        pytest.skip("the GPU is an APU (MI300A)")

    binary = rocminfo if tool == "rocminfo" else hip_info_binary
    xnack_env = ["HSA_XNACK=1"] if xnack else []
    result = target_executor.run(shlex.join(["env", *xnack_env, library_path, binary]), timeout=120.0)
    output = (result.stdout or "") + (result.stderr or "")

    found = len(_TARGET_RE[(tool, xnack)].findall(output))
    mode = "xnack+" if xnack else "xnack-"
    xnack_lines = "\n".join(line for line in output.splitlines() if "xnack" in line)
    assert found >= gpus, (
        f"{tool} {'with' if xnack else 'without'} HSA_XNACK=1 reports {found} {mode} target(s) "
        f"for {gpus} GPU agent(s) (exit={result.exit_code}):\n{xnack_lines[:2000]}"
    )
    bad = [line for line in output.splitlines() if "FAIL" in line or "ABORT" in line]
    assert not bad, f"{tool} printed FAIL/ABORT:\n" + "\n".join(bad[:20])

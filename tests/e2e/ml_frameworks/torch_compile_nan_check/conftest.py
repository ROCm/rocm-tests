# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.compile NaN check area fixtures.

``nan_check_script`` stages the workload on the execution node. ``nan_check_python`` returns the provisioned
PyTorch interpreter once transformers and einops are installed into it under a constraint that pins the
installed torch, and once torch sees a GPU and Triton has what it needs to build kernels for torch.compile.
"""

from __future__ import annotations

import json
import pathlib
import shlex

import pytest

# The workload matches pytest's *_test.py pattern but imports torch, which only exists on the execution node.
collect_ignore = ["src/torch_compile_nan_test.py"]

_SRC_DIR = pathlib.Path(__file__).parent / "src"
_SCRIPT = "torch_compile_nan_test.py"
_DEPENDENCIES = ("transformers", "einops")
_PROBE_TIMEOUT_S = 300.0
_INSTALL_TIMEOUT_S = 900.0

# Triton builds its kernel launchers with $CC (else gcc, else clang) against the interpreter's Python.h.
_TORCH_PROBE = """\
import json, os, shutil, sysconfig
import torch
scheme = (getattr(sysconfig, "get_default_scheme", None) or sysconfig._get_default_scheme)()
include = sysconfig.get_paths(scheme="posix_prefix" if scheme == "posix_local" else scheme)["include"]
cc = os.environ.get("CC")
print(json.dumps({
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "cuda": torch.cuda.is_available(),
    "count": torch.cuda.device_count(),
    "cc": shutil.which(cc) if cc else (shutil.which("gcc") or shutil.which("clang")),
    "python_h": os.path.join(include, "Python.h"),
    "python_h_found": os.path.isfile(os.path.join(include, "Python.h")),
}))
"""

# transformers imports lazily, so only the Auto classes load the modeling code the workload imports.
_DEPS_PROBE = """\
import json
import einops, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "einops": einops.__version__}))
"""


def _probe(target_executor, command: str, what: str) -> dict:
    """Run a probe that prints one JSON line; fail setup when it errors or prints none."""
    result = target_executor.run(command, timeout=_PROBE_TIMEOUT_S)
    if result.ok:
        for line in reversed(result.stdout.splitlines()):
            if line.startswith("{"):
                try:
                    return dict(json.loads(line))
                except json.JSONDecodeError:
                    continue
    pytest.fail(
        f"{what} failed on the execution node (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-2000:]}"
    )


@pytest.fixture
def nan_check_script(target_executor) -> str:
    """Return the workload path on the execution node, staging ``src/`` over SFTP for remote nodes."""
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return f"{executor.upload_tree(str(_SRC_DIR))}/{_SCRIPT}"
    return str(_SRC_DIR / _SCRIPT)


@pytest.fixture
def nan_check_python(require_torch, torch_python: str, target_executor, ld_path: dict) -> str:
    """Return the provisioned interpreter with the workload's prerequisites in place.

    Fails setup when torch does not import or sees no GPU (the workload would fall back to CPU), when the C
    compiler or ``Python.h`` that Triton needs is missing, or when installing transformers and einops fails,
    leaves them unimportable, or changes the installed torch.
    """
    python = shlex.quote(torch_python)
    run_python = f"env LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])} {python}"

    torch_info = _probe(target_executor, f"{run_python} -c {shlex.quote(_TORCH_PROBE)}", "Importing torch")
    if not torch_info.get("cuda") or int(torch_info.get("count") or 0) < 1:
        pytest.fail(f"torch sees no GPU, so the workload would run on CPU: {torch_info}")
    if not torch_info.get("cc"):
        pytest.fail(f"No C compiler for Triton on the execution node (looked for $CC, gcc, clang): {torch_info}")
    if not torch_info.get("python_h_found"):
        pytest.fail(f"Triton needs {torch_info.get('python_h')} for {torch_python}, and it is missing: {torch_info}")

    pin = f"torch=={torch_info['torch']}"
    install = target_executor.run(
        f"c=$(mktemp) && trap 'rm -f \"$c\"' EXIT && printf '%s\\n' {shlex.quote(pin)} > \"$c\" && "
        f"{python} -m pip install --constraint \"$c\" {' '.join(_DEPENDENCIES)}",
        timeout=_INSTALL_TIMEOUT_S,
    )
    if not install.ok:
        pytest.fail(
            f"Installing {', '.join(_DEPENDENCIES)} with {pin} pinned failed (exit={install.exit_code}):\n"
            f"stdout: {install.stdout[-3000:]}\nstderr: {install.stderr[-3000:]}"
        )

    deps = _probe(target_executor, f"{run_python} -c {shlex.quote(_DEPS_PROBE)}", "Importing transformers and einops")
    if deps.get("torch") != torch_info["torch"]:
        pytest.fail(f"Installing {', '.join(_DEPENDENCIES)} replaced torch {torch_info['torch']}: {deps}")
    return torch_python

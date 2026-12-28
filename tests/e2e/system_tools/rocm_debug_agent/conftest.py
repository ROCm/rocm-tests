# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Runner resolution and run for tests/e2e/system_tools/rocm_debug_agent/.

``debug_agent_output`` runs the resolved runner and returns
``(runner, output, exit_code)``.
It skips on WSL: the KFD debug/trap interface is not available there.

``debug_agent_runner`` returns the ``run-test.py`` invocation:

1. Wheel install (``rock_dir`` is inside, or has a ``.venv`` with, a venv that
   provides ``rocm-sdk``) -- sparse-clone rocm-systems
   ``projects/rocr-debug-agent/test``, build it with cmake for the last
   ``rocm_agent_enumerator`` entry other than ``gfx000``, and run
   ``run-test.py`` with core dumps off.
   An unresolved SDK path or GPU arch is a setup error.
2. ``rock_dir/tests/rocm-debug-agent`` -- packaged tests, run in place.
3. Otherwise ``rock_dir/src/rocm-debug-agent-test/run-test.py`` with
   ``rock_dir/bin``. A missing script fails the run.

Cases 2 and 3 run with ``TMPDIR`` set to a new temp directory.

The wheel build clones rocm-systems at ``ROCM_TEST_ROCM_SYSTEMS_REF`` (a
branch or commit), else at the wheel's TheRock manifest ``pin_sha``, else at
``develop``.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shlex

import pytest

PASS_MARKER = "rocm-debug-agent test Pass!"
OVERALL_PASS_MARKER = "OVERALL: PASS"
SETUP_ERROR_MARKER = "SETUP_ERROR:"
_RUN_TIMEOUT = 1800.0
_ROCM_SYSTEMS_URL = "https://github.com/ROCm/rocm-systems"
_ROCM_SYSTEMS_REF = os.environ.get("ROCM_TEST_ROCM_SYSTEMS_REF", "")

# Build steps are not checked one by one: a failed step leaves no pass marker.
# An unresolved SDK path or GPU arch prints SETUP_ERROR_MARKER (a setup error).
_WHEEL_SCRIPT = r"""
set -u
venv_bin="$VENV/bin"
rocm_path=$("$venv_bin/rocm-sdk" path --root 2>/dev/null | tail -n 1)
rocm_bin=$("$venv_bin/rocm-sdk" path --bin 2>/dev/null | tail -n 1)
if [ -z "$rocm_path" ] || [ -z "$rocm_bin" ]; then
  echo "SETUP_ERROR: Failed to resolve ROCM_PATH/bin via rocm-sdk path from wheel venv $VENV"
  exit 2
fi
export ROCM_PATH="$rocm_path"
export PATH="$rocm_bin:$venv_bin:$PATH"
export LD_LIBRARY_PATH="$rocm_path/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
gpu=$(rocm_agent_enumerator 2>/dev/null | grep -v '^gfx000$' | tail -n 1)
if [ -z "$gpu" ]; then
  echo "SETUP_ERROR: Failed to detect GPU arch from rocm_agent_enumerator"
  exit 2
fi
if [ -z "$REF" ]; then
  REF=$(python3 -c '
import json, sys
try:
    data = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit()
for sm in data.get("submodules", []):
    if "rocm-systems" in sm.get("submodule_name", "") + sm.get("submodule_url", "") and sm.get("pin_sha"):
        print(sm["pin_sha"])
        break
' "$rocm_path/share/therock/therock_manifest.json")
  REF=${REF:-develop}
fi
echo "rocm-systems ref: $REF"
work=$(mktemp -d /tmp/rocm_debug_agent_whl.XXXXXX)
trap 'rm -rf "$work"' EXIT
repo="$work/rocm-systems"
git init -q "$repo"
git -C "$repo" remote add origin "$URL"
git -C "$repo" sparse-checkout set projects/rocr-debug-agent/test
git -C "$repo" fetch -q --depth 1 --filter=blob:none origin "$REF"
git -C "$repo" checkout -q FETCH_HEAD
src="$repo/projects/rocr-debug-agent/test"
build="$work/build"
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=ON \
  -DCMAKE_HIP_COMPILER="$rocm_path/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES="$gpu" \
  -DCMAKE_PREFIX_PATH="$rocm_path" -Dhip_DIR="$rocm_path/lib/cmake/hip"
cmake --build "$build" -j"$(nproc)"
cp "$src/run-test.py" "$build/"
cd "$build" && bash -c 'ulimit -c 0 && python3 run-test.py .'
"""

_VENV_PROBE = r"""
is_venv() { [ -f "$1/pyvenv.cfg" ] && [ -x "$1/bin/rocm-sdk" ]; }
if is_venv "$ROCK/.venv"; then echo "$ROCK/.venv"; exit 0; fi
p="$ROCK"
while :; do
  if is_venv "$p"; then echo "$p"; exit 0; fi
  [ "$p" = / ] && exit 0
  p=$(dirname "$p")
done
"""

# run-test.py falls back to $TMPDIR/run-test.log when its directory is read-only;
# a /tmp/run-test.log owned by another user would stop it before any subtest.
_TMPDIR_PREFIX = "tmp=$(mktemp -d /tmp/rocm_debug_agent.XXXXXX) || exit 2; trap 'rm -rf \"$tmp\"' EXIT; "


@dataclasses.dataclass(frozen=True)
class DebugAgentRunner:
    """One ``run-test.py`` invocation and the markers that count as a pass."""

    cwd: str
    script: str
    arg: str
    pass_markers: tuple[str, ...]
    wheel_venv: str = ""

    def command(self) -> str:
        if self.wheel_venv:
            env = shlex.join(["env", f"VENV={self.wheel_venv}", f"URL={_ROCM_SYSTEMS_URL}", f"REF={_ROCM_SYSTEMS_REF}"])
            return f"{env} bash -c {shlex.quote(_WHEEL_SCRIPT)}"
        run = f'cd {shlex.quote(self.cwd)} && TMPDIR="$tmp" python3 {shlex.quote(self.script)} {shlex.quote(self.arg)}'
        return f"bash -c {shlex.quote(_TMPDIR_PREFIX + run)}"

    def setup_failed(self, output: str) -> bool:
        """True when the wheel build could not resolve the SDK path or GPU arch."""
        return bool(self.wheel_venv) and SETUP_ERROR_MARKER in output


def _exists(path: str, cmake_executor) -> bool:
    if cmake_executor is not None:
        return cmake_executor.run(f"test -f {shlex.quote(path)}", timeout=15.0).ok
    return os.path.isfile(path)


def _wheel_venv(root: str, cmake_executor) -> str:
    """Venv root providing ``rocm-sdk`` for a wheel install, or "" for other installs."""
    if cmake_executor is not None:
        result = cmake_executor.run(f"env ROCK={shlex.quote(root)} bash -c {shlex.quote(_VENV_PROBE)}", timeout=15.0)
        return (result.stdout or "").strip()
    path = pathlib.Path(root)
    for candidate in (path / ".venv", path, *path.parents):
        if (candidate / "pyvenv.cfg").is_file() and os.access(candidate / "bin" / "rocm-sdk", os.X_OK):
            return str(candidate)
    return ""


@pytest.fixture(scope="session")
def debug_agent_runner(rock_dir: str, cmake_executor):
    """Return a callable that resolves the runner when the test calls it."""
    if not rock_dir:
        pytest.fail("rock_dir is empty -- pass --rock-dir or set ROCK_DIR to the ROCm install path.")
    root = rock_dir.rstrip("/")

    def _resolve() -> DebugAgentRunner:
        venv = _wheel_venv(root, cmake_executor)
        if venv:
            return DebugAgentRunner("", "run-test.py", ".", (PASS_MARKER, OVERALL_PASS_MARKER), wheel_venv=venv)
        packaged = f"{root}/tests/rocm-debug-agent"
        if _exists(f"{packaged}/run-test.py", cmake_executor):
            return DebugAgentRunner(packaged, "run-test.py", ".", (PASS_MARKER, OVERALL_PASS_MARKER))
        return DebugAgentRunner(root, f"{root}/src/rocm-debug-agent-test/run-test.py", f"{root}/bin", (PASS_MARKER,))

    return _resolve


# WSL: a Microsoft kernel, or the /dev/dxg virtual GPU without /dev/kfd.
# A missing /dev/kfd alone is a driver failure, not WSL.
_WSL_PROBE = "uname -r && if [ -e /dev/dxg ] && [ ! -e /dev/kfd ]; then echo dxg-only; fi"


def _is_wsl(target_executor) -> bool:
    result = target_executor.run(_WSL_PROBE, timeout=15.0)
    if not result.ok:
        detail = (result.stderr or result.stdout or "").strip()
        pytest.fail(f"could not probe the target for WSL ({_WSL_PROBE!r}): {detail}")
    out = (result.stdout or "").lower()
    return "microsoft" in out or "dxg-only" in out


@pytest.fixture
def debug_agent_output(target_executor, debug_agent_runner) -> tuple[DebugAgentRunner, str, int]:
    """Run the resolved runner and return (runner, output, exit_code); wheel setup errors raise here (pytest ERROR)."""
    if _is_wsl(target_executor):
        pytest.skip(
            "GPU debugging is not available on WSL: rocm-debug-agent needs the KFD "
            "debug/trap interface, which the /dev/dxg virtual GPU does not provide"
        )
    runner = debug_agent_runner()
    result = target_executor.run(runner.command(), timeout=_RUN_TIMEOUT)
    text = (result.stdout or "") + (result.stderr or "")
    if runner.setup_failed(text):
        pytest.fail(f"rocm-debug-agent wheel setup failed:\n{text[-2000:]}")
    return runner, text, result.exit_code

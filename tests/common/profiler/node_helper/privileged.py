# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Running commands as root on the GPU node: as root directly, else through passwordless ``sudo -n``.

A command run as root gets only the variables the caller names (``env K=V ... argv``): sudo resets the environment,
and the caller's whole environment (``sudo -E``) would hand LD_PRELOAD, PYTHONPATH and similar settings to a root
process. The program and every path in argv should be absolute; a PATH passed in env is the one the command and its
children search. A node without a ``sudo`` binary, or whose ``sudo -n true`` fails or takes longer than its timeout,
has no root access unless the helper already runs as root.

  root_access() -> "root" | "sudo" | ""      no_root_reason() -> why there is none ('' when there is)
  as_root(argv, env=None) -> argv            raises NoRootAccessError
  run_as_root(argv, env=None, timeout=120)   CompletedProcess; rc 127 when it cannot start, 124 on time-out
  signal_as_root(pids, sig)                  for processes of another user (a command started as root)

Standard library only (staged to the GPU node, Python 3.10 or newer).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import os
import shutil
import signal
import subprocess

SUDO_TIMEOUT_S = 60.0
_state: dict[str, str] = {}


class NoRootAccessError(RuntimeError):
    """Neither root nor passwordless sudo on this node; the message says why."""


def sudo_path() -> str:
    return shutil.which("sudo") or ""


def _probe() -> tuple[str, str]:
    if os.geteuid() == 0:
        return "root", ""
    sudo = sudo_path()
    if not sudo:
        return "", "no sudo binary on PATH and not root"
    try:
        r = subprocess.run([sudo, "-n", "true"], capture_output=True, text=True, timeout=SUDO_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "", f"sudo -n true gave no answer within {SUDO_TIMEOUT_S:.0f} s"
    except OSError as e:
        return "", f"sudo -n true could not run: {e}"
    if r.returncode != 0:
        first = (r.stderr or r.stdout).strip().splitlines()
        return "", f"sudo -n true failed (rc {r.returncode}): {first[0] if first else 'no message'}"
    return "sudo", ""


def root_access() -> str:
    """'root' (euid 0), 'sudo' (passwordless sudo -n works) or '' (neither); probed once per process."""
    if "access" not in _state:
        _state["access"], _state["reason"] = _probe()
    return _state["access"]


def no_root_reason() -> str:
    """Why root_access() is '' (empty when there is root access)."""
    root_access()
    return _state["reason"]


def sudo_n_ok() -> bool:
    """True as root or with passwordless sudo."""
    return bool(root_access())


def _env_words(env: Mapping[str, str] | None) -> list[str]:
    words = []
    for k, v in (env or {}).items():
        if not k or "=" in k:
            raise ValueError(f"not an environment variable name: {k!r}")
        words.append(f"{k}={v}")
    return words


def as_root(argv: Sequence[str], env: Mapping[str, str] | None = None) -> list[str]:
    """argv run as root with exactly the variables of env (as root: ``env K=V argv``; else ``sudo -n env K=V argv``)."""
    access = root_access()
    if not access:
        raise NoRootAccessError(no_root_reason())
    words = _env_words(env)
    cmd = (["env", *words] if words else []) + [str(a) for a in argv]
    return cmd if access == "root" else [sudo_path(), "-n", *(cmd if words else ["--", *cmd])]


def run_as_root(
    argv: Sequence[str], env: Mapping[str, str] | None = None, timeout: float = 120.0, **kw
) -> subprocess.CompletedProcess:
    """Run argv as root and capture its output (text). Without root access, or when it cannot start: rc 127 with the
    reason in stderr; after timeout: rc 124."""
    try:
        cmd = as_root(argv, env)
    except NoRootAccessError as e:
        return subprocess.CompletedProcess(list(argv), 127, "", f"no root access: {e}")
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, **kw)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return subprocess.CompletedProcess(cmd, 124, out, f"no exit within {timeout:.0f} s")
    except OSError as e:
        return subprocess.CompletedProcess(cmd, 127, "", f"{cmd[0]}: {e}")


def signal_as_root(pids: Iterable[int], sig: int = signal.SIGKILL, *, group: bool = False) -> int:
    """Send sig to pids (process groups with group=True) through root access; returns kill's exit status (127 without
    root access)."""
    targets = [f"-{int(p)}" if group else str(int(p)) for p in pids if int(p) > 1]
    if not targets:
        return 0
    return run_as_root(["kill", f"-{int(sig)}", "--", *targets], timeout=60).returncode

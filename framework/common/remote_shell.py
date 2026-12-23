# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
remote_shell.py -- Shell command builders for remote (SSH) nodes, Linux and Windows.

A Linux node runs POSIX commands under bash. A Windows node's OpenSSH default shell is
cmd.exe, whose quoting, chaining and builtins differ. On Windows, hot-path reads use cmd.exe
builtins (cheapest: ~130 ms vs ~235 ms to spawn PowerShell on a measured node); operations
that need reliable quoting or idempotence go through ``powershell -EncodedCommand`` (base64
UTF-16LE), which reaches PowerShell untouched by cmd.exe.

Every builder takes the executor (anything with a ``remote_platform`` attribute; ``"linux"``
when absent) and returns a command string for ``executor.run()``. The POSIX output is
byte-for-byte what the callers used to build inline.

Input that cannot be passed safely through cmd.exe (``"``, ``%``, newlines) raises
``ValueError`` instead of being sent: cmd.exe offers no way to escape them in a command line.
"""

from __future__ import annotations

import base64
import ntpath
import os
import posixpath
import re
import shlex
import subprocess

PLATFORMS = ("linux", "windows")

# cmd.exe: ``"`` toggles quote mode, ``%`` is expanded even inside quotes, a newline ends the command.
_CMD_UNQUOTABLE = re.compile(r'["%\r\n]')
# cmd.exe operators: an argument containing one must be double-quoted.
_CMD_OPERATORS = re.compile(r"[&|<>^()]")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# PowerShell treats the typographic single quotes (U+2018..U+201B) as quote characters too.
_PS_QUOTES = "'" + "".join(map(chr, range(0x2018, 0x201C)))


def is_windows(executor: object) -> bool:
    """Return True when *executor* drives a Windows node."""
    return getattr(executor, "remote_platform", "linux") == "windows"


def join_path(executor: object | None, *parts: str) -> str:
    """Join *parts* in the path flavor of the node that builds and runs (this machine's when *executor* is None).

    Remote paths must never go through the coordinator's ``os.path`` / ``pathlib``: on a Windows coordinator
    ``/opt/rocm`` becomes a drive path, and ``os.path.join`` of two POSIX paths uses a backslash.
    """
    if executor is None:
        return os.path.join(*parts)
    if is_windows(executor):
        return ntpath.join(*parts)
    return posixpath.join(*parts)


# --------------------------------------------------------------------------------------
# PowerShell
# --------------------------------------------------------------------------------------


def ps_quote(value: str) -> str:
    """Return *value* as a PowerShell single-quoted literal (every quote character doubled)."""
    return "'" + "".join(c * 2 if c in _PS_QUOTES else c for c in str(value)) + "'"


def powershell_cmd(script: str, *, strict: bool = False) -> str:
    """Wrap a PowerShell *script* so cmd.exe passes it through untouched.

    Progress output is silenced: with a non-console stdout PowerShell otherwise serialises
    progress records into stderr as ``#< CLIXML`` noise. With *strict*, any error ends the
    script with a non-zero exit code.
    """
    preamble = "$ProgressPreference='SilentlyContinue'; " + ("$ErrorActionPreference='Stop'; " if strict else "")
    encoded = base64.b64encode((preamble + script).encode("utf-16-le")).decode("ascii")
    return f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"


# --------------------------------------------------------------------------------------
# cmd.exe
# --------------------------------------------------------------------------------------


def _check_cmd_safe(value: str) -> str:
    if _CMD_UNQUOTABLE.search(value):
        raise ValueError(f"cannot be passed safely through cmd.exe: {value!r}")
    return value


def _cmd_arg(arg: str) -> str:
    """Quote one argument of an external program (cmake, ...) for a cmd.exe command line."""
    quoted = subprocess.list2cmdline([_check_cmd_safe(arg)])  # quotes whitespace, escapes backslashes
    if _CMD_OPERATORS.search(arg) and not quoted.startswith('"'):
        quoted = f'"{quoted}"'
    return quoted


def _cmd_path(path: str) -> str:
    """Quote *path* for a cmd.exe builtin: backslashes (``/`` starts a switch) inside double quotes."""
    return '"' + _check_cmd_safe(path).replace("/", "\\") + '"'


def cmd_env_prefix(env: dict) -> str:
    """Return ``set "K=V" && ...`` assignments for *env* (empty string for no variables)."""
    parts = []
    for name, value in env.items():
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f"invalid environment variable name: {name!r}")
        parts.append(f'set "{name}={_check_cmd_safe(str(value))}" && ')
    return "".join(parts)


# --------------------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------------------


def join_args(executor: object, args: list[str]) -> str:
    """Join an argument vector into one command line for the node's shell."""
    if is_windows(executor):
        return " ".join(_cmd_arg(str(a)) for a in args)
    return shlex.join(args)


def mkdir_cmd(executor: object, *paths: str) -> str:
    """Create *paths* (and parents); succeed when they already exist."""
    if not paths:
        raise ValueError("mkdir_cmd needs at least one path")
    if is_windows(executor):
        literals = ",".join(ps_quote(p) for p in paths)
        return powershell_cmd(f"New-Item -ItemType Directory -Force -Path {literals} | Out-Null", strict=True)
    return "mkdir -p " + " ".join(shlex.quote(p) for p in paths)


def rmtree_cmd(executor: object, path: str) -> str:
    """Remove *path* recursively; succeed when it is absent, fail when it cannot be removed."""
    if is_windows(executor):
        literal = ps_quote(path)
        return powershell_cmd(
            f"if (Test-Path -LiteralPath {literal}) {{ Remove-Item -LiteralPath {literal} -Recurse -Force }}",
            strict=True,
        )
    return f"rm -rf {shlex.quote(path)}"


def isfile_cmd(executor: object, path: str) -> str:
    """Exit 0 when *path* is an existing file, non-zero otherwise (*path* must be exact: no wildcards)."""
    if is_windows(executor):
        return f"dir /a-d /b {_cmd_path(path)} >nul 2>&1"  # /a-d: files only
    return f"test -f {shlex.quote(path)}"


def cat_cmd(executor: object, path: str) -> str:
    """Print the contents of *path*."""
    if is_windows(executor):
        return f"type {_cmd_path(path)}"
    return f"cat {shlex.quote(path)}"


def write_text_cmd(executor: object, path: str, content: str) -> str:
    """Write *content* to *path* (no trailing newline), replacing any existing file."""
    if is_windows(executor):
        return powershell_cmd(f"[IO.File]::WriteAllText({ps_quote(path)}, {ps_quote(content)})", strict=True)
    return f"printf %s {shlex.quote(content)} > {shlex.quote(path)}"


def cpu_count_cmd(executor: object) -> str:
    """Print the node's logical CPU count."""
    return "echo %NUMBER_OF_PROCESSORS%" if is_windows(executor) else "nproc"


def home_cmd(executor: object) -> str:
    """Print the remote user's home directory."""
    return "echo %USERPROFILE%" if is_windows(executor) else "echo $HOME"

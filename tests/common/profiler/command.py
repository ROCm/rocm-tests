# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shell command builders: environment and working directory as quoted prefixes, rocprofv3 argument lists.

Executors take a command string only (no ``env=``/``cwd=``), so every variable and directory goes into an
``env -u K ... K=V`` / ``cd DIR &&`` prefix with each value quoted by ``shlex.quote``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import re
import shlex

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _check_name(name: str) -> str:
    if not _NAME.match(name):
        raise ValueError(f"not an environment variable name: {name!r}")
    return name


def env_prefix(set_vars: Mapping[str, str] | None = None, unset: Iterable[str] = ()) -> str:
    """``env -u A -u B K=V ...`` (with a trailing space), or "" when there is nothing to set or unset."""
    parts = [f"-u {_check_name(k)}" for k in unset]
    parts += [f"{_check_name(k)}={shlex.quote(str(v))}" for k, v in (set_vars or {}).items()]
    return ("env " + " ".join(parts) + " ") if parts else ""


def cd_prefix(directory: str) -> str:
    """``cd DIR && `` for a command that must start in DIR."""
    return f"cd {shlex.quote(str(directory))} && "


def join(argv: Sequence[str]) -> str:
    """argv as one shell word list, each element quoted."""
    return " ".join(shlex.quote(str(a)) for a in argv)


def rocprofv3_argv(
    rocprofv3: str,
    options: Sequence[str],
    app: Sequence[str],
    *,
    output_dir: str | None = None,
    output_name: str | None = "run",
    output_format: str | None = None,
) -> list[str]:
    """``rocprofv3 OPTIONS [-d DIR] [-o NAME] [--output-format FMT] -- APP...``."""
    argv = [rocprofv3, *options]
    if output_dir is not None:
        argv += ["-d", str(output_dir)]
    if output_name is not None:
        argv += ["-o", output_name]
    if output_format is not None:
        argv += ["--output-format", output_format]
    return [*argv, "--", *app]

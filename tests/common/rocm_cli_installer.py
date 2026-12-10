# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocm_cli_installer.py -- Resolve or auto-install rocm-cli on a test node.

rocm-cli (https://github.com/ROCm/rocm-cli, MIT licensed) is a standalone tool
with its own release cadence; it is not shipped by any ROCm package. Its
official installer downloads a prebuilt binary bundle into ``~/.local/bin`` --
no Rust toolchain (e.g. rustup/cargo) is required to install or run it.

Usage::

    from tests.common.rocm_cli_installer import ensure_rocm_cli

    @pytest.fixture
    def rocm_cli_bin(target_executor) -> str:
        return ensure_rocm_cli(target_executor)

Env vars:
    ROCM_TEST_ROCM_CLI_BIN            -- explicit path to an existing rocm-cli binary.
    ROCM_TEST_ROCM_CLI_AUTO_INSTALL   -- set to "0" to disable auto-install (fail instead).
    ROCM_TEST_ROCM_CLI_CHANNEL        -- e.g. "nightly" to track a non-default release channel.
"""

from __future__ import annotations

import logging
import os
import shlex

import pytest

logger = logging.getLogger("rocm.test")

_INSTALL_SCRIPT_URL = "https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.sh"
_CANDIDATE_DIRS = ("$HOME/.local/bin", "$HOME/.rocm/bin", "/usr/local/bin")
_INSTALL_TIMEOUT_SECS = 120.0
_INSTALL_HINT = f"Install manually with: curl -fsSL {_INSTALL_SCRIPT_URL} | sh"


def _resolve(target_executor) -> str | None:
    """Return the command to invoke rocm-cli, or None if it cannot be found.

    Double quotes (not shlex.quote) are used around candidate paths so that
    "$HOME" is still expanded by the remote/local shell at invocation time.
    """
    override = os.environ.get("ROCM_TEST_ROCM_CLI_BIN", "").strip()
    if override:
        return override if target_executor.run(f'test -x "{override}"', timeout=5.0).ok else None

    which = target_executor.run("command -v rocm", timeout=5.0)
    if which.ok and which.stdout.strip():
        return "rocm"

    for candidate_dir in _CANDIDATE_DIRS:
        candidate = f"{candidate_dir}/rocm"
        if target_executor.run(f'test -x "{candidate}"', timeout=5.0).ok:
            return candidate
    return None


def ensure_rocm_cli(target_executor) -> str:
    """Return the command to invoke rocm-cli, auto-installing it if missing.

    Resolution order: ``ROCM_TEST_ROCM_CLI_BIN`` override, PATH, then common
    install directories. When none resolve, runs the official installer
    (unless ``ROCM_TEST_ROCM_CLI_AUTO_INSTALL=0``) and re-resolves.

    Args:
        target_executor: Any executor/group with a ``.run()`` method.

    Returns:
        The command string to invoke rocm-cli (e.g. ``"rocm"`` or a full path).

    Raises:
        pytest.fail.Exception: rocm-cli is absent and auto-install is disabled,
            the installer command failed, or rocm-cli is still unresolvable
            after a successful-exit install attempt.
    """
    resolved = _resolve(target_executor)
    if resolved:
        return resolved

    if os.environ.get("ROCM_TEST_ROCM_CLI_AUTO_INSTALL", "1") == "0":
        pytest.fail(f"rocm-cli not found and auto-install disabled. {_INSTALL_HINT}")

    channel = os.environ.get("ROCM_TEST_ROCM_CLI_CHANNEL", "").strip()
    channel_arg = f" -s -- {shlex.quote(channel)}" if channel else ""
    logger.warning(
        "rocm-cli not found; auto-installing from %s (channel=%s) ...",
        _INSTALL_SCRIPT_URL,
        channel or "default",
    )
    install = target_executor.run(
        f"curl -fsSL {_INSTALL_SCRIPT_URL} | sh{channel_arg}",
        timeout=_INSTALL_TIMEOUT_SECS,
    )
    if not install.ok:
        pytest.fail(
            f"rocm-cli automatic installation failed (exit={install.exit_code}).\n"
            f"stdout: {install.stdout[-2000:]}\nstderr: {install.stderr[-2000:]}\n{_INSTALL_HINT}"
        )

    resolved = _resolve(target_executor)
    if not resolved:
        pytest.fail(f"rocm-cli still not found after installation reported success. {_INSTALL_HINT}")

    logger.info("rocm-cli installed; resolved at %s", resolved)
    return resolved

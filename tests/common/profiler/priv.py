# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Privilege on the execution node: root, passwordless sudo, or neither (then root-only cases skip)."""

from __future__ import annotations

import pytest

ROOT = "root"
SUDO = "sudo"
NONE = "none"


def privilege(facts: dict) -> str:
    """root (euid 0), sudo (``sudo -n true`` works) or none, from ProfilerNode.facts()."""
    if int(facts.get("euid", -1)) == 0:
        return ROOT
    return SUDO if facts.get("sudo_n") else NONE


def sudo_prefix(facts: dict) -> list[str]:
    """["sudo", "-n"] for a non-root user with passwordless sudo, [] for root."""
    return [] if privilege(facts) == ROOT else ["sudo", "-n"]


def require_root_or_sudo(facts: dict, why: str) -> str:
    """Skip the test unless the node user is root or has passwordless sudo; returns the privilege."""
    p = privilege(facts)
    if p == NONE:
        pytest.skip(f"BLOCKED: needs root or passwordless sudo on the test node ({why}); `sudo -n true` failed")
    return p

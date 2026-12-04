# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hip_xnack.py -- HIP target-id (xnack / sramecc) code-object selection.

Builds the ``bit_extract`` sample for the GPU's gfx id in nine offload-arch variants: the
plain gfx id plus every ``xnack+``/``xnack-`` and ``sramecc+``/``sramecc-`` combination.
Each variant must assemble for this gfx id with the requested feature string, and each binary
must exit 0 when that feature matches the current rocminfo target and otherwise fail by
rejecting the code object. The run is repeated after flipping ``HSA_XNACK``. MI100 (gfx908)
keeps its boot-time xnack mode, so that second pass follows the mode rocminfo still reports.

GPU architecture gate:
    Runs on gfx906, gfx908, gfx90a, gfx942 and gfx950; skips any other arch.
"""

from __future__ import annotations

import re
import shlex

import pytest

_SUPPORTED_ARCHS = {"gfx906", "gfx908", "gfx90a", "gfx942", "gfx950"}
_XNACK_ANY = "XNACK_ANY"

_GFX_RE = re.compile(r"\b(gfx[0-9a-f]+)\b", re.IGNORECASE)
# Device ISA line, not the generic target and not the "XNACK enabled" summary.
# Example: amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-
_ISA_RE = re.compile(r"amdgcn-amd-amdhsa--(?P<gfx>gfx[0-9a-f]+):(?P<setting>sramecc[+-]:xnack[+-])")
# Incompatible offload-arch builds must fail by rejecting the code object.
# bit_extract.cpp also exits 1 for alloc/copy errors and for "mismatch detected."
_CODE_OBJECT_RE = re.compile(
    r"hipErrorNoBinaryForGpu|hipErrorInvalidDeviceFunction|Invalid device function|"
    r"no kernel image|kernel image|invalid kernel|code object|"
    r"HSA_STATUS_ERROR_INVALID_CODE_OBJECT",
    re.IGNORECASE,
)


def _run_env(rock_dir: str, extra_env: str = "") -> str:
    """Shell env prefix so rocminfo and the bit-extract binaries see this ROCm."""
    lib = shlex.quote(f"{rock_dir}/lib")
    parts = [extra_env] if extra_env else []
    parts.append(f"LD_LIBRARY_PATH={lib}:${{LD_LIBRARY_PATH}}")
    return " ".join(parts)


def _read_rocminfo(target_executor, rock_dir: str, extra_env: str = "") -> str:
    """Return rocminfo stdout from the installed ROCm prefix."""
    binary = shlex.quote(f"{rock_dir}/bin/rocminfo")
    result = target_executor.run(
        f"env {_run_env(rock_dir, extra_env)} {binary}",
        timeout=120.0,
    )
    text = result.stdout or ""
    detail = f"(exit={result.exit_code}):\nstdout: {text[:1500]}\nstderr: {(result.stderr or '')[:500]}"
    assert result.ok, f"rocminfo failed {detail}"
    assert text, f"rocminfo printed nothing {detail}"
    return text


def _classify(text: str, gfx_id: str) -> tuple[str, set[str], str]:
    """Return gfx id, expected-pass feature names, and xnack+ / xnack-."""
    for match in _ISA_RE.finditer(text):
        if match.group("gfx") != gfx_id:
            continue
        setting = match.group("setting")
        sramecc, xnack = setting.split(":")
        expected = {sramecc, xnack, setting, _XNACK_ANY}
        status = "xnack+" if xnack == "xnack+" else "xnack-"
        return gfx_id, expected, status
    raise AssertionError(f"rocminfo did not report an xnack target for {gfx_id}:\n{text[:2000]}")


def _assembly_problems(target_executor, variants: dict, gfx_id: str) -> list[str]:
    """Return one line per variant whose ``.amdgcn_target`` is not this gfx id with its features."""
    problems = []
    for name, variant in variants.items():
        asm = target_executor.run(f"grep amdgcn_target {shlex.quote(variant.assembly)}", timeout=30.0)
        text = asm.stdout or ""
        if not variant.features:
            try:
                target = text.split('"')[1].split("-", 4)[4]
            except IndexError:
                problems.append(f"{name}.s: unreadable target {text!r}")
                continue
            if target != gfx_id:
                problems.append(f"{name}.s: assembled for {target}, host is {gfx_id}")
            continue
        try:
            target_setting = text.split('"')[1]
            target, setting = target_setting.split(":", 1)
            assembled = target.split("-", 4)[4]
        except (IndexError, ValueError):
            problems.append(f"{name}.s: unreadable target {text!r}")
            continue
        if setting != variant.features or assembled != gfx_id:
            problems.append(f"{name}.s: got {assembled}:{setting}, expected {gfx_id}:{variant.features}")
    return problems


def _run_failures(
    target_executor, rock_dir: str, variants: dict, expected_pass: set[str], label: str, extra_env: str
) -> list[str]:
    """Run every variant; return one line per binary whose exit does not match ``expected_pass``."""
    failures = []
    prefix = f"env {_run_env(rock_dir, extra_env)} "
    for variant in variants.values():
        feature = variant.features or _XNACK_ANY
        result = target_executor.run(f"{prefix}{shlex.quote(variant.binary)}", timeout=120.0)
        should_pass = feature in expected_pass
        detail = ((result.stdout or "") + (result.stderr or "")).strip()
        tail = f"\n{detail[-400:]}" if detail else ""
        if should_pass and result.exit_code != 0:
            failures.append(f"{label} {feature} expected exit 0, got {result.exit_code}{tail}")
        if not should_pass:
            rejected = (
                result.exit_code != 0
                and "mismatch detected" not in detail
                and _CODE_OBJECT_RE.search(detail) is not None
            )
            if not rejected:
                failures.append(
                    f"{label} {feature} expected a code-object rejection, got exit {result.exit_code}{tail}"
                )
    return failures


# Function scope: target_executor is function-scoped, so these cannot be session fixtures.
@pytest.fixture
def rocminfo_text(target_executor, rock_dir: str) -> str:
    """Return rocminfo stdout from the installed ROCm prefix."""
    return _read_rocminfo(target_executor, rock_dir)


@pytest.fixture
def gfx_id(rocminfo_text: str) -> str:
    """GPU arch token such as gfx942; skips archs outside the target-id test list."""
    match = _GFX_RE.search(rocminfo_text)
    assert match, f"rocminfo did not report a gfx arch:\n{rocminfo_text[:1500]}"
    gfx = match.group(1)
    if gfx not in _SUPPORTED_ARCHS:
        pytest.skip(f"hip_xnack runs on {', '.join(sorted(_SUPPORTED_ARCHS))}; this GPU is {gfx}")
    return gfx


@pytest.fixture
def xnack_variants(hip_xnack_build, gfx_id: str) -> dict:
    """Bit-extract builds for every target-id variant of this GPU's gfx id."""
    return hip_xnack_build(gfx_id)


@pytest.mark.runtime.fast
def test_hip_xnack(target_executor, rock_dir: str, gfx_id: str, rocminfo_text: str, xnack_variants: dict):
    """Assembly feature strings and binary exits must follow the live xnack mode."""
    problems = _assembly_problems(target_executor, xnack_variants, gfx_id)
    assert not problems, "assembly checks failed:\n" + "\n".join(problems)

    _assembly_target, expected, status = _classify(rocminfo_text, gfx_id)
    failures = _run_failures(target_executor, rock_dir, xnack_variants, expected, status, "")
    assert not failures, "\n".join(failures)

    flipped = "HSA_XNACK=0" if status == "xnack+" else "HSA_XNACK=1"
    requested = "xnack-" if status == "xnack+" else "xnack+"
    original = status
    _assembly_target, expected, observed = _classify(_read_rocminfo(target_executor, rock_dir, flipped), gfx_id)
    # gfx908 reports a fixed xnack- target. HSA_XNACK=1 does not change it.
    pinned = gfx_id.lower().startswith("gfx908") and observed == original
    assert observed == requested or pinned, f"{flipped} left rocminfo reporting {observed}; expected {requested}"
    label = f"{observed} after {flipped}"
    failures = _run_failures(target_executor, rock_dir, xnack_variants, expected, label, flipped)
    assert not failures, "\n".join(failures)

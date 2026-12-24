# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures for the hip_xnack bit-extract cases.

``hip_xnack_run`` builds the binaries and runs both xnack passes once per
session. ``xnack_compile_failure`` and ``xnack_exec_failure`` read one case's
result from that run: None on pass, else the failure message.
"""

from __future__ import annotations

from pathlib import Path
import re
import shlex
import uuid

import pytest

_SRC = Path(__file__).resolve().parent / "src"
_SUBTESTS = {
    "XANY.s": "XNACK_ANY",
    "XON.s": "xnack+",
    "XOFF.s": "xnack-",
    "SON.s": "sramecc+",
    "SOFF.s": "sramecc-",
    "SONXON.s": "sramecc+:xnack+",
    "SONXOFF.s": "sramecc+:xnack-",
    "SOFFXON.s": "sramecc-:xnack+",
    "SOFFXOFF.s": "sramecc-:xnack-",
}
_MARKETING_RE = re.compile(r"Marketing Name:\s*(.+)")
_TOOLCHAIN_ERROR_RE = re.compile(r"Error 127|command not found")
_RUN_KEY = pytest.StashKey[dict]()


def pytest_generate_tests(metafunc):
    if "xnack_asm" in metafunc.fixturenames:
        metafunc.parametrize("xnack_asm", list(_SUBTESTS))
    if "xnack_prefix" in metafunc.fixturenames:
        cases = [(prefix, feature) for prefix in ("XNACK_ON", "XNACK_OFF") for feature in _SUBTESTS.values()]
        metafunc.parametrize("xnack_prefix,xnack_feature", cases, ids=[f"{p}_{f}" for p, f in cases])


def _run_env(rock_dir: str, extra_env: str = "") -> str:
    """Shell env prefix so rocminfo and the bit-extract binaries see this ROCm."""
    lib = shlex.quote(f"{rock_dir}/lib")
    parts = [extra_env] if extra_env else []
    parts.append(f"LD_LIBRARY_PATH={lib}:${{LD_LIBRARY_PATH}}")
    return " ".join(parts)


def _rocminfo(target_executor, rock_dir: str, extra_env: str = ""):
    """Run rocminfo from the installed ROCm prefix."""
    binary = shlex.quote(f"{rock_dir}/bin/rocminfo")
    return target_executor.run(f"env {_run_env(rock_dir, extra_env)} {binary}", timeout=120.0)


def _gfx_id(target_executor, rock_dir: str) -> str:
    """Last line of rocm_agent_enumerator, such as gfx942; "None" when it prints nothing."""
    binary = shlex.quote(f"{rock_dir}/bin/rocm_agent_enumerator")
    lines = (target_executor.run(f"env {_run_env(rock_dir)} {binary}", timeout=120.0).stdout or "").splitlines()
    return lines[-1].strip() if lines else "None"


def _xnack_mode(target_executor, rock_dir: str, extra_env: str = "") -> tuple[set[str], str]:
    """Expected-pass feature names and xnack+ / xnack- from the first rocminfo line that mentions xnack.

    Raises AssertionError when rocminfo has no such line or it cannot be parsed.
    """
    text = _rocminfo(target_executor, rock_dir, extra_env).stdout or ""
    line = next((line for line in text.splitlines() if "xnack" in line), "")
    assert line, f"rocminfo command failed to get xnack details:\n{text[:2000]}"
    try:
        _target, setting = line.split(":", 1)[1].strip().split(":", 1)
        sramecc, xnack = setting.split(":")
    except (IndexError, ValueError):
        raise AssertionError(f"could not parse the rocminfo xnack line: {line!r}") from None
    status = "xnack+" if "xnack+" in setting else "xnack-"
    return {sramecc, xnack, setting, "XNACK_ANY"}, status


def _assembly_problems(target_executor, work: str, gfx_id: str) -> dict[str, str | None]:
    """Per .s file: None when it names this gfx id and the requested feature string, else the problem."""
    problems: dict[str, str | None] = {}
    for asm_name, feature in _SUBTESTS.items():
        text = target_executor.run(f"grep amdgcn_target {work}/{asm_name}", timeout=30.0).stdout or ""
        problems[asm_name] = None
        if asm_name == "XANY.s":
            try:
                target = text.split('"')[1].split("-", 4)[4]
            except IndexError:
                problems[asm_name] = f"{asm_name}: unreadable target {text!r}"
                continue
            if target != gfx_id:
                problems[asm_name] = f"{asm_name}: assembled for {target}, host is {gfx_id}"
            continue
        try:
            target, setting = text.split('"')[1].split(":", 1)
            assembled = target.split("-", 4)[4]
        except (IndexError, ValueError):
            problems[asm_name] = f"{asm_name}: unreadable target {text!r}"
            continue
        if setting != feature or assembled != gfx_id:
            problems[asm_name] = f"{asm_name}: got {assembled}:{setting}, expected {gfx_id}:{feature}"
    return problems


def _run_executables(
    target_executor,
    rock_dir: str,
    work: str,
    expected_pass: set[str],
    results: dict[str, bool],
    label: str,
    extra_env: str,
) -> list[str]:
    """Update ``results`` in place and return one exit-code line per binary.

    Expected exit (0 for a match, 1 otherwise) sets the feature True; the
    other of 0/1 leaves it unchanged; any other exit sets it False.
    """
    exits = []
    prefix = f"env {_run_env(rock_dir, extra_env)} "
    for asm_name, feature in _SUBTESTS.items():
        binary = shlex.quote(f"{work}/{asm_name[:-2]}")
        result = target_executor.run(f"{prefix}{binary}", timeout=120.0)
        if result.exit_code == 0:
            if feature in expected_pass:
                results[feature] = True
        elif result.exit_code == 1:
            if feature not in expected_pass:
                results[feature] = True
        else:
            results[feature] = False
        detail = ((result.stdout or "") + (result.stderr or "")).strip()
        tail = f" {detail[-300:]!r}" if detail and result.exit_code not in (0, 1) else ""
        exits.append(f"{label} {feature}: exit {result.exit_code}{tail}")
    return exits


def _prefix(xnack: str) -> str:
    return "XNACK_ON" if xnack == "xnack+" else "XNACK_OFF"


def _run_all(target_executor, rock_dir: str) -> dict:
    """Build, check the assembly, and run both xnack passes.

    ``skip``: not an Instinct GPU. ``toolchain``: compiler missing in ``make all``.
    ``error``: any other failure that stops the run; every case fails with it.
    ``passes`` lists the first and second pass, each with its XNACK_ON / XNACK_OFF
    prefix, that pass's results, and the exit lines.
    """
    run: dict = {"skip": None, "toolchain": None, "error": None, "compile": {}}
    info = _rocminfo(target_executor, rock_dir)
    marketing_names = "\n".join(line.strip() for line in _MARKETING_RE.findall(info.stdout or ""))
    if info.ok and not re.search(r"\bMI\d", marketing_names):
        run["skip"] = f"hip_xnack runs on Instinct GPUs only, marketing names: {marketing_names!r}"
        return run

    gfx_id = _gfx_id(target_executor, rock_dir)
    executor = next(iter(target_executor))
    upload = getattr(executor, "upload_tree", None)
    src = shlex.quote(upload(str(_SRC)) if upload is not None else str(_SRC))
    work = f"/tmp/hip_xnack_bit_extract-{uuid.uuid4().hex[:8]}"
    quoted_work = shlex.quote(work)
    try:
        setup = target_executor.run(
            f"rm -rf {quoted_work} && mkdir -p {quoted_work} && cp {src}/bit_extract.cpp {src}/Makefile {quoted_work}",
            timeout=60.0,
        )
        if not setup.ok:
            run["error"] = f"could not stage bit-extract sources: {(setup.stderr or '')[:500]}"
            return run

        make_args = f"ROCM_PATH={shlex.quote(rock_dir)} GFX_ID={shlex.quote(gfx_id)}"
        for step in ("clean", "all"):
            result = target_executor.run(f"make -C {quoted_work} {step} {make_args}", timeout=600.0)
            if result.ok:
                continue
            text = (result.stdout or "") + (result.stderr or "")
            message = f"bit-extract make {step} failed (exit={result.exit_code}):\n{text[:2000]}"
            if step == "all" and _TOOLCHAIN_ERROR_RE.search(text):
                run["toolchain"] = f"bit-extract toolchain missing (exit={result.exit_code}):\n{text[:2000]}"
            else:
                run["error"] = message
            return run

        run["compile"] = _assembly_problems(target_executor, work, gfx_id)
        results = dict.fromkeys(_SUBTESTS.values(), False)
        try:
            expected, status = _xnack_mode(target_executor, rock_dir)
            exits = _run_executables(target_executor, rock_dir, work, expected, results, status, "")
            run["passes"] = [{"prefix": _prefix(status), "results": dict(results), "exits": exits}]

            flipped = "HSA_XNACK=0" if status == "xnack+" else "HSA_XNACK=1"
            expected, observed = _xnack_mode(target_executor, rock_dir, flipped)
            label = f"{observed} after {flipped}"
            # Fresh results: a first-pass True must not hide a wrong exit after the flip.
            results = dict.fromkeys(_SUBTESTS.values(), False)
            exits = _run_executables(target_executor, rock_dir, work, expected, results, label, flipped)
            run["passes"].append({"prefix": _prefix(observed), "results": dict(results), "exits": exits})
        except AssertionError as exc:
            run["error"] = str(exc)
    finally:
        target_executor.run(f"rm -rf {quoted_work}", timeout=60.0)
    return run


# Function scope because target_executor is; the run itself is cached on the session.
@pytest.fixture
def hip_xnack_run(request, target_executor, rock_dir: str) -> dict:
    """Shared build-and-run result for every hip_xnack case (see ``_run_all``)."""
    run = request.config.stash.get(_RUN_KEY, None)
    if run is None:
        run = _run_all(target_executor, rock_dir)
        request.config.stash[_RUN_KEY] = run
    if run["skip"]:
        pytest.skip(run["skip"])
    if run["toolchain"]:
        pytest.fail(run["toolchain"])
    return run


@pytest.fixture
def xnack_compile_failure(hip_xnack_run: dict, xnack_asm: str) -> str | None:
    """None when this variant's assembly targets the gfx id with the requested feature string."""
    return hip_xnack_run["error"] or hip_xnack_run["compile"][xnack_asm]


@pytest.fixture
def xnack_exec_failure(hip_xnack_run: dict, xnack_prefix: str, xnack_feature: str) -> str | None:
    """None when the feature's binary exits as expected in the pass that ran with this xnack mode.

    The first pass wins when both passes ran in the same mode; a mode no pass ran skips.
    """
    if hip_xnack_run["error"]:
        return hip_xnack_run["error"]
    name = f"{xnack_prefix}_{xnack_feature}"
    run = next((p for p in hip_xnack_run["passes"] if p["prefix"] == xnack_prefix), None)
    if run is None:
        pytest.skip(f"{name}: no pass ran with this xnack mode")
    if run["results"][xnack_feature]:
        return None
    return f"{name} failed:\n" + "\n".join(run["exits"])

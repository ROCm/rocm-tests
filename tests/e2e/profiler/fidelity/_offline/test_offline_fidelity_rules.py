# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the fidelity rules for the ROCm version source (73), the Perfetto output of 11, the all-GPU PC
sampling mode of 58 and the tier of 17. No GPU required."""

from __future__ import annotations

import importlib
import types

import pytest

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR
from tests.e2e.profiler.fidelity import _cases

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

PKG = "tests.e2e.profiler.fidelity"
FEAT_EXPECT = "EXPECT k_compute=1100 k_scratch=50 k_graph=20 copies=400\n"


def _mod(name: str):
    return importlib.import_module(f"{PKG}.{name}")


# ----------------------------------------------------------------------------- 73: ROCm version of the build under test


def test_73_reads_the_version_of_the_build_under_test_only():
    m = _mod("_case_known_bad_control_graph")
    seen = []

    def sh(files):
        def run(cmd):
            seen.append(cmd)
            path = next((f for f in files if f in cmd), None)
            return types.SimpleNamespace(ok=path is not None, stdout=files.get(path, ""))

        return run

    ctx = types.SimpleNamespace(
        node=types.SimpleNamespace(rock_dir="/r"), sh=sh({"/opt/rocm/.info/version": "7.2.0\n"})
    )
    assert m.rocm_version(ctx) == ""  # /opt/rocm is never read
    assert all("/opt/rocm" not in c for c in seen)
    ctx.sh = sh({"/r/.info/version": "7.2.0-123\n"})
    assert m.rocm_version(ctx) == "7.2.0-123"


def test_73_without_a_version_file_is_infra_error(monkeypatch):
    m = _mod("_case_known_bad_control_graph")
    monkeypatch.setattr(m, "torch_preconditions", lambda ctx: None)
    ctx = types.SimpleNamespace(
        node=types.SimpleNamespace(rock_dir="/r"), sh=lambda cmd: types.SimpleNamespace(ok=False, stdout="")
    )
    v = m.run(ctx)
    assert v.status == INFRA_ERROR
    assert "/r/.info/version" in v.reason


# ----------------------------------------------------------------------------- 11: the Perfetto output


def _rec(pftrace):
    rec = {"kernel": 2160, "copy": 400}
    return {
        "csv": {"csv": rec},
        "json": {"json": rec},
        "pftrace": pftrace,
        "otf2": {"otf2": {"files": 3}},
        "rocpd": {"rocpd": rec},
    }


def test_11_a_missing_or_empty_perfetto_file_is_a_mismatch():
    m = _mod("_case_output_format_domains")
    rc = dict.fromkeys(m.FORMATS, 0)
    bad, ev = m.judge(rc, _rec({}), 1140, 1140)
    assert bad == ["pftrace:no_file"]
    assert ev["pftrace"] == "no_file"
    bad, ev = m.judge(rc, _rec({"pftrace": {"bytes": 0, "kernel": None}}), 1140, 1140)
    assert bad == ["pftrace:empty_file"]
    bad, ev = m.judge(rc, _rec({"pftrace": {"bytes": 9, "kernel": None}}), 1140, 1140)
    assert bad == []
    assert ev["pftrace"].startswith("not_counted")


def test_11_without_a_trace_processor_is_inconclusive_never_pass():
    from tests.e2e.profiler.fidelity._offline.test_offline_fidelity_runs import Ctx

    m = _mod("_case_output_format_domains")

    def readers(sub, args):
        if sub == "by_pid":
            return {"per_pid": {"1": {"k_": 1170}}, "unreadable": []}
        d = args[0].rsplit("/", 1)[-1]
        rec = _rec({"pftrace": {"bytes": 9, "kernel": None}})
        return rec[d]

    v = m.run(Ctx(default=FEAT_EXPECT, readers=readers, hw={"pcs_methods": []}))
    assert v.status == INCONCLUSIVE
    assert "no trace processor" in v.reason

    def no_file(sub, args):
        r = readers(sub, args)
        return {} if args and args[0].endswith("/pftrace") else r

    v = m.run(Ctx(default=FEAT_EXPECT, readers=no_file, hw={"pcs_methods": []}))
    assert v.status == FAIL


# ----------------------------------------------------------------------------- 58: PC sampling on every GPU


def test_58_one_gpu_case_never_opens_every_gpu():
    m = _mod("_case_host_memory_per_mode")
    hw = {"pcs_methods": ["host_trap"], "family": "cdna"}
    assert "pcs_all" not in m.modes(hw)
    assert m.modes(hw, every_gpu=True) == ["none", "pcs_all"]
    by = {c.id: c for c in _cases.CASES}
    one, every = by["rpo_58_host_memory_per_mode"], by[m.ALL_GPUS_CASE]
    assert one.gpus == 1
    assert every.gpus == "all"
    assert every.ci == "weekly"
    assert every.module == one.module


# ----------------------------------------------------------------------------- tiers


def test_17_runs_weekly():
    assert next(c for c in _cases.CASES if c.id == "rpo_17_perfetto_buffer_loss").ci == "weekly"

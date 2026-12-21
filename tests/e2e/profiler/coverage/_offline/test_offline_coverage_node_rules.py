# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the node feature-coverage drivers and oracles: rocprof-compute's temporary files, the GPU mask of
root runs, the partition reservation, pg03's exit statuses and the dynamic-debug rule after a killed run. No GPU
required."""

from __future__ import annotations

import pathlib
import sys
import types

import pytest

from tests.e2e.profiler.coverage import _lab, _oracles_node as o
from tests.e2e.profiler.coverage._all import CASES

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
DRIVERS = SUB / "drivers"
if str(DRIVERS) not in sys.path:
    sys.path.insert(0, str(DRIVERS))

CASE = {c.sid: c for c in CASES}
PG = "pg mode=CPX gpu_agents=64 \npg layout physical_gpus=8 partitions_per_gpu=8\n"
ALONE = "pg03 victims alone: sibling=1.0 other_gpu=1.0 sibling_rc=0 other_gpu_rc=0 (partitions 1 and 8)\n"
AGG = (
    "pg03 aggressor={m} buslocks_5s=10 victim_sibling={s} victim_other_gpu=1.0 victim_sibling_rc={src} "
    "victim_other_gpu_rc=0 aggressor_rc={a}\n"
)


def _agg(m="sys", s="1.1", src=0, a="running"):
    return AGG.format(m=m, s=s, src=src, a=a)


# ----------------------------------------------------------------------------- at_08 temporary files


def test_at08_deletes_only_the_configs_it_created():
    import at_bm

    before = {"/tmp/rocprof_compute_sdk_config_other_user", "/tmp/rocprof_compute_sdk_config_concurrent"}
    after = before | {"/tmp/rocprof_compute_sdk_config_at08"}
    assert at_bm.new_rc_config_dirs(before, after) == ["/tmp/rocprof_compute_sdk_config_at08"]
    assert at_bm.new_rc_config_dirs(after, after) == []
    src = (DRIVERS / "at_bm.py").read_text()
    assert "rm -rf /tmp/rocprof_compute_sdk_config_*" not in src


# ----------------------------------------------------------------------------- at_05 root runs keep the GPU mask


def test_at05_root_runs_keep_the_gpu_mask():
    import gpu8_tests

    env = {"PATH": "/r/bin", "LD_LIBRARY_PATH": "/r/lib", "ROCR_VISIBLE_DEVICES": "2,3", "HOME": "/h"}
    r = gpu8_tests.root_env(env)
    assert r["ROCR_VISIBLE_DEVICES"] == "2,3"
    assert "HOME" not in r
    assert "ROCR_VISIBLE_DEVICES" not in gpu8_tests.root_env({"PATH": "/r/bin", "LD_LIBRARY_PATH": "/r/lib"})


# ----------------------------------------------------------------------------- partition reservation


def test_partition_cases_use_the_reserved_partitions():
    import pg_tests

    assert pg_tests.reserved("", 64) == list(range(64))
    assert pg_tests.reserved("8,9,10,11", 64) == [8, 9, 10, 11]
    assert pg_tests.visible(0, [8, 9, 10, 11]) == "8"
    assert pg_tests.visible("0,1,2", [8, 9, 10, 11]) == "8,9,10"
    assert pg_tests.visible("0,1,2,3,4,5,6,7", [8, 9]) == "8,9"  # never past the reservation


# ----------------------------------------------------------------------------- pg03 exit statuses


def test_pg03_judges_victims_and_aggressor():
    f = o.pg_oracle("pg03")
    assert f(PG + ALONE + _agg() + _agg("pcs"))[0] == "PASS"
    v, ev = f(PG + ALONE + _agg(src=139))
    assert v == "FAIL"
    assert "victim_sibling(rc=139" in ev["new"]
    v, ev = f(PG + ALONE + _agg(s=""))
    assert v == "FAIL"
    assert "ms=none" in ev["new"]
    v, ev = f(PG + ALONE + _agg(a="134"))
    assert v == "FAIL"
    assert "aggressor_exited_before_it_was_stopped(rc=134)" in ev["new"]
    v, ev = f(PG + ALONE.replace("sibling_rc=0", "sibling_rc=1") + _agg())
    assert v == "INFRA_ERROR"
    assert f(PG + ALONE)[0] == "INFRA_ERROR"  # no aggressor line


# ----------------------------------------------------------------------------- dyndbg rule restored after a kill


def test_dyndbg_rule_is_restored_even_when_the_driver_is_killed():
    import batch_g

    for sid in ("ob_06", "i_01"):
        c = CASE[sid]
        assert c.always == (("batch_g.py", (*c.args[:-1], "dyndbg_off")),)
        assert c.stall > batch_g.DYNDBG_RUN_S
    src = (DRIVERS / "batch_g.py").read_text()
    body = src[src.index("    def dyndbg(self)") : src.index("    def dyndbg_off(self)")]
    assert "finally:" in body
    assert "timeout=DYNDBG_RUN_S" in body


def test_always_steps_run_after_a_timed_out_driver():
    calls = []

    def run(argv, **kw):
        calls.append(kw["label"])
        return types.SimpleNamespace(rc=124, output="x\n", timed_out=kw["label"].endswith("_0"))

    ctx = types.SimpleNamespace(
        run=run, node=types.SimpleNamespace(python="python3"), work="/w", facts=lambda: {"euid": 0}
    )
    case = CASE["ob_06"]
    _rc, text = _lab.run_steps(ctx, case, {"D": "/d", "PY": "python3"})
    assert calls == ["ob_06_0", "ob_06_always_0"]
    assert "driver_timed_out" in text


def test_dyndbg_oracle_ignores_the_restore_line():
    """The always step's line in the joined console text must not read as a run of the case (MI325X: it did)."""
    import batch_g

    src = (DRIVERS / "batch_g.py").read_text()
    assert 'lc.log(f"dyndbg_restore rule_off=' in src
    assert batch_g.DYNDBG_OFF == "file kfd_events.c -p"
    text = "".join(
        f"dyndbg mode={m} rc=0 new_kernel_lines=66 limit_reached=0 kinds=[66 x]\n" for m in ("none", "kt", "sys")
    )
    assert o.g_dyndbg(text + "dyndbg_restore rule_off=1\n")[0] == "PASS"


def test_dyndbg_oracle_reads_only_run_lines_and_reports_the_restore():
    """Only 'dyndbg mode=' lines are runs; the restore step's result is evidence, not judged."""
    runs = "".join(
        f"dyndbg mode={m} rc=0 new_kernel_lines=70 limit_reached=0 kinds=[]\n" for m in ("none", "kt", "sys")
    )
    for sid in ("ob_06", "i_01"):
        v, ev = CASE[sid].oracle(runs + "dyndbg_restore rule_off=1\n")
        assert (v, ev["dyndbg_rule_restored"]) == ("PASS", 1)
    v, ev = o.g_dyndbg(runs + "dyndbg_restore rule_off=0\n")
    assert (v, ev["dyndbg_rule_restored"]) == ("PASS", 0)
    # any other 'dyndbg ' line a driver may print is not a run either
    v, ev = o.g_dyndbg(runs + "dyndbg note something=1\n")
    assert v == "PASS"
    assert "event_limit_hit_None" not in ev
    assert o.g_dyndbg("dyndbg_restore rule_off=1\n")[0] == "INFRA_ERROR"  # no run line

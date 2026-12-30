# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of tests/e2e/profiler/combinations (rocprofv3 feature combinations): the case table, the known-defect
keys the node-side runner can tag, the catalog's consistency, the runner's command lines and oracles on synthetic
outputs, the result-line protocol, and the multi-GPU case's plan and classification. No GPU required."""

from __future__ import annotations

import collections
import csv
import importlib
import json
import pathlib
import re
import sqlite3
import subprocess
import sys

import pytest

from tests.common.profiler.verdict import BLOCKED, FAIL, INFRA_ERROR, PASS, UNSUPPORTED, conclude
from tests.e2e.profiler._runner import expected_known, known_key_problems
from tests.e2e.profiler._subarea import SubArea, case_module, case_param, shared_programs
from tests.e2e.profiler.combinations import _case_combinations_multi_gpu as mgpu, _plan, _result
from tests.e2e.profiler.combinations._cases import CASES, CATALOG, COMBO_KNOWN, KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
DRIVERS = SUB / "drivers"
sys.path.insert(0, str(DRIVERS))
fc = importlib.import_module("feature_combo_run")
combo_check = importlib.import_module("combo_check")

FAKE_GPU = {"index": 0, "node": 2, "gpu_id": 1, "bdf": "0000:01:00.0", "nx": 8, "ses": 32, "arch": "gfx942"}
EXP = {
    "kernels": fc.FEAT_KERNELS,
    "renamed": fc.FEAT_RENAMED,
    "original": fc.FEAT_ORIGINAL,
    "copies": 400,
    "markers": 7,
    "graph_launches": 50,
    "hip_events": 100,
    "allocs_min": 100,
}
# feat_app's launches in program order (phase_compute, phase_copy, phase_scratch, phase_graph, phase_events, managed)
ORDER = [
    ("k_compute", 1000),
    ("__amd_rocclr_copyBuffer", 200),
    ("k_scratch", 50),
    ("k_graph", 800),
    ("k_compute", 100),
    ("k_managed", 10),
]
SUBAREA = SubArea.here(str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS, stage=("drivers",))


@pytest.fixture(autouse=True)
def _runner_state(monkeypatch):
    monkeypatch.setattr(fc, "GPUS", [dict(FAKE_GPU, index=i, node=i + 2) for i in range(4)])
    monkeypatch.setattr(fc, "hw", lambda: {"wave_size": 64})
    fc.SPEC.clear()
    fc.REPORTED.clear()


def _all_runs():
    return list(CATALOG.COMBOS) + [(r[0], r[1], r[2], r[3], False) for r in CATALOG.RECIPES]


def _features(cid):
    return {c[0]: c[2] for c in _all_runs()}[cid]


# ------------------------------------------------------------------------------------------------ case table


def test_case_ids_follow_the_catalog_numbers():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids)) == 37
    assert ids[0] == "rpo_310_feature_combinations_multi_gpu"
    combos = [c[0] for c in CATALOG.COMBOS] + ["RF"]
    assert ids[1:28] == [f"rpo_{311 + i}_feature_combo_{cid}" for i, cid in enumerate(combos)]
    assert ids[28:] == [f"rpo_{341 + i}_profiling_recipe_{r[0]}" for i, r in enumerate(CATALOG.RECIPES)]
    assert {c.combo for c in CASES[1:]} == set(fc.combos())
    assert all(c.module == "_case_feature_combo" for c in CASES[1:])


def test_risky_cases_are_gated():
    risky = {c.id for c in CASES if c.risky}
    assert risky == {
        "rpo_310_feature_combinations_multi_gpu",
        "rpo_316_feature_combo_MX6",
        "rpo_331_feature_combo_S3",
        "rpo_332_feature_combo_S4",
        "rpo_333_feature_combo_S5",
    }
    for c in CASES:
        names = {m.name for m in case_param(c).marks}
        assert ("gpu_state.mutating" in names) == c.risky, c.id
        # the runner refuses a risky combination unless the controller says the gate was opened
        assert bool(fc.risky_sets(_features(c.combo), c.combo)) == c.risky if c.combo and c.combo != "RF" else True


def test_programs_and_gpus():
    have = shared_programs()
    for c in CASES:
        assert set(c.binaries) | set(c.optional) <= have, c.id
        wl = dict((x[0], x[1]) for x in _all_runs()).get(c.combo, "combo_mgpu" if not c.combo else "feat_app")
        assert c.gpus == {"combo_mgpu": "all", "rccl_app": 2, "rocshmem_app": 2}.get(wl, 1), c.id
    by = {c.combo: c for c in CASES}
    assert by["MX1"].binaries == ("feat_app", "libpreload_probe.so")
    assert by["RF"].binaries == ("feat_app", "attach_target")
    assert by["MX14"].optional == ("hipfile_roundtrip",)
    assert by["MX12"].optional == ("rocshmem-demo",)
    assert [c.combo for c in CASES if c.torch] == ["UC9"]
    assert [c.combo for c in CASES if c.root] == ["", "MX7"]
    assert [c.combo for c in CASES if c.attach] == ["MX7"]  # TEST PLATFORM where ptrace of the target is refused


def test_nightly_cases_are_single_gpu_unprivileged_and_safe():
    for c in CASES:
        if c.ci == "nightly":
            feats = {} if c.combo == "RF" else _features(c.combo)
            assert c.gpus == 1, c.id
            assert not c.root, c.id
            assert not c.risky, c.id
            assert not c.torch, c.id
            assert not {"spm", "att"} & set(feats), c.id  # SPM sessions and thread trace stay weekly
            assert not any(f.startswith("pcs") for f in feats), c.id  # PC sampling depends on other jobs


# ------------------------------------------------------------------------------------------------ known defects


TAGGED = {
    "kfd_csv_empty",
    "spm_output_rocpd_only",
    "rocjpeg_rocpd_missing",
    "ompt_rocpd_only_no_warning",
    "spm_first_launch_only",
    "pmc_first_launch_only",
    "att_no_intercept_all_se",
    "att_buffer_loss_unreported",
    "summary_output_path",
    "perfetto_small_buffer_loss",
    "attach_exit_during_detach",
    "att_consecutive_reset",
    "spm_unit_refclk_abort",
    "att_multi_kernel_fault",
    "spm_collection_period_abort",
    "sq_waves_sporadic_miscount",
}


def test_every_tag_of_the_runner_is_a_known_defect():
    found = _result.known_keys_in_source((DRIVERS / "feature_combo_run.py").read_text())
    assert found == TAGGED
    assert {
        k for _, k in mgpu.classify(["K1_traces_counters_att:pmc_dispatch_count", "K7_spm_traces:spm_missing_in_csv"])
    } <= TAGGED
    known = SUBAREA.known()
    assert set(known) >= TAGGED | {fc.PERIOD_COUNTER_KEY}
    assert set(KNOWN_DEFECTS) <= TAGGED | {fc.PERIOD_COUNTER_KEY}  # no unused sub-area key (period_known tags the last)


def test_expected_known_keys_of_the_combinations():
    def module_of(c):
        return case_module(c, SUBAREA)

    assert known_key_problems(CASES, module_of, SUBAREA.known(), SUBAREA.conditional()) == []
    by = {c.combo: c for c in CASES if c.combo}
    assert set(COMBO_KNOWN) <= set(by)
    assert all(by[cid].known == COMBO_KNOWN.get(cid, ()) for cid in by)
    # keys the runner can tag that no catalog combination reaches (no KFD or SPM domain in a CSV-output combination;
    # MX3/MX18's SPM record count cannot be made zero by the first-launch filter)
    assert fc.PERIOD_COUNTER_KEY in COMBO_KNOWN["MX5"]
    assert TAGGED - set().union(*COMBO_KNOWN.values()) == {
        "kfd_csv_empty",
        "spm_output_rocpd_only",
        "spm_first_launch_only",
    }
    c310 = next(c for c in CASES if not c.combo)
    assert expected_known(c310, module_of(c310), SUBAREA.known(), SUBAREA.conditional()) == (
        "pmc_first_launch_only",
        "spm_output_rocpd_only",
    )


def test_public_texts():
    bad = re.compile(r"\b[A-Z]{2,}-[0-9]+\b|\bF[0-9]{2,3}\b|\bRPO_")
    for k, v in KNOWN_DEFECTS.items():
        assert not bad.search(v), k
    for p in [*DRIVERS.glob("*.py"), *SUB.glob("*.py")]:
        assert not bad.search(p.read_text()), p.name


# ------------------------------------------------------------------------------------------------ catalog


def test_combinations_meet_constraints():
    errors, _ = _plan.check(None)
    assert errors == []


def test_every_feature_covered():
    _, _, any_cov, compatible, pairs = _plan.coverage()
    assert set(CATALOG.F) == any_cov
    assert len(pairs & set(compatible)) > 0.6 * len(compatible)


def test_help_text_options_are_in_the_catalog():
    text = "  -h, --help            show\n  --kernel-trace        x\n  -s, --sys-trace       y\n  --not-an-option  z\n"
    errors, _ = _plan.check(text)
    assert errors == ["options in --help but not in the catalog: --not-an-option"]


def test_risky_constraint_names():
    assert [src.split(":")[0] for k, _, src in CATALOG.CONSTRAINTS if k == "risky"] == [
        "att_no_intercept_all_se",
        "att_consecutive",
        "pcs_with_pmc",
    ]


# ------------------------------------------------------------------------------------------------ runner


def _ctx(cid, wl_name, features, tmp_path):
    wl = fc.Workload(wl_name, [("app", ["app"], {})], {"pick": [1, 2, 3], "order": [0, 1, 2, 3]}, [0])
    vals = fc.values({f: v[0] if isinstance(v, list) else v for f, v in features.items()})
    return {
        "cid": cid,
        "features": vals,
        "wl": wl,
        "gpu": 0,
        "run_dir": tmp_path / cid,
        "sdk": ("1", "1.4.2"),
        "include": "k_a",
        "exclude": "k_b",
        "att_gpus": [1, 2, 3],
        "extra_yaml": tmp_path / "x.yaml",
        "preload_lib": tmp_path / "p.so",
        "input_file": tmp_path / "i.yaml",
    }


def test_every_combination_has_a_command_line(tmp_path):
    for cid, wl, features, _, _ in _all_runs():
        if wl == "none":
            continue
        c = _ctx(cid, wl, features, tmp_path)
        args = fc.cli(c["features"], c)
        assert {"-d", "-o"} <= set(args), cid
        for f in features:
            if f in fc.NO_CLI or (f in fc.IN_INPUT and "input" in features):
                continue
            opts = {o.split()[0] for o in fc.cat.F[f]["opt"].split("/")}
            assert opts & set(args) or f == "att_resource_mode", (cid, f)


FROZEN = {  # command lines the runner must keep building for the same context (paths under /T)
    "UC6": "-f csv --kernel-trace --pmc SQ_WAVES FETCH_SIZE --pmc WRITE_SIZE --replay-mode kernel "
    "--kernel-replay-beta-enabled --kernel-include-regex k_a --kernel-iteration-range [2-4] -d /T/UC6 -o run "
    "--log-level warning",
    "MX8": "-o run_%rank%_%pid% -f csv --kernel-trace --pmc SQ_WAVES GRBM_GUI_ACTIVE --profile-mpi-ranks 0 "
    "--mpi-world-rank-variable TEST_RANK --mpi-world-size-variable TEST_SIZE -d /T/MX8 --log-level warning",
    "S4": "--pmc SQ_WAVES GRBM_GUI_ACTIVE --pc-sampling-beta-enabled --pc-sampling-unit cycles --pc-sampling-method "
    "stochastic --pc-sampling-interval 65536 -d /T/S4 -o run --log-level warning",
    "MX15": "-i /T/i.yaml -f pftrace --perfetto-backend system --perfetto-buffer-size 2048 "
    "--perfetto-buffer-fill-policy ring_buffer --perfetto-shmem-size-hint 4 --sdk-soversion 1 --sdk-version 1.4.2 "
    "-d /T/MX15 -o run --log-level warning",
    "UC7": "-f csv --kernel-trace --pc-sampling-beta-enabled --pc-sampling-unit time --pc-sampling-method host_trap "
    "--pc-sampling-interval 1000 --truncate-kernels -d /T/UC7 -o run --log-level warning",
    "MX6": "-f csv --marker-trace --kernel-trace --memory-copy-trace --pmc SQ_WAVES GRBM_GUI_ACTIVE --att "
    "--att-shader-engine-mask 0x11111111 --att-gpu-index 1,2,3 --selected-regions --selected-regions-ref-count "
    "-d /T/MX6 -o run --log-level warning",
    "S8": "-f csv --kernel-trace --pmc FETCH_SIZE WRITE_SIZE -d /T/S8 -o run --log-level warning",
}


@pytest.mark.parametrize("cid", sorted(FROZEN))
def test_command_lines_match_the_source_runner(cid):
    wl = dict((x[0], x[1]) for x in _all_runs())[cid]
    c = _ctx(cid, wl, _features(cid), pathlib.Path("/T"))
    c.update(run_dir=pathlib.Path("/T") / cid, input_file=pathlib.Path("/T/i.yaml"))
    assert " ".join(fc.cli(c["features"], c)) == FROZEN[cid]


def test_se_masks_and_pc_sampling_intervals():
    assert fc.se_mask("0x11111111", FAKE_GPU) == "0x11111111"
    assert fc.se_mask("0xFFFFFFFF", FAKE_GPU) == "0xffffffff"
    assert fc.se_mask("0x11111111", dict(FAKE_GPU, nx=6, ses=24)) == "0x111111"
    for v in ("100 us", "1 ms", "10 ms"):
        assert 256 <= int(fc.pcs_interval(v, "cycles")) <= 1 << 20
        assert int(fc.pcs_interval(v, "time")) >= 100


def test_selection_filters_and_ranges():
    kl = [(i, n, 1, "") for i, n in enumerate(["k_a", "k_b", "k_a", "k_a", "k_b", "k_a"], start=1)]
    ctx = {
        "features": {"iteration_range": "[2-3]"},
        "include": "k_a",
        "exclude": "k_b",
        "include_on": True,
        "exclude_on": False,
        "wl": fc.Workload("feat_app", [], {}, [0]),
    }
    assert fc.selection(kl, ctx, first_only=True) == {3, 4}
    ctx["features"] = {}
    assert fc.selection(kl, ctx, first_only=True) == {1}
    assert fc.selection(kl, ctx, first_only=False) == {1, 3, 4, 6}


def test_kernel_replay_expectation():
    """Kernel replay: two records per replayed dispatch; graph launches and managed-memory dispatches once
    (MX4: 2 x (1100 + 50 + 200) + 800 + 10)."""
    assert fc.replayed_total(EXP, {}) == 2160
    assert fc.replayed_total(EXP, {"replay_mode": "kernel", "pmc": "multi-pass"}) == 3510
    per = fc.expected_per_name(EXP, {"replay_mode": "kernel", "pmc": "multi-pass"})
    assert per == {"k_compute": 2200, "k_scratch": 100, "k_graph": 800, "k_managed": 10, "__amd_rocclr_copyBuffer": 400}
    feats = {"replay_mode": "kernel", "pmc": "multi-pass", "kernel_rename": None, "iteration_range": "[999-1002]"}
    per = fc.expected_per_name(EXP, feats, {"include": "k_compute", "include_on": True, "exclude_on": False})
    assert per["phase_compute"] == 1000 + 2
    assert per["phase_events"] == 100 + 2
    assert per["phase_managed"] == 10


def test_refusal_sets_recipes_and_groups():
    sets = fc.refusal_sets()
    assert len(sets) == 13
    for name, fs, _ in sets:
        for f in fs:
            for alt in fc.cat.F[f]["requires"]:
                assert set(fs) & set(alt), (name, f, alt)
    for rid, _, _, _, checks in fc.cat.RECIPES:
        for c in checks:
            assert c in fc.RECIPE_CHECK_FN, (rid, c)
    assert fc.pmc_groups("memory", {}) == [["SQ_WAVES", "FETCH_SIZE"], ["WRITE_SIZE"]]
    assert fc.kernel_replay_passes({"replay_mode": "kernel", "pmc": "memory"}) == 2


def _feat_ctx(cid, run_dir):
    f = _features(cid)
    return {
        "cid": cid,
        "features": fc.values(f),
        "wl": fc.Workload("feat_app", [], EXP, [0]),
        "gpu": 0,
        "run_dir": run_dir,
        "formats": ["csv"],
        "include": f.get("include_regex") or "k_(compute|scratch|graph)",
        "exclude": f.get("exclude_regex") or "k_graph",
        "include_on": "include_regex" in f,
        "exclude_on": "exclude_regex" in f,
    }


def _write_run(d, replayed, groups):
    """kernel_trace.csv with two rows for each replayed (name, iteration) and one for the others; counter rows for the
    replayed dispatches (every group) and, under kernel replay, the first group for managed and graph dispatches."""
    d.mkdir(parents=True, exist_ok=True)
    cols = ["Dispatch_Id", "Kernel_Name", "Agent_Id", "Correlation_Id", "Start_Timestamp", "End_Timestamp"]
    cols += [f"Grid_Size_{a}" for a in "XYZ"] + [f"Workgroup_Size_{a}" for a in "XYZ"]
    rows, crow, did, seen = [], [], 0, {}
    for name, n in ORDER:
        for _ in range(n):
            did += 1
            seen[name] = seen.get(name, 0) + 1
            twice = replayed(name, seen[name])
            for _ in range(2 if twice else 1):
                rows.append(
                    {
                        "Dispatch_Id": did,
                        "Kernel_Name": f"{name}(float*, unsigned long)",
                        "Agent_Id": "Agent 2",
                        "Correlation_Id": did,
                        "Start_Timestamp": 10 * did,
                        "End_Timestamp": 10 * did + 5,
                        "Grid_Size_X": 1024,
                        "Grid_Size_Y": 1,
                        "Grid_Size_Z": 1,
                        "Workgroup_Size_X": 256,
                        "Workgroup_Size_Y": 1,
                        "Workgroup_Size_Z": 1,
                    }
                )
            once = groups[:1] if groups and name in ("k_managed", "k_graph") and replayed("*", 0) else []
            for g in groups if twice else once:
                for c in g:
                    v = 16 if c == "SQ_WAVES" else 4096
                    crow.append({"Dispatch_Id": did, "Kernel_Name": name, "Counter_Name": c, "Counter_Value": v})
    with open(d / "run_kernel_trace.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    if groups:
        with open(d / "run_counter_collection.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["Dispatch_Id", "Kernel_Name", "Counter_Name", "Counter_Value"])
            w.writeheader()
            w.writerows(crow)
    return len(rows)


def _checks(cid, d, runlog="HIP graph launches are not supported with kernel replay\n"):
    ch = fc.Checks()
    fc.check_feat(fc.Out(d), _feat_ctx(cid, d), ch, runlog)
    return {name: (ok, detail, known) for name, ok, detail, known in ch.items}


def test_uc6_replays_only_selected_launches(tmp_path):
    f = _features("UC6")
    ctx = _feat_ctx("UC6", tmp_path)
    assert fc.replayed_total(EXP, fc.values(f), ctx) == 1103 + 50 + 800 + 10 + 200
    groups = fc.pmc_groups(f["pmc"], f)
    assert _write_run(tmp_path / "new", lambda k, i: k == "k_compute" and 2 <= i <= 4, groups) == 2163
    c = _checks("UC6", tmp_path / "new")
    for name in ("kernel_csv", "kernels_per_name", "pmc_dispatch_selection", "pmc_sq_waves_exact"):
        assert c[name][0], (name, c[name])
    # every non-graph dispatch replayed (an older behaviour) is a failure
    _write_run(tmp_path / "old", lambda k, i: k != "k_graph", groups)
    c = _checks("UC6", tmp_path / "old")
    assert not c["kernel_csv"][0]
    assert not c["kernels_per_name"][0]


def test_mx4_runs_managed_memory_dispatches_once(tmp_path):
    f = _features("MX4")
    groups = fc.pmc_groups(f["pmc"], f)
    n = _write_run(tmp_path, lambda k, i: k not in ("k_graph", "k_managed"), groups)
    assert n == 3510 == fc.replayed_total(EXP, fc.values(f), _feat_ctx("MX4", tmp_path))
    c = _checks("MX4", tmp_path)
    for name in (
        "kernel_csv",
        "kernels_per_name",
        "pmc_all_groups_per_dispatch",
        "pmc_unreplayed_dispatches_first_group_only",
    ):
        assert c[name][0], (name, c[name])
    # the summary is not at the given path: tagged with its known defect
    assert not c["summary_file_at_given_path"][0]
    assert c["summary_file_at_given_path"][2] == "summary_output_path"


def test_exact_counter_groups_collect_the_restored_waves():
    assert fc.pmc_groups("multi-pass", {}) == [["SQ_WAVES"], ["GRBM_GUI_ACTIVE"]]
    fc.SPEC["restored_counter"] = "SQ_WAVES_RESTORED"
    assert fc.pmc_groups("multi-pass", {}) == [["SQ_WAVES", "SQ_WAVES_RESTORED"], ["GRBM_GUI_ACTIVE"]]
    assert fc.pmc_groups("memory", {}) == [["SQ_WAVES", "FETCH_SIZE", "SQ_WAVES_RESTORED"], ["WRITE_SIZE"]]
    assert fc.pmc_groups(None, {}) == [["SQ_WAVES", "GRBM_GUI_ACTIVE"]]


def test_sq_waves_off_tells_preempted_dispatches_from_wrong_counts():
    by = {
        1: {"SQ_WAVES": 16.0, "SQ_WAVES_RESTORED": 0.0},
        2: {"SQ_WAVES": 32.0, "SQ_WAVES_RESTORED": 16.0},  # preempted once: restored waves counted again
        3: {"SQ_WAVES": 17.0, "SQ_WAVES_RESTORED": 0.0},  # wrong, no preemption
        4: {"SQ_WAVES": 24.0, "SQ_WAVES_RESTORED": 4.0},  # restored waves do not explain it
        5: {"SQ_WAVES": 15.0},
    }
    wrong, preempted, detail = fc.sq_waves_off(by, dict.fromkeys(range(1, 6), 16), "SQ_WAVES_RESTORED")
    assert preempted == [2]
    assert wrong == [3, 4, 5]
    assert detail == " preempted_restored=1 values=3:17/16(0),4:24/16(4),5:15/16(0)"


@pytest.mark.parametrize("cid", ["MX4", "UC6"])
def test_mx4_uc6_accept_a_dispatch_preempted_while_counting(tmp_path, cid):
    fc.SPEC["restored_counter"] = "SQ_WAVES_RESTORED"
    f = _features(cid)
    groups = fc.pmc_groups(f["pmc"], f)
    assert "SQ_WAVES_RESTORED" in groups[0]
    _write_run(
        tmp_path,
        lambda k, i: k == "k_compute" and 2 <= i <= 4 if cid == "UC6" else k not in ("k_graph", "k_managed"),
        groups,
    )
    cc = tmp_path / "run_counter_collection.csv"
    with open(cc, newline="") as fh:
        rows = list(csv.DictReader(fh))
    first = rows[0]["Dispatch_Id"]
    for r in rows:
        if r["Counter_Name"] == "SQ_WAVES_RESTORED":
            r["Counter_Value"] = 0
        if r["Dispatch_Id"] == first and r["Counter_Name"] in ("SQ_WAVES", "SQ_WAVES_RESTORED"):
            r["Counter_Value"] = 32 if r["Counter_Name"] == "SQ_WAVES" else 16
    with open(cc, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c = _checks(cid, tmp_path)
    assert c["pmc_sq_waves_exact"][0], c["pmc_sq_waves_exact"]
    assert "preempted_restored=1" in c["pmc_sq_waves_exact"][1]
    assert any("preempted while counting" in x for x in fc.REPORTED)
    for r in rows:
        if r["Dispatch_Id"] == first and r["Counter_Name"] == "SQ_WAVES_RESTORED":
            r["Counter_Value"] = 0
    with open(cc, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c = _checks(cid, tmp_path)
    assert not c["pmc_sq_waves_exact"][0]
    assert f"values={first}:32/16(0)" in c["pmc_sq_waves_exact"][1]


def test_kernel_log_lines_count_only_the_test_gpu_and_its_processes():
    lines = [
        "[ 1.0] amdgpu 0000:01:00.0: amdgpu: [gfxhub] page fault (src_id:0 ring:24 vmid:8 pasid:32790)",
        "[ 1.1] amdgpu 0000:05:00.0: amdgpu: [gfxhub] page fault (src_id:0 ring:24 vmid:8 pasid:32791)",
        "[ 1.2] amdgpu: Process feat_app pid 4242 thread feat_app pid 4242 hit a GPU exception",
        "[ 1.3] amdgpu: Process python3 pid 777 thread python3 pid 777 hit a GPU exception",
        "[ 1.4] kfd kfd: amdgpu: HWS hang detected",
    ]
    assert fc.own_gpu_lines(lines, {"0000:01:00.0"}, {4242}) == [lines[0], lines[2]]
    assert fc.own_gpu_lines(lines, {"0000:01:00.0"}) == [lines[0]]


def test_refusal_runs_never_start_the_workload(tmp_path, monkeypatch):
    exe = tmp_path / "feat_app"
    exe.write_text("")
    fc.SPEC.update(programs={"feat_app": str(exe)})
    monkeypatch.setattr(fc, "OUT", tmp_path / "out")
    runs = []

    def run_cmd(cmd, env, log_path, **kw):
        runs.append(cmd)
        out = "EXPECT k_compute\n" if accepted else "[rocprofv3] error: the options cannot be used together\n"
        pathlib.Path(log_path).write_text("+ " + " ".join(cmd) + "\n" + out)
        return {"rc": 0 if accepted else 1, "hung": False}

    monkeypatch.setattr(fc, "run_cmd", run_cmd)
    accepted = False
    ch = fc.Checks()
    ev: dict = {}
    assert fc.run_refusals(0, ev, ch) == ""
    assert ev["refusal_runs"] == len(runs) == len(fc.refusal_sets())
    assert all(ok for _, ok, _, _ in ch.items), ch.items
    accepted = True  # a refusal that stopped working: the program runs and prints its line
    ch = fc.Checks()
    fc.run_refusals(0, {}, ch)
    assert not any(ok for name, ok, _, _ in ch.items if "attach" not in name)
    assert all("program_ran=1" in d for name, _, d, _ in ch.items if "attach" not in name)
    for cmd in runs:
        assert str(exe) not in cmd
        if "--" in cmd:
            assert cmd[cmd.index("--") + 1 :] == ["sh", "-c", "echo EXPECT k_compute"]


def test_pc_sampling_refusal_busy_gpu_and_accepted_run():
    assert fc.pcs_pmc_refusal(
        "+ rocprofv3 --pmc SQ_WAVES ...\nE1205 tool.cpp:1] PC sampling cannot be used with counter collection\n"
    ).startswith("E1205_tool.cpp:1]_PC_sampling_cannot")
    assert fc.pcs_pmc_refusal("+ rocprofv3 --conflict\nDONE ok=1\n") == ""
    busy = "E1205 tool.cpp:2604] Given PC sampling configuration is not supported on any of the agents.See supported\n"
    assert fc.pcs_pmc_refusal(busy) == ""
    r = fc.pcs_busy_reason(busy, [4242])
    assert r.startswith("gpu_busy_with_pc_sampling_by_pid_4242(")
    assert fc.why_status(r) == BLOCKED
    assert fc.pcs_busy_reason(busy, []) == ""
    assert fc.pcs_busy_reason("ok\n", [4242]) == ""
    src = (DRIVERS / "feature_combo_run.py").read_text()
    assert "REPORTED.append(" in src
    assert "documents as unsupported (pc_sampling.h:95-96)" in src


def test_busy_profile_does_not_make_pc_sampling_unsupported(monkeypatch):
    prof = {"pcs_methods": ["host_trap"], "pcs_busy": [4242], "avail_ok": True}
    monkeypatch.setattr(fc, "hw", lambda: prof)
    assert fc.hw_gaps({"pcs_beta": None, "pcs_method": "stochastic"}) == []
    monkeypatch.setattr(fc, "hw", lambda: dict(prof, pcs_busy=[]))
    assert fc.hw_gaps({"pcs_beta": None, "pcs_method": "stochastic"}) == ["pc_sampling_stochastic"]
    monkeypatch.setattr(fc, "hw", lambda: {"avail_ok": False})
    assert fc.hw_gaps({"spm": None, "pcs_beta": None}) == []


def test_missing_programs_and_hipfile(tmp_path, monkeypatch):
    assert not fc.hipfile_in_rocm(tmp_path)
    (tmp_path / "include").mkdir()
    (tmp_path / "lib").mkdir()
    (tmp_path / "include" / "hipfile.h").write_text("")
    (tmp_path / "lib" / "libhipfile.so.0").write_text("")
    assert fc.hipfile_in_rocm(tmp_path)
    monkeypatch.setattr(fc, "ROCM", tmp_path / "none")
    wl, why = fc.workload("hipfile_app", 0, {})
    assert wl is None
    assert why == "hipFILE_not_in_this_ROCm_tree"
    assert fc.why_status(why) == UNSUPPORTED
    fc.SPEC.update(skipped={"rccl_allreduce": "RCCL not found"})
    wl, why = fc.workload("rccl_app", 0, {})
    assert wl is None
    assert fc.why_status(why) == UNSUPPORTED
    assert "RCCL_not_found" in why
    wl, why = fc.workload("feat_app", 0, {})
    assert wl is None
    assert why == "feat_app_not_built"
    assert fc.why_status(why) == INFRA_ERROR
    assert fc.why_status("control_failed(see_x.log)") == INFRA_ERROR
    assert fc.why_status("rocDecode_and_rocJPEG_samples_not_in_ROCm") == UNSUPPORTED
    assert fc.why_status("set_ROCM_TEST_PROFILER_LAMMPS_to_a_KOKKOS_HIP_lmp") == BLOCKED
    assert fc.why_status("perfetto_daemons_not_running(traced_not_found,rocprofv3-io-options.rst:179)") == BLOCKED


def test_programs_come_from_the_spec(tmp_path, monkeypatch):
    exe = tmp_path / "feat_app"
    exe.write_text("")
    fc.SPEC.update(programs={"feat_app": str(exe)})
    wl, why = fc.workload("feat_app_xnack", 1, {})
    assert why == ""
    assert wl.runs[0][1] == [str(exe)]
    assert wl.env == {"ROCR_VISIBLE_DEVICES": "1", "HSA_XNACK": "1"}
    monkeypatch.setattr(fc, "OUT", tmp_path / "out")
    ctx, why = fc.prepare("MX1", "feat_app", _features("MX1"), 0)
    assert ctx is None
    assert why == "libpreload_probe.so_not_built"
    so = tmp_path / "libpreload_probe.so"
    so.write_text("")
    fc.SPEC["programs"]["libpreload_probe.so"] = str(so)
    ctx, why = fc.prepare("MX1", "feat_app", _features("MX1"), 0)
    assert why == ""
    assert "--preload" in fc.cli(ctx["features"], ctx)
    assert str(so) in fc.cli(ctx["features"], ctx)
    fc.SPEC.update(gpus=[3, 1], programs={"combo_mgpu": str(exe)})
    wl, _ = fc.workload("combo_mgpu", 3, {"selected_regions": None})
    assert sorted(wl.gpus) == [1, 3]
    assert wl.runs[0][1][-1] == "1"
    assert fc.second_gpu(3) == 1


def test_lammps_deck_is_generated(tmp_path):
    text = fc.lammps_deck(tmp_path / "in.lj").read_text()
    for cmd in ("units lj", "pair_style lj/cut 2.5", "fix integrate all nve", "run 200"):
        assert cmd in text
    assert "variable" not in text
    assert "bench" not in text


def test_rocshmem_functions_per_rank(tmp_path):
    for rank in (0, 1):
        con = sqlite3.connect(tmp_path / f"run_{rank}_results.db")
        con.execute("create table regions (name text, category text)")
        rows = [(f"rocshmem_f{i}",) for i in range(11) for _ in range(3)]
        con.executemany("insert into regions values (?, 'ROCSHMEM_API')", rows)
        con.commit()
        con.close()
    ctx = {
        "features": {"rocshmem_trace": None, "kernel_trace": None},
        "wl": fc.Workload("rocshmem_app", [], {"ranks": 2}, [0, 1]),
        "formats": ["rocpd"],
        "gpu": 0,
        "run_dir": tmp_path,
    }
    ch = fc.Checks()
    fc.check_feat(fc.Out(tmp_path), ctx, ch, "")
    got = {n: ok for n, ok, _, _ in ch.items}
    assert got["rocshmem_functions_per_rank"]
    assert got["rocshmem_rocpd"]
    con = sqlite3.connect(tmp_path / "run_1_results.db")
    con.execute("delete from regions where name = 'rocshmem_f3'")
    con.commit()
    con.close()
    ch = fc.Checks()
    fc.check_feat(fc.Out(tmp_path), ctx, ch, "")
    assert not {n: ok for n, ok, _, _ in ch.items}["rocshmem_functions_per_rank"]


def test_messages_the_oracles_look_for():
    assert re.search(
        fc.ONE_PASS_REFUSAL, "E1204 ... status 38: Request exceeds the capabilities of the hardware to collect"
    )
    assert not re.search(fc.ONE_PASS_REFUSAL, "terminate called after throwing an instance of 'std::runtime_error'")
    decoder = (
        "W1127 04:00:55.356398 1782864 profile_interface.cpp:58] Data Lost: The profiler dropped part of the trace "
        "due to bandwidth limitations.\nWave incomplete: The trace was cutoff before all waves ended.\n"
    )
    ok, detail = fc.att_buffer_loss_reported(decoder)
    assert not ok
    assert "data_lost=1" in detail
    assert "buffer_full_messages=0" in detail
    assert fc.att_buffer_loss_reported(decoder + "W1127 x.cpp:1] Thread trace buffer full!\n")[0]
    assert fc.att_buffer_loss_reported(decoder + "SQTT data buffer full, SE(3)\n")[0]
    assert fc.att_buffer_loss_reported("+ rocprofv3 --att --att-buffer-size 16777216 -d x\nDONE ok=1\n")[0]
    cmd = "+ rocprofv3 -f csv json --kernel-trace --ompt-trace -d x -o run --log-level warning"
    assert not fc.names_domain_warning(cmd, "ompt", "csv")
    own = "W1204 05:23:45.099842 1798271 ompt.cpp:92] rocprofiler-sdk OpenMP tools set_callback returned 3"
    assert not fc.names_domain_warning(own, "ompt", "csv")
    assert fc.names_domain_warning("W1204 x.cpp:1] ompt records are only written to rocpd output", "ompt", "csv")


S7_ABORT = (
    "F1113 18:32:03.839338   79419 tool.cpp:2213] Invalid input parameter\n"
    "W1113 18:32:03.839426   79442 tool.cpp:4899] rocprofv3 finalizing after signal 6...\n"
)


def test_s7_missing_output_after_its_known_abort_is_known(tmp_path):
    """After S7's known abort (exit 134 and the fatal 'Invalid input parameter' line) the missing rocpd output carries
    the abort's known key; missing output without that abort stays new."""
    assert fc.known_abort("S7", 134, S7_ABORT) == "spm_unit_refclk_abort"
    for rc, log in (
        (0, S7_ABORT),
        (139, S7_ABORT),
        (134, "terminate called\n"),
        (134, "+ rocprofv3 Invalid input parameter\n"),
    ):
        assert fc.known_abort("S7", rc, log) == ""
    assert fc.known_abort("S2", 134, S7_ABORT) == ""
    feats = _features("S7")
    for abort, want in ((fc.known_abort("S7", 134, S7_ABORT), "spm_unit_refclk_abort"), ("", "")):
        ctx = dict(_feat_ctx("S7", tmp_path), formats=fc.formats(fc.values(feats)), known_abort=abort)
        ch = fc.Checks()
        fc.check_feat(fc.Out(tmp_path), ctx, ch, S7_ABORT)
        assert {n: (ok, k) for n, ok, _, k in ch.items} == {"output_rocpd": (False, want)}
    src = (DRIVERS / "feature_combo_run.py").read_text()
    assert 'known_abort=known_abort(cid, res["rc"], runlog)' in src


def test_attach_abort_is_the_known_detach_defect(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("STEP pid=1 i=0\nE generateRocpd.cpp:315] Unsupported SQL schema version\n")
    ctx = {
        "features": {"attach": None, "kernel_trace": None},
        "wl": fc.Workload("attach_target", [], {"children": 0}, [0]),
    }
    ch = fc.Checks()
    fc.check_attach(fc.Out(tmp_path / "none"), ctx, ch, "", log)
    got = {n: (ok, k) for n, ok, _, k in ch.items}
    assert got["attach_target_finished"] == (False, "attach_exit_during_detach")
    assert got["attach_kernels"][0] is False
    assert got["attach_kernels"][1] == ""


def test_combo_check_counts_per_gpu(tmp_path):
    def write(name, cols, rows):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write("agent_info.csv", ["Node_Id", "Agent_Type"], [{"Node_Id": n, "Agent_Type": "GPU"} for n in (2, 3)])
    letters = ["alpha_kernel", "beta_kernel", "alpha_kernel_v2", "gamma_kernel<1>", "gamma_kernel<2>", "omega_kernel"]
    rows = [
        {"Dispatch_Id": 100 * g + i, "Agent_Id": f"Agent {g}", "Kernel_Name": f"void {letters[i % 6]}(int*)"}
        for g in (2, 3)
        for i in range(18)
    ]
    write("run_kernel_trace.csv", ["Dispatch_Id", "Agent_Id", "Kernel_Name"], rows)
    script = str(DRIVERS / "combo_check.py")
    out = subprocess.run(
        [sys.executable, script, str(tmp_path), json.dumps({"gpus": 2, "dispatches": 18})],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.strip().endswith("bad=-")
    assert "kt_per_gpu=0:18,1:18" in out
    write("run_kernel_trace.csv", ["Dispatch_Id", "Agent_Id", "Kernel_Name"], rows[:-1])
    out = subprocess.run(
        [sys.executable, script, str(tmp_path), json.dumps({"gpus": 2, "dispatches": 18})],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.strip().endswith("bad=kernel_trace_count")
    assert combo_check.short("void gamma_kernel<2>(int*)") == "G2"


def test_mx6_is_risky_as_a_whole(tmp_path, monkeypatch):
    """MX6 contains no risky option set, but a run reset every GPU of an MI350X node: it is gated like S3 and S5."""
    by = {c.combo: c for c in CASES}
    assert set(CATALOG.RISKY_COMBOS) == {"MX6"}
    assert by["MX6"].risky
    assert "gpu_state.mutating" in {m.name for m in case_param(by["MX6"]).marks}
    assert fc.risky_sets(_features("MX6")) == []
    assert fc.risky_sets(_features("MX6"), "MX6") == ["att_per_dispatch_multi_gpu"]
    assert not any(c.risky for c in CASES if c.combo.startswith("MX") and c.combo != "MX6")
    spec = {"out": str(tmp_path), "test": "rpo_316_feature_combo_MX6", "risky_allowed": False}
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "feature_combo_run.py"), "MX6", json.dumps(spec)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    res = _result.parse(r.stdout)
    assert res["status"] == BLOCKED
    assert res["reason"] == "risky(GPU_hang_or_reset:att_per_dispatch_multi_gpu)_not_allowed"
    from tests.common.profiler.risky import ENV, require_risky_allowed

    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match="ROCM_TEST_PROFILER_ALLOW_RISKY=rpo_316_feature_combo_MX6"):
        require_risky_allowed(by["MX6"].id, by["MX6"].description)
    monkeypatch.setenv(ENV, "rpo_331_feature_combo_S3")
    with pytest.raises(pytest.skip.Exception):
        require_risky_allowed(by["MX6"].id, by["MX6"].description)
    monkeypatch.setenv(ENV, "rpo_316_feature_combo_MX6")
    require_risky_allowed(by["MX6"].id, by["MX6"].description)


def test_result_line_protocol(tmp_path):
    spec = {"out": str(tmp_path), "test": "rpo_331_feature_combo_S3", "risky_allowed": False}
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "feature_combo_run.py"), "S3", json.dumps(spec)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    res = _result.parse(r.stdout)
    assert r.returncode == 0
    assert res["status"] == BLOCKED
    assert res["reason"].startswith("risky(GPU_hang_or_reset:")
    assert res["test"] == "rpo_331_feature_combo_S3"
    out = subprocess.run(
        [sys.executable, str(DRIVERS / "feature_combo_run.py"), "--list"], capture_output=True, text=True, check=True
    ).stdout
    assert len(out.splitlines()) == 36


# ------------------------------------------------------------------------------------------------ result -> verdict


def _res(status, checks=(), **kw):
    return {
        "status": status,
        "reason": kw.pop("reason", ""),
        "evidence": kw.pop("evidence", {}),
        "checks": [list(c) for c in checks],
        "unchecked": kw.pop("unchecked", []),
        "reported": kw.pop("reported", []),
    }


def test_to_verdict():
    v = _result.to_verdict(
        "MX4", _res(PASS, [("app_exit", True, "rc=0", "")], evidence={"app_wall_x": 1.5}), rc=0, timed_out=False
    )
    assert v.status == PASS
    assert v.metrics == {"MX4_app_wall_x": 1.5}
    assert v.evidence["checks"] == ["app_exit: ok rc=0"]
    v = _result.to_verdict(
        "MX4",
        _res(FAIL, [("a", True, "", ""), ("summary_file_at_given_path", False, "x", "summary_output_path")]),
        rc=0,
        timed_out=False,
    )
    assert v.status == FAIL
    assert [(f.check, f.known) for f in v.findings] == [("summary_file_at_given_path", "summary_output_path")]
    v = _result.to_verdict("MX4", _res(FAIL, [("kernel_csv", False, "3509/3510", "")]), rc=0, timed_out=False)
    assert v.findings[0].known is None
    v = _result.to_verdict("MX14", _res(UNSUPPORTED, reason="hipFILE_not_in_this_ROCm_tree"), rc=0, timed_out=False)
    assert v.status == UNSUPPORTED
    assert v.reason == "hipFILE_not_in_this_ROCm_tree"
    v = _result.to_verdict("MX1", None, rc=1, timed_out=False, tail="Traceback ...")
    assert v.status == INFRA_ERROR
    assert "Traceback" in v.reason
    v = _result.to_verdict("MX1", None, rc=124, timed_out=True)
    assert v.status == FAIL
    assert v.findings[0].check == "runner_timed_out"
    assert v.findings[0].known is None
    v = _result.to_verdict(
        "S4", _res(PASS, [("app_exit", True, "rc=0", "")], reported=["accepted"]), rc=0, timed_out=False
    )
    assert v.status == PASS
    assert v.reported == ["accepted"]
    # a PASS without any check is a runner error, never a pass
    v = _result.to_verdict("S4", _res(PASS), rc=0, timed_out=False)
    assert v.status == INFRA_ERROR
    assert "without a check" in v.reason
    # the keys whose checks ran reach the verdict (known defect not reproduced)
    res = dict(_res(PASS, [("app_exit", True, "rc=0", "")]), known_checked=["spm_unit_refclk_abort"])
    assert _result.to_verdict("S7", res, rc=0, timed_out=False).checked == {"spm_unit_refclk_abort"}
    assert _result.parse('x\nCOMBO_RESULT {"status": "PASS"}\ny\n') == {"status": "PASS"}
    assert _result.parse("COMBO_RESULT not json\n") is None
    assert _result.parse("") is None


def test_known_only_fail_is_xfail_and_new_fails():
    known = SUBAREA.known()
    v = _result.to_verdict(
        "MX4", _res(FAIL, [("summary_file_at_given_path", False, "x", "summary_output_path")]), rc=0, timed_out=False
    )
    with pytest.raises(pytest.xfail.Exception, match="summary-output-file"):
        conclude(v, known)
    v = _result.to_verdict("MX4", _res(FAIL, [("kernel_csv", False, "1/2", "")]), rc=0, timed_out=False)
    with pytest.raises(pytest.fail.Exception, match="1 new finding"):
        conclude(v, known)


class _StubNode:
    """What _case_feature_combo uses of ProfilerNode: facts, sh (skipped_programs.txt), run (the runner)."""

    def __init__(self, result: str, facts: dict):
        self.rock_dir, self.python, self.rocprofv3 = "/rock", "python3", "/rock/bin/rocprofv3"
        self.result, self._facts, self.runs, self.kfd_leftovers = result, facts, [], []

    def facts(self):
        return self._facts

    def sh(self, command, timeout=300.0):
        from framework.common.helpers import ExecutionResult

        if command.startswith("cat ") and "skipped_programs.txt" in command:
            return ExecutionResult(exit_code=0, stdout="hipfile_roundtrip: include/hipfile.h not found\n", stderr="")
        return ExecutionResult(exit_code=1, stdout="", stderr="")

    def run(self, argv, **kw):
        from tests.common.profiler.node import RunResult

        self.runs.append((list(argv), kw))
        return RunResult(rc=0, output=f"[x] log line\n{self.result}\n", timed_out=False, duration=1.0)


def test_case_module_builds_the_spec_and_reads_the_result(monkeypatch):
    from tests.e2e.profiler._context import CaseContext
    from tests.e2e.profiler.combinations import _case_feature_combo as cfc

    by = {c.combo: c for c in CASES}
    line = _result.RESULT_MARKER + json.dumps(_res(UNSUPPORTED, reason="hipFILE_not_in_this_ROCm_tree"))
    node = _StubNode(line, {"rocr_visible_devices": "3"})
    ctx = CaseContext(
        case=by["MX14"],
        node=node,
        work="/w",
        src="/s",
        binaries={},
        hw_loader=lambda: {"gfx": "gfx942", "wave_size": 64, "counters": ["SQ_WAVES"], "pcs_methods": ["host_trap"]},
        staged={"drivers": "/n/drivers"},
        build_dir="/b",
    )
    monkeypatch.setenv("ROCM_TEST_PROFILER_TRACE_PROCESSOR", "/t/tp")
    monkeypatch.delenv("ROCM_TEST_PROFILER_LAMMPS", raising=False)
    monkeypatch.setenv("ROCM_TEST_PROFILER_MPIRUN", "/opt/ompi5/bin/mpirun")
    monkeypatch.setenv("ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN", "/usr/bin/mpirun")
    v = cfc.run(ctx)
    assert v.status == UNSUPPORTED
    assert v.reason == "hipFILE_not_in_this_ROCm_tree"
    argv, kw = node.runs[-1]
    assert argv[:3] == ["python3", "/n/drivers/feature_combo_run.py", "MX14"]
    assert kw["timeout"] == 5400.0
    spec = json.loads(argv[3])
    assert spec["gpus"] == [3]
    assert spec["skipped"] == {"hipfile_roundtrip": "include/hipfile.h not found"}
    assert spec["hw"] == {"gfx": "gfx942", "wave_size": 64, "pcs_methods": ["host_trap"]}
    assert spec["trace_processor"] == "/t/tp"
    assert "lammps" not in spec
    assert (spec["mpirun"], spec["rocshmem_mpirun"]) == ("/opt/ompi5/bin/mpirun", "/usr/bin/mpirun")
    assert spec["risky_allowed"] is False
    assert spec["test"] == "rpo_324_feature_combo_MX14"


# ------------------------------------------------------------------------------------------------ 310


def test_310_plan_matches_the_source_script():
    order, pick = mgpu.plan(list(range(8)), 1)
    ref = list(range(8))
    import random

    random.Random(1).shuffle(ref)  # nosec B311 - the GPU order the case uses, not security
    n = len(ref)
    assert order == ref
    assert pick == sorted({ref[min(1, n - 1)], ref[n // 2], ref[-1]})[: min(3, n - 1)]
    assert len(pick) == 3
    assert mgpu.plan([0, 1], 1)[1] == sorted({mgpu.plan([0, 1], 1)[0][1]})[:1]


class _Stub310:
    """CaseContext stand-in for the 310 case module: every combination exits 0, combo_check reports *bad* per name."""

    def __init__(self, bad: dict[str, str], gpus: str = "0,1,2,3,4,5,6,7"):
        self.case = CASES[0]
        self.binaries = {"combo_mgpu": "/b/combo_mgpu"}
        self.rocprofv3 = "/rock/bin/rocprofv3"
        self.staged = {"drivers": "/n/drivers"}
        self.bad, self.gpus, self.runs, self.removed = bad, gpus, [], []
        self._last = ""

    def facts(self):
        return {"euid": 0, "rocr_visible_devices": self.gpus}

    def hw(self):
        return {
            "gfx": "gfx942",
            "wave_size": 64,
            "counters": ["SQ_WAVES", "GRBM_GUI_ACTIVE"],
            "pcs_methods": ["host_trap"],
            "spm": True,
            "att": True,
            "se_count": 32,
            "se_per_xcc": 4,
        }

    def path(self, *parts):
        return "/w/" + "/".join(parts)

    @property
    def work(self):
        return "/w"

    def run(self, argv, **kw):
        from tests.common.profiler.node import RunResult

        self.runs.append((list(argv), kw))
        name = next((a.split("/")[-1] for a in argv if a.startswith("/w/")), "no_profiler")
        self._last = name
        refused = name.startswith("R")
        return RunResult(
            rc=1 if refused else 0,
            output="[rocprofv3] Fatal error: SPM feature cannot be enabled\n" if refused else "DONE gpus=8 ok=1\n",
            timed_out=False,
            duration=1.0,
        )

    def tool(self, script, *args, base=None, **kw):
        return f"x=1 bad={self.bad.get(self._last, '-')}"

    def sh(self, command, timeout=300.0):
        return None

    def rm(self, *paths):
        self.removed += paths

    def log(self, msg):
        pass


def test_310_case_runs_every_combination_and_maps_known_defects():
    ctx = _Stub310({"K1_traces_counters_att": "pmc_dispatch_count"})
    v = mgpu.run(ctx)
    assert v.status == FAIL
    assert [(f.check, f.known) for f in v.findings] == [
        ("K1_traces_counters_att:pmc_dispatch_count", "pmc_first_launch_only")
    ]
    names = [kw["label"] for _, kw in ctx.runs]
    assert names == ["no_profiler", *[c[0] for c in mgpu.combos(8, [0], 1, "", "")], *[r[0] for r in mgpu.REFUSALS]]
    order, sel = mgpu.plan(list(range(8)), 1)
    for _argv, kw in ctx.runs:
        assert kw["env"] == {"ROCR_VISIBLE_DEVICES": ",".join(map(str, order))}
    k1 = ctx.runs[1][0]
    assert k1[:1] == ["/rock/bin/rocprofv3"]
    assert ["--att-gpu-index", ",".join(map(str, sel))] == k1[
        k1.index("--att-gpu-index") : k1.index("--att-gpu-index") + 2
    ]
    assert k1[k1.index("--att-shader-engine-mask") + 1] == "0x11111111"
    assert k1[-4:] == ["/b/combo_mgpu", "2432", "2000", "0"]
    assert len(ctx.removed) == 4
    v = mgpu.run(_Stub310({}))
    assert v.status == PASS
    v = mgpu.run(_Stub310({}, gpus="0"))
    assert v.status == UNSUPPORTED


def test_310_combos_and_classification():
    names = [c[0] for c in mgpu.combos(8, [1, 4, 6], 9728, "0x11111111", "0xffffffff")]
    assert names == [
        "K1_traces_counters_att",
        "K1b_counters_att_iteration_range",
        "K2_att_selection_params",
        "K3_att_perfcounters",
        "K4_att_nodetail_buffer",
        "K5_selected_regions",
        "K6_pc_sampling_traces",
        "K7_spm_traces",
    ]
    k1 = mgpu.combos(8, [1, 4, 6], 9728, "0x11111111", "0xffffffff")[0]
    assert k1[2]["launches"] == 144
    assert k1[2]["waves"] == 9728
    assert "--att-gpu-index" in k1[3]
    assert "1,4,6" in k1[3]
    assert mgpu.combo_bad("K1", 0, "DONE gpus=8 ok=1", "x bad=-") == []
    assert mgpu.combo_bad("K1", 134, "", "x bad=pmc_dispatch_count") == ["K1_rc134", "K1:pmc_dispatch_count"]
    assert mgpu.refusal_bad("R1", 0, "") == ["R1_rc0"]
    assert mgpu.refusal_bad("R1", 1, "") == ["R1_no_message"]
    assert mgpu.refusal_bad("R1", 1, "[rocprofv3] Fatal error: SPM feature cannot be enabled along with pmc") == []
    assert mgpu.refusal_bad("R1", 1, "warning: cannot be enabled") == ["R1_no_message"]
    got = dict(
        mgpu.classify(
            [
                "K1_traces_counters_att:pmc_dispatch_count",
                "K5_selected_regions:pmc_dispatch_count",
                "K7_spm_traces:spm_missing_in_csv",
                "K2_att_selection_params:att_agents",
            ]
        )
    )
    assert got == {
        "K1_traces_counters_att:pmc_dispatch_count": "pmc_first_launch_only",
        "K5_selected_regions:pmc_dispatch_count": "pmc_first_launch_only",
        "K7_spm_traces:spm_missing_in_csv": "spm_output_rocpd_only",
        "K2_att_selection_params:att_agents": None,
    }
    got = dict(mgpu.classify(["K1_traces_counters_att:pmc_dispatch_count", "K1b_counters_att_iteration_range_rc1"]))
    assert got["K1_traces_counters_att:pmc_dispatch_count"] is None
    assert collections.Counter(
        k for _, k in mgpu.classify(["K1_traces_counters_att:pmc_dispatch_count,pmc_values"])
    ) == {None: 1}


def _kfd_nodes(root: pathlib.Path) -> None:
    """Node 0 CPU, nodes 1 and 2 GPUs; node 1 is outside the container's device cgroup (EPERM)."""
    for n, simd in ((0, 0), (1, 1216), (2, 1216)):
        (root / str(n)).mkdir()
        (root / str(n) / "properties").write_text(f"simd_count {simd}\nnum_xcc 8\narray_count 32\nlocation_id {n}\n")
        (root / str(n) / "gpu_id").write_text(f"{100 + n}\n")


def test_node_gpus_skips_nodes_the_container_cannot_read(monkeypatch, tmp_path):
    _kfd_nodes(tmp_path)
    real = pathlib.Path.read_text

    def read_text(self, *a, **kw):
        if self.parent == tmp_path / "1":
            raise PermissionError(1, "Operation not permitted", str(self))
        return real(self, *a, **kw)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(fc.profiler_node, "KFD_TOPOLOGY", tmp_path)  # the node helper's gpu_nodes() reads it
    gpus = fc.node_gpus()
    assert [(g["index"], g["node"], g["gpu_id"]) for g in gpus] == [(0, 2, 102)]
    assert fc.UNREADABLE_NODES == [1]
    monkeypatch.setattr(fc, "GPUS", gpus)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    assert fc.gpu_gate() is None
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
    status, why = fc.gpu_gate()
    assert status == INFRA_ERROR
    assert why.startswith("GPU_1_not_visible_in_the_KFD_topology_of_this_container(1_readable_GPU_nodes,")
    monkeypatch.setattr(fc, "GPUS", [])
    monkeypatch.setattr(fc, "UNREADABLE_NODES", [])
    assert fc.gpu_gate() == ("UNSUPPORTED", "no_GPU")


def test_workload_library_path_keeps_the_inherited_entries(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/py/3.12/lib:/r/lib")
    assert fc.library_path("/r/lib/llvm/lib", "/r/lib") == "/r/lib/llvm/lib:/r/lib:/py/3.12/lib"
    monkeypatch.delenv("LD_LIBRARY_PATH")
    assert fc.library_path("/r/lib") == "/r/lib"


def test_a_profiler_that_did_not_start_is_infra_error():
    loader = "python3: error while loading shared libraries: libpython3.12.so.1.0: cannot open shared object file"
    why = fc.not_started(dict(rc=127, hung=0), f"+ rocprofv3 --kernel-trace -- omp_app\n{loader}\n")
    assert why.startswith("profiler_did_not_start(rc127:python3:_error_while_loading_shared_libraries")
    assert fc.why_status(why) == INFRA_ERROR
    assert fc.not_started(dict(rc=127, hung=0), "") == "profiler_did_not_start(rc127:no_message)"
    assert fc.not_started(dict(rc=1, hung=0), loader) == ""
    assert fc.not_started(dict(rc=134, hung=0), "") == ""


def test_mx12_and_mx8_take_their_own_mpi_launcher(tmp_path, monkeypatch):
    shm, mpi = tmp_path / "rocshmem-demo", tmp_path / "feat_app"
    shm.write_text("")
    mpi.write_text("")
    monkeypatch.setattr(fc.shutil, "which", lambda name: "/usr/bin/mpirun" if name == "mpirun" else None)
    fc.SPEC.update(programs={"rocshmem-demo": str(shm), "feat_app": str(mpi)}, mpirun="/opt/ompi5/bin/mpirun")
    assert fc.workload("rocshmem_app", 0, {})[0].expect["mpirun"] == "/usr/bin/mpirun"
    assert fc.workload("mpi_app", 0, {})[0].expect["mpirun"] == "/opt/ompi5/bin/mpirun"
    fc.SPEC["rocshmem_mpirun"] = "/opt/ompi4/bin/mpirun"
    assert fc.workload("rocshmem_app", 0, {})[0].expect["mpirun"] == "/opt/ompi4/bin/mpirun"
    monkeypatch.setattr(fc.shutil, "which", lambda name: None)
    del fc.SPEC["rocshmem_mpirun"]
    assert fc.workload("rocshmem_app", 0, {}) == (None, "mpirun_not_found(set_ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN)")
    assert fc.why_status("mpirun_not_found(set_ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN)") == BLOCKED


def test_gpu_fault_check_unverified_without_a_kernel_log(capsys):
    """A hidden kernel log makes the GPU-fault check UNVERIFIED (shown, not counted), never 'ok'."""
    ch = fc.Checks()
    ch.add("app_exit", True, "rc=0")
    ch.unverify("app_no_gpu_faults", "kernel log not readable")
    assert ch.failed() == []
    assert ch.unchecked == []
    with pytest.raises(fc.Done):
        fc.verdict(PASS, {}, ch)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith(fc.RESULT_MARKER))
    res = json.loads(line[len(fc.RESULT_MARKER) :])
    assert res["unverified"] == [["app_no_gpu_faults", "kernel log not readable"]]
    v = _result.to_verdict("MX1", res, rc=0, timed_out=False)
    assert v.status == PASS
    assert v.evidence["checks"] == ["app_exit: ok rc=0", "app_no_gpu_faults: UNVERIFIED kernel log not readable"]
    src = (DRIVERS / "feature_combo_run.py").read_text()
    assert 'ch.unverify(f"{rname}_no_gpu_faults", "kernel log not readable")' in src


# ------------------------------------------------------------------------------------------------ shared node helpers


NODE_HELPER = SUB.parents[2] / "common" / "profiler" / "node_helper"


def test_runner_uses_the_shared_node_helper_modules():
    for mod in (fc.procs, fc.privileged, fc.kernel_log):
        assert pathlib.Path(mod.__file__).resolve().parent == NODE_HELPER
    assert fc.kmark is fc.kernel_log.mark
    assert fc.own_gpu_lines is fc.kernel_log.own_lines
    assert fc.kill_group is fc.procs.kill_group
    assert fc.sudo_ok is fc.privileged.sudo_n_ok
    assert CATALOG.F is sys.modules["rocprofv3_options"].F  # one option list: the catalog re-exports it


def test_runner_run_cmd_stall_records_stacks_and_kills(tmp_path):
    r = fc.run_cmd(["sh", "-c", "echo up; sleep 30"], None, tmp_path / "x.log", timeout=60, stall=1)
    assert (r["rc"], r["hung"], r["stalled"]) == (124, 1, "no output for 1 s")
    assert r["stacks"]
    ok = fc.run_cmd(["sh", "-c", "exit 4"], None, tmp_path / "y.log", timeout=60, stall=10)
    assert (ok["rc"], ok["hung"]) == (4, 0)
    assert set(ok) >= {"wall_s", "cpu_s", "maxrss_mb"}


@pytest.mark.parametrize(
    ("rc", "text", "bad"),
    [
        (1, "[rocprofv3] Fatal error: ATT perfcounters cannot be enabled with PMC", []),
        (133, "[rocprofv3] Fatal error: --x not supported", ["K9_rc133"]),
        (1, "[rocprofv3] Fatal error: --x not supported\nDONE gpus=8 ok=0", ["K9_program_ran"]),
        (2, "Traceback", ["K9_no_message"]),
        (0, "cannot", ["K9_rc0"]),
        (124, "cannot", ["K9_rc124"]),
        (134, "cannot", ["K9_rc134"]),
    ],
)
def test_310_refusals_use_the_shared_definition(rc, text, bad):
    assert mgpu.refusal_bad("K9", rc, text) == bad

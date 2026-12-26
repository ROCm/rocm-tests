# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""pytest plugin shared by every hipFile system-test suite.

A suite's run.sh loads it with ``-p hftest.plugin``; the suite's run.ini declares
``hf_suite`` / ``hf_title``. Under the rocm-tests root configuration,
``tests/e2e/hipFile/conftest.py`` provides these hooks and fixtures instead.
"""

import os
import re
import shutil
import subprocess
import time
import warnings

import pytest

from . import envprobe, hipfile, runner, sysmon
from .report import Recorder

MARKERS = [
    "scenario(id): test-plan scenario ID (for example HF-STO-05)",
    "p1: priority 1 (must pass for any release)",
    "p2: priority 2 (important configuration or stress coverage)",
    "p3: priority 3 (extended or negative coverage)",
    "needs_fastpath: requires a fastpath-capable scratch directory",
    "needs_root: requires passwordless sudo",
    "destructive: formats NVMe namespaces from --hf-nvme-devices (safety-gated)",
    "multi_gpu(n): requires at least n GPUs",
    "external: needs infrastructure this host may not have (skipped unless configured)",
    "emulated: the scenario's hardware condition is emulated in software",
    "slow: long-running (soak / sweep)",
]


def pytest_addoption(parser):
    parser.addini("hf_suite", "Suite name used in reports", default="hipFile")
    parser.addini("hf_title", "Report title", default="")
    g = parser.getgroup("hipfile system tests")
    user = os.environ.get("USER", "user")
    g.addoption(
        "--hf-scratch",
        default=os.environ.get("HFTEST_SCRATCH", f"/tmp/hftest-{user}"),
        help="Directory on fastpath-capable storage used for test files",
    )
    g.addoption("--hf-scale", default="smoke", choices=["smoke", "full"], help="Data sizes")
    g.addoption("--hf-gpus", type=int, default=8, help="Maximum GPUs to use")
    g.addoption("--hf-results", default=None, help="Results dir (default <suite>/results/<ts>)")
    g.addoption("--hf-baseline", default=None, help="results.json of a known-good run")
    g.addoption("--hf-tolerance", type=float, default=0.15, help="Allowed KPI degradation")
    g.addoption("--hf-strict-perf", action="store_true", help="Fail on KPI regressions")
    g.addoption(
        "--hf-kernel-watch",
        default="warn",
        choices=["fail", "warn", "off"],
        help="Action on new amdgpu/kfd/nvme/AER/block-layer kernel errors during a test",
    )
    g.addoption(
        "--hf-nvme-devices",
        default=os.environ.get("HFTEST_NVME_DEVICES", ""),
        help="Comma-separated NVMe namespaces or serials that destructive tests may format",
    )
    g.addoption(
        "--hf-allow-unsafe-kernel",
        action="store_true",
        help="Allow fastpath I/O on kernels with the known DMA-mapping corruption "
        "(RHEL 9.8 / 10.2); by default every process is forced into compat mode there",
    )
    g.addoption(
        "--hf-allow-destructive",
        action="store_true",
        default=os.environ.get("HFTEST_ALLOW_DESTRUCTIVE") == "1",
        help="Enable tests marked destructive (still subject to the storage safety gate)",
    )


def pytest_configure(config):
    for m in MARKERS:
        config.addinivalue_line("markers", m)
    root = str(config.rootpath)
    runner.add_worker_dir(os.path.join(root, "workers"))
    suite = config.getini("hf_suite")
    results = config.getoption("--hf-results") or os.path.join(root, "results", time.strftime("%Y%m%d-%H%M%S"))
    baseline = config.getoption("--hf-baseline")
    if baseline and not os.path.isfile(baseline):
        raise pytest.UsageError(f"--hf-baseline {baseline}: no such file")
    bad = envprobe.known_bad_kernel()
    if bad and not config.getoption("--hf-allow-unsafe-kernel"):
        os.environ["HFTEST_FORCE_COMPAT"] = bad
    config._hf_recorder = Recorder(
        results,
        suite=suite,
        title=config.getini("hf_title") or None,
        baseline_path=config.getoption("--hf-baseline"),
        tolerance=config.getoption("--hf-tolerance"),
        strict_perf=config.getoption("--hf-strict-perf"),
    )
    os.environ["HFTEST_LOG_DIR"] = os.path.join(results, "logs")


def pytest_report_header(config):
    try:
        v = ".".join(map(str, hipfile.version()))
    except Exception as e:
        v = f"unavailable ({e})"
    osr = envprobe.os_release()
    return [
        f"hipFile {v}; ROCm {envprobe.rocm_info()['rocm_version']}; " f"{osr['pretty']} kernel {osr['kernel']}",
        f"results: {config._hf_recorder.results_dir}",
    ]


class Cfg:
    def __init__(self, config):
        self.config = config
        self.scale_name = config.getoption("--hf-scale")
        self.scratch_root = config.getoption("--hf-scratch")
        self.max_gpus = config.getoption("--hf-gpus")
        self.results_dir = config._hf_recorder.results_dir

    def opt(self, name):
        return self.config.getoption(name)

    def scale(self, smoke, full):
        return full if self.scale_name == "full" else smoke

    @property
    def nvme_devices(self):
        return [d.strip() for d in (self.opt("--hf-nvme-devices") or "").split(",") if d.strip()]


@pytest.fixture(scope="session")
def cfg(pytestconfig):
    return Cfg(pytestconfig)


def sudo_ok():
    if os.geteuid() == 0:
        return True
    try:
        return subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@pytest.fixture(scope="session")
def env_info(cfg, pytestconfig):
    os.makedirs(cfg.scratch_root, exist_ok=True)
    info = {"scale": cfg.scale_name, "scratch": cfg.scratch_root}
    probe = runner.run("probe", {"scratch": cfg.scratch_root}, mode="fastpath_strict", timeout=300, expect_ok=False)
    if os.environ.get("HFTEST_FORCE_COMPAT"):
        probe["fastpath_ok"] = False
        probe["fastpath_error"] = (
            f"kernel {envprobe.os_release()['kernel']} has the known fastpath DMA-mapping "
            "corruption; all I/O forced to compat mode (--hf-allow-unsafe-kernel overrides)"
        )
    for k in (
        "hipfile_version",
        "gpu_count",
        "gpu_name",
        "fastpath_ok",
        "fastpath_error",
        "integrity_error",
        "hip_runtime_version",
    ):
        info[k] = probe.get(k)
    osr = envprobe.os_release()
    info.update(
        {
            "os": osr["pretty"],
            "kernel": osr["kernel"],
            "rocm": envprobe.rocm_info()["rocm_version"],
            "amdgpu": envprobe.rocm_info()["amdgpu_version"],
            "scratch_fs": (envprobe.mount_of(cfg.scratch_root) or {}).get("fstype"),
            "sudo": sudo_ok(),
        }
    )
    info["gpus_used"] = min(cfg.max_gpus, probe.get("gpu_count") or 0)
    pytestconfig._hf_env = info
    return info


@pytest.fixture(scope="session")
def gpus(env_info):
    n = env_info["gpus_used"]
    if not n:
        pytest.skip("no GPUs visible")
    return list(range(n))


@pytest.fixture(scope="session")
def fastpath(env_info):
    return bool(env_info.get("fastpath_ok"))


@pytest.fixture(autouse=True)
def _requirements(request, env_info):
    node = request.node
    if node.get_closest_marker("needs_fastpath") and not env_info.get("fastpath_ok"):
        if env_info.get("integrity_error"):
            pytest.fail(
                "the environment probe's fastpath read of a freshly written file was short or "
                "returned wrong data: " + env_info["integrity_error"]
            )
        pytest.skip(f"scratch dir is not fastpath-capable: {env_info.get('fastpath_error')}")
    if node.get_closest_marker("needs_root") and not env_info.get("sudo"):
        pytest.skip("needs passwordless sudo")
    m = node.get_closest_marker("multi_gpu")
    if m and env_info.get("gpus_used", 0) < (m.args[0] if m.args else 2):
        pytest.skip(f"needs {m.args[0] if m.args else 2} GPUs, have {env_info.get('gpus_used')}")
    if node.get_closest_marker("destructive") and not request.config.getoption("--hf-allow-destructive"):
        pytest.skip("destructive storage test: pass --hf-allow-destructive and --hf-nvme-devices")


@pytest.fixture
def scratch(cfg, request):
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.name)[:80]
    path = os.path.join(cfg.scratch_root, name)
    _rmtree(path)
    os.makedirs(path)
    yield path
    if not os.path.isdir(path):
        warnings.warn(
            f"scratch directory {path} disappeared during the test; failures that mention "
            "missing files there come from the environment, not hipFile",
            stacklevel=1,
        )
    _rmtree(path)


def _rmtree(path):
    shutil.rmtree(path, ignore_errors=True)
    if os.path.exists(path) and sudo_ok():
        subprocess.run(["sudo", "-n", "rm", "-rf", "--one-file-system", path], check=False)


@pytest.fixture
def rec(request):
    m = request.node.get_closest_marker("scenario")
    sid = m.args[0] if m else "HF-??"
    r = request.config._hf_recorder.test(request.node.nodeid, sid)
    yield r
    if request.config._hf_recorder.strict_perf and r.perf_regressions:
        pytest.fail("KPI regression vs baseline:\n" + "\n".join(r.perf_regressions))


@pytest.fixture(autouse=True)
def health_watch(request):
    """Kernel-log and PCIe AER deltas around every test, recorded as findings."""
    mode = request.config.getoption("--hf-kernel-watch")
    watch = sysmon.KernelLogWatch().start() if mode != "off" else None
    aer0 = sysmon.aer_counters()
    yield
    entry = request.config._hf_recorder.entries.get(request.node.nodeid)
    aer = sysmon.aer_delta(aer0, sysmon.aer_counters())
    if aer and entry is not None:
        entry["findings"].append(f"PCIe AER counters changed during test: {aer}")
    if watch is None or not watch.available:
        return
    new = watch.new_lines()
    if not new:
        return
    text = "New kernel log errors during test:\n" + "\n".join(new[:30])
    if entry is not None:
        entry["findings"].append("Kernel log: " + "; ".join(new[:5]))
    if mode == "fail":
        pytest.fail(text)
    warnings.warn(text, stacklevel=1)


def _raise_regressions(item):
    entry = item.config._hf_recorder.entries.get(item.nodeid) or {}
    hard = [x for x in entry.get("regressions", []) if not x.startswith("KPI")]
    if hard:
        raise AssertionError("hipFile regressions:\n" + "\n".join(f"- {x}" for x in hard))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Fail a test whose body recorded product regressions (rec.regression is a soft assert),
    also when the body went on to skip."""
    try:
        result = yield
    except pytest.skip.Exception:
        _raise_regressions(item)
        raise
    _raise_regressions(item)
    return result


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    rec = item.config._hf_recorder
    entry = rec.entries.get(item.nodeid)
    if entry is None:
        m = item.get_closest_marker("scenario")
        if rep.when == "setup" and not rep.passed and m:
            entry = rec.test(item.nodeid, m.args[0]).data
        else:
            return
    if rep.when == "teardown":
        if rep.failed:
            msg = str(call.excinfo.value).strip() if call.excinfo else "teardown failed"
            entry["regressions"].append(f"Teardown failed: {(msg.splitlines() or [''])[0][:300]}")
            if entry.get("outcome") in (None, "passed"):
                entry["outcome"] = "error"
        return
    if rep.when == "call" or (rep.when == "setup" and rep.outcome != "passed"):
        entry["outcome"] = rep.outcome
        em = item.get_closest_marker("emulated")
        if em and not entry.get("emulated"):
            entry["emulated"] = em.args[0] if em.args else "hardware condition emulated in software"
        if hasattr(rep, "wasxfail"):
            entry["outcome"] = "xfailed" if rep.skipped else "xpassed"
            entry["findings"].append(f"Known issue ({entry['outcome']}): {rep.wasxfail}")
        elif rep.skipped:
            lr = rep.longrepr
            entry["skip_reason"] = lr[2] if isinstance(lr, tuple) and len(lr) == 3 else str(lr)
        elif rep.outcome == "failed":
            msg = str(call.excinfo.value).strip() if call.excinfo else ""
            if not msg.startswith("hipFile regressions:"):
                where = str(rep.longrepr).splitlines()[-1][:200] if rep.longrepr else "failed"
                first = (msg.splitlines() or [""])[0][:300]
                phase = "Setup" if rep.when == "setup" else "Test"
                entry["regressions"].append(
                    f"{phase} failed: {first} ({where})" if first else f"{phase} failed: {where}"
                )


def pytest_sessionfinish(session, exitstatus):
    recorder = getattr(session.config, "_hf_recorder", None)
    if not recorder or not recorder.entries:
        return
    recorder.write(getattr(session.config, "_hf_env", {}))
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    if tr:
        tr.write_line(f"hipFile results: {recorder.results_dir}/summary.md")

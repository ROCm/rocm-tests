# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Controller-side access to the node-side helper (``node_helper/profiler_node.py``) through the test's executor.

``ProfilerNode`` stages the helper on the execution node (SSH: ``upload_tree``; local: in place), runs each command
under the helper's ``run`` wrapper (own session, group kill on timeout, KFD wait) with the environment and working
directory as quoted prefixes, and parses the helper's ``PROFILER_NODE_RESULT`` line.

Stalls: a run with ``stall=S`` is stopped by the node wrapper after S s without output, exactly like a time-out (thread
stacks first with ``stacks_on_timeout``, group kill, rc 124); the result carries ``stalled`` and the node records the
stall in ``stalls``. The case decides what a stall means (a known hang by its stacks, a finding of its own) and marks it
handled with ``claim_stall``; the area's runner turns every stall left unhandled into a ``HUNG`` finding. A helper
subcommand or node-side driver called with a stall runs under the same wrapper. A controller-side watcher stays as a
backstop (stall + BACKSTOP_MARGIN_S) for a wrapper that stops answering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import pathlib
import re
import shlex

import pytest

from framework.common.helpers import ExecutionResult
from tests.common.profiler.command import cd_prefix, env_prefix, join
from tests.common.profiler.run import run_watched

MARKER = "PROFILER_NODE_RESULT "
HELPER_DIR = pathlib.Path(__file__).resolve().parent / "node_helper"
# HIP applies these on top of ROCR_VISIBLE_DEVICES, so any value but 0 would hide the GPU the framework selected
GPU_SELECTION_UNSET = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
# exit status 126/127 plus one of these: the program never ran (loader, exec or lookup failure), nothing to judge
# the wrapper prints a line when it stops a run and before each stack capture (gdb may take 40 s per process, sudo
# first), so its own silence past this margin means the wrapper itself no longer answers
BACKSTOP_MARGIN_S = 600.0
NODE_HELPER_ENV = "ROCM_TEST_PROFILER_NODE_HELPER"  # staged node_helper directory, for node-side drivers' imports
NOT_STARTED_RE = re.compile(
    r"error while loading shared libraries|: command not found|cannot execute|Exec format error|No such file or "
    r"directory|Permission denied"
)


def library_path(rock_dir: str, inherited: str = "", *, compiler_runtime: bool = True) -> str:
    """LD_LIBRARY_PATH for node commands: ``<rock>/lib`` (and ``<rock>/lib/llvm/lib`` with *compiler_runtime*) first,
    then the inherited entries in their order. The inherited part must stay: an interpreter such as a CI's Python may
    find its own ``libpython`` only through it, and rocprofv3 and amd-smi are Python scripts."""
    head = [f"{rock_dir}/lib"] + ([f"{rock_dir}/lib/llvm/lib"] if compiler_runtime else [])
    rest = [p for p in inherited.split(":") if p and p not in head]
    return ":".join(dict.fromkeys([*head, *rest]))


def not_started(rc: int, output: str, error: str = "") -> str:
    """Why a command never ran (its first loader, exec or lookup message), '' when it ran."""
    if rc not in (126, 127):
        return ""
    return next((ln.strip()[:300] for ln in f"{error}\n{output}".splitlines() if NOT_STARTED_RE.search(ln)), "")


def parse_result(stdout: str) -> tuple[str, dict | None]:
    """(command output, result dict) split at the helper's last result line; dict is None without one."""
    i = stdout.rfind("\n" + MARKER)
    if i < 0 and stdout.startswith(MARKER):
        i = -1
    elif i < 0:
        return stdout, None
    line = stdout[i + 1 :].split("\n", 1)[0]
    try:
        return stdout[: max(i, 0)], json.loads(line[len(MARKER) :])
    except ValueError:
        return stdout, None


def stage_dir(target_executor, local_dir: str | pathlib.Path) -> str:
    """Path of *local_dir* on the execution node: uploaded for SSH executors, the local path otherwise."""
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return str(executor.upload_tree(str(local_dir)))
    return str(local_dir)


@dataclass(frozen=True)
class RunResult:
    """One command run under the node-side wrapper."""

    rc: int
    output: str
    timed_out: bool
    duration: float
    scan: dict | None = None
    kfd_leftover: tuple[int, ...] = ()
    pids: tuple[int, ...] = ()
    raw: dict = field(default_factory=dict)
    stacks: tuple[dict, ...] = ()  # with stacks_on_timeout: the live processes' stacks at a time-out (node stacks.py)
    stalled: str = ""  # why the wrapper stopped a stalled run ("no output for S s"); timed_out is then True too
    label: str = ""


@dataclass
class Stall:
    """A run the node wrapper (or, as a backstop, the controller) stopped for lack of output."""

    label: str
    why: str
    stacks: tuple[dict, ...] = ()
    handled: bool = False

    def detail(self) -> str:
        """The stall and what its stacks show, for a finding."""
        if not self.stacks:
            return f"{self.why}; thread stacks not recorded (stacks_on_timeout not set for this run)"
        hit = next((r for r in self.stacks if r.get("child") and r.get("fork_handler")), None)
        if hit:
            return f"{self.why}; child {hit['pid']} is in rocprofiler-sdk's fork handler: {hit['file']}"
        got = [r for r in self.stacks if not r.get("note")]
        if got:
            return f"{self.why}; stacks: " + ", ".join(str(r.get("file")) for r in got)
        return f"{self.why}; stack not captured: " + "; ".join(sorted({str(r.get("note")) for r in self.stacks}))


class ProfilerNode:
    """Runs helper subcommands and wrapped commands on the test's GPU node."""

    def __init__(
        self,
        target_executor,
        *,
        rock_dir: str,
        ld_library_path: str,
        log_dir: str | pathlib.Path,
        python: str = "python3",
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self.executor = target_executor
        self.rock_dir = rock_dir
        self.python = python
        self.helper_dir = stage_dir(target_executor, HELPER_DIR)
        self.helper = self.helper_dir + "/profiler_node.py"
        self.base_env = {
            "LD_LIBRARY_PATH": ld_library_path,
            "ROCM_PATH": rock_dir,
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
            NODE_HELPER_ENV: self.helper_dir,
            **(extra_env or {}),
        }
        self.path_prepend = [f"{rock_dir}/bin"]
        self.log_dir = pathlib.Path(log_dir)
        self.rocprofv3 = f"{rock_dir}/bin/rocprofv3"
        self._facts: dict | None = None
        self._ptrace: dict | None = None
        self._n = 0
        self.kfd_leftovers: list[tuple[str, tuple[int, ...]]] = []  # (label, pids) of runs whose processes kept the GPU
        self.leftover_check = ""  # how the last run's leftover check could be made (kfd_sysfs, or why it was not)
        self.not_started: list[tuple[str, int, str]] = []  # (label, rc, message) of commands that never ran
        self.stalls: list[Stall] = []  # runs stopped for lack of output (see the module docstring)

    # ------------------------------------------------------------ plumbing

    def prefix(
        self,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        unset: Iterable[str] = (),
        make_cwd: bool = False,
    ) -> str:
        env = dict(env or {})
        merged = {**self.base_env, **env}
        drop = [k for k in (*GPU_SELECTION_UNSET, *unset) if k not in env]
        for k in drop:
            merged.pop(k, None)
        mk = f"mkdir -p {shlex.quote(cwd)} && " if cwd and make_cwd else ""
        return mk + (cd_prefix(cwd) if cwd else "") + "exec " + env_prefix(merged, drop)

    def helper_cmd(self, sub: str, args: Sequence[str], **prefix_kw) -> str:
        pp = [x for d in self.path_prepend for x in ("--path-prepend", d)]
        return self.prefix(**prefix_kw) + join([self.python, self.helper, *pp, sub, *args])

    def _label(self, label: str | None) -> str:
        self._n += 1
        return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{self._n:03d}_{label or 'cmd'}")

    def _exec(self, command: str, *, timeout: float, stall: float | None, label: str) -> tuple[ExecutionResult, str]:
        """(result, why the controller-side backstop stopped it or ''). With a stall limit the command is watched for
        output; the node wrapper stops a stalled run itself, so the watcher allows BACKSTOP_MARGIN_S more."""
        if stall:
            w = run_watched(
                self.executor,
                command,
                timeout=timeout + BACKSTOP_MARGIN_S,
                stall=stall + BACKSTOP_MARGIN_S,
                log_path=str(self.log_dir / f"{label}.log"),
                label=label,
            )
            return w.result, w.stopped
        return self.executor.run(command, timeout=timeout), ""

    def _record_stall(self, label: str, why: str, stacks: Iterable[dict] = ()) -> Stall:
        st = Stall(label, why, tuple(stacks))
        self.stalls.append(st)
        return st

    def claim_stall(self, run: RunResult | str) -> None:
        """Mark the stall of *run* (a RunResult or its label) handled by the case: the runner adds no HUNG finding."""
        label = run.label if isinstance(run, RunResult) else run
        for st in self.stalls:
            if st.label == label:
                st.handled = True

    def unhandled_stalls(self) -> list[Stall]:
        return [st for st in self.stalls if not st.handled]

    def call(
        self,
        sub: str,
        args: Sequence[str] = (),
        *,
        timeout: float = 300.0,
        stall: float | None = None,
        label: str | None = None,
        **prefix_kw,
    ) -> tuple[str, dict]:
        """Run a helper subcommand; returns (its other output, result dict). A missing result line fails the test.
        With a stall limit, a subcommand other than ``run`` runs under the wrapper (``run --stall``) and its own result
        line is returned; a stalled one returns {rc: 124, timed_out, stalled, error} and is recorded in ``stalls``."""
        lbl = self._label(label or sub)
        wrapped = bool(stall) and sub != "run"
        if wrapped:
            pp = [x for d in self.path_prepend for x in ("--path-prepend", d)]
            args = [
                "--timeout",
                str(timeout),
                "--stall",
                str(stall),
                "--no-kfd-check",
                "--inner-result",
                "--",
                self.python,
                self.helper,
                *pp,
                sub,
                *args,
            ]
            sub, timeout = "run", timeout + 300.0
        r, stopped = self._exec(self.helper_cmd(sub, args, **prefix_kw), timeout=timeout, stall=stall, label=lbl)
        out, res = parse_result(r.stdout)
        if res is None and stopped:
            why = f"{stopped} (controller backstop: the node wrapper did not answer)"
            self._record_stall(lbl, why)
            return r.stdout, {"rc": 124, "timed_out": True, "stalled": why, "error": f"stalled: {why}", "label": lbl}
        if res is None:
            pytest.fail(
                f"profiler node helper '{sub}' gave no result (exit={r.exit_code}):\n"
                f"stdout: {r.stdout[-3000:]}\nstderr: {r.stderr[-2000:]}"
            )
        if wrapped:
            if res.get("stalled"):
                self._record_stall(lbl, str(res["stalled"]), res.get("stacks") or ())
                return out, {
                    "rc": 124,
                    "timed_out": True,
                    "stalled": res["stalled"],
                    "error": f"stalled: {res['stalled']}",
                    "label": lbl,
                }
            inner_out, inner = parse_result(out)
            if inner is None:
                pytest.fail(f"profiler node helper '{args[-1] if args else sub}' gave no result:\n{out[-3000:]}")
            return inner_out, inner
        res.setdefault("label", lbl)
        return out, res

    # ------------------------------------------------------------ commands

    def run(  # noqa: C901 - one option per wrapper flag
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        timeout: float,
        env: Mapping[str, str] | None = None,
        unset: Iterable[str] = (),
        no_core: bool = True,
        scan: str | None = None,
        scan_opts: dict | None = None,
        rm: Iterable[str] = (),
        log: str | None = None,
        kfd_wait: float = 30.0,
        stall: float | None = None,
        label: str | None = None,
        stderr_after: bool = False,
        make_cwd: bool = False,
        keep_stragglers: bool = False,
        stacks_on_timeout: bool = False,
        as_root: bool = False,
    ) -> RunResult:
        """Run argv in cwd under the wrapper: wall *timeout* (rc 124, process group killed), optional stall watcher,
        then scan an output directory and remove paths on the node (kept with ROCM_TEST_PROFILER_KEEP_OUTPUTS=1).
        stderr_after: the output is the command's stdout followed by its stderr instead of the two interleaved;
        make_cwd: create cwd first; keep_stragglers: leave processes the command left behind running (the caller
        inspects and removes them); stacks_on_timeout: record the thread stacks of the run's live processes before a
        time-out kill (``RunResult.stacks``; the texts follow the output); stall: the wrapper stops the run after that
        many seconds without output, as a time-out (``RunResult.stalled``, recorded in ``stalls``); as_root: run argv as
        root (root or passwordless sudo) with the base environment, PATH, ROCR_VISIBLE_DEVICES and the keys of *env*
        passed by name and nothing else; without root access the run does not start (rc 126, ``not_started``)."""
        args = ["--timeout", str(timeout), "--kfd-wait", str(kfd_wait)]
        if stall:
            args += ["--stall", str(stall)]
        if as_root:
            keys = sorted({*self.base_env, *(env or {})})
            args += ["--as-root", "--root-env", ",".join(keys)]
        if keep_stragglers:
            args.append("--keep-stragglers")
        if stacks_on_timeout:
            args.append("--stacks-on-timeout")
        if no_core:
            args.append("--no-core")
        if stderr_after:
            args.append("--stderr-after")
        if log:
            args += ["--log", log]
        if scan:
            args += ["--scan", scan, "--scan-opts", json.dumps(scan_opts or {})]
        for p in rm:
            args += ["--rm", p]
        lbl = label or str(argv[0])
        out, res = self.call(
            "run",
            [*args, "--", *argv],
            timeout=timeout + kfd_wait + 180 + (300 if stacks_on_timeout else 0),
            stall=stall,
            label=lbl,
            cwd=cwd,
            env=env,
            unset=unset,
            make_cwd=make_cwd,
        )
        if "error" in res and "rc" not in res:
            pytest.fail(f"profiler node helper could not run {argv[0]}: {res['error']}")
        if res.get("kfd_leftover"):
            self.kfd_leftovers.append((lbl, tuple(res["kfd_leftover"])))
        self.leftover_check = str(res.get("kfd_leftover_check", ""))
        why = not_started(int(res.get("rc", -1)), out, str(res.get("error", "")))
        if why:
            self.not_started.append((lbl, int(res["rc"]), why))
        stalled = str(res.get("stalled") or "")
        if stalled and not any(st.label == res["label"] for st in self.stalls):
            self._record_stall(str(res["label"]), stalled, res.get("stacks") or ())
        return RunResult(
            rc=int(res.get("rc", -1)),
            output=out,
            timed_out=bool(res.get("timed_out")),
            duration=float(res.get("duration", 0.0)),
            scan=res.get("scan"),
            kfd_leftover=tuple(res.get("kfd_leftover", ())),
            pids=tuple(res.get("pids", ())),
            raw=res,
            stacks=tuple(res.get("stacks", ())),
            stalled=stalled,
            label=str(res.get("label", lbl)),
        )

    def sh(self, command: str, *, timeout: float = 300.0, cwd: str | None = None) -> ExecutionResult:
        """A plain shell command with the base environment (for mkdir, chmod, cleanup)."""
        pre = (cd_prefix(cwd) if cwd else "") + env_prefix(self.base_env, GPU_SELECTION_UNSET)
        return self.executor.run(pre + "sh -c " + shlex.quote(command), timeout=timeout)

    def mkdtemp(self, tag: str) -> str:
        """A fresh directory on the node for one test (removed by the caller)."""
        r = self.executor.run(f"mktemp -d -t {shlex.quote('rocm-test-profiler-' + tag + '.XXXXXX')}", timeout=60)
        if not r.ok or not r.stdout.strip():
            pytest.fail(f"cannot create a work directory on the node: {r.stderr[-500:]}")
        return r.stdout.strip().splitlines()[-1]

    def facts(self) -> dict:
        """euid, glibc, clock gap, kernel, sudo_n, hostname, ROCR_VISIBLE_DEVICES, rocprofv3 paths (cached)."""
        if self._facts is None:
            self._facts = self.call("facts", timeout=180)[1]
        return self._facts

    def klog(self, since: float | None = None) -> dict:
        """Kernel log: {readable, mark (time stamp of the last line)} and, with since, the lines logged after it."""
        return self.call("klog", [] if since is None else ["--since", str(since)], timeout=300)[1]

    def refresh_facts(self) -> dict:
        """facts() read again (after a step that changes them, such as a host suspend)."""
        self._facts = None
        return self.facts()

    def gpu_procs(self, exclude: Iterable[int] = ()) -> dict:
        return self.call("gpu-procs", [x for p in exclude for x in ("--exclude", str(p))], timeout=300)[1]

    def ptrace_probe(self) -> dict:
        """Whether rocprofv3 --attach can ptrace a running process on the node (node_helper attach_session.ptrace_probe:
        permitted, errno, ptrace_scope, cap_sys_ptrace, reason); cached."""
        if self._ptrace is None:
            self._ptrace = self.call("ptrace-probe", timeout=300)[1]
        return self._ptrace

    def stacks_selftest(self) -> dict:
        """Whether gdb can take a backtrace on the node (node_helper stacks.selftest: a sleeping child of the helper):
        {available, reason, context, note, frames}."""
        return self.call("stacks-selftest", timeout=180)[1]

    def trace_processor(self, download: bool = True) -> dict:
        """The pinned Perfetto trace processor on the node (node_helper trace_processor.provision):
        {path, source, version, reason}."""
        return self.call("trace-processor", [] if download else ["--no-download"], timeout=300)[1]

    def ptrace_denied(self) -> str:
        """Why no rocprofv3 attach can work on this node ('' when it can or the probe could not tell)."""
        return str(self.ptrace_probe().get("reason") or "")

    def spm_budget(self, action: str = "take", note: str = "") -> dict:
        """The per-boot SPM session budget (node_helper spm_budget.py), shared by every case that starts SPM sessions:
        take one session (``ok`` False when it is used up), exhaust it, or count; {ok, count, max, file,
        container_local} plus ``error`` when the budget file cannot be written (another user created it; ok is False
        then). ``container_local`` True: the count covers only this container (default /tmp path in a container),
        not earlier jobs on the same boot."""
        args = [action, *(["--note", note] if note else [])]
        return self.call("spm-budget", args, timeout=120, label=f"spm_budget_{action}")[1]

    def attach_session(
        self, spec: dict, *, timeout: float, stall: float | None = None, label: str | None = None
    ) -> dict:
        """Node-side attach session (attach_session.run_with_attach); spec: cmd, dir, opts, env_set, env_unset, ..."""
        spec = {"rocprofv3": self.rocprofv3, **spec, "timeout": timeout}
        return self.call(
            "attach-session", ["--spec", json.dumps(spec)], timeout=timeout + 600, stall=stall, label=label or "attach"
        )[1]

    def python_script(
        self,
        script: str,
        args: Sequence[str],
        *,
        timeout: float,
        stall: float | None = None,
        label: str | None = None,
        cwd: str | None = None,
    ) -> tuple[str, dict]:
        """Run a staged node-side driver script (with the ROCm bin directory first on PATH) that prints a
        PROFILER_NODE_RESULT line."""
        return self.call(
            "exec",
            ["--", self.python, script, *args],
            timeout=timeout,
            stall=stall,
            label=label or pathlib.Path(script).stem,
            cwd=cwd,
        )

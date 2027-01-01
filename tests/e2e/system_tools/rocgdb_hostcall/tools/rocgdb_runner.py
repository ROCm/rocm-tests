# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Runs hostcall_printf under ROCgdb on the GPU node and prints one JSON report line.

Three sessions: a breakpoint on the kernel printf, a SIGINT sent to the program while it prints, and
the ROCgdb ``interrupt`` command typed while it prints. No session is retried.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import node_state as node  # pylint: disable=wrong-import-position
import session_checks as sc  # pylint: disable=wrong-import-position

RESULT_PREFIX = "ROCGDB_HOSTCALL_RESULT "
SMALL = (64, 3)  # workgroups, launches: probes and the breakpoint session
LARGE = (32768, 2)  # long enough that a stop after TRIGGER_LINES lands inside the first launch
TRIGGER_LINES = 1000
STOP_HOLD = 2
STOP_WAIT = 60
SESSION_TIMEOUT = 300
PROBE_TIMEOUT = 120

# The switch that places the AQL queue ring buffer, and the value the runtime must then log.
MODE_ENV = {"default": {}, "device": {"DEBUG_CLR_AQL_DEV_QUEUE": "1"}, "system": {"DEBUG_CLR_AQL_DEV_QUEUE": "0"}}
MODE_RING = {"default": None, "device": 1, "system": 0}
# Removed from the inherited environment, so only the mode under test decides the ring buffer and the log.
CLEARED_ENV = ("DEBUG_CLR_AQL_DEV_QUEUE", "AMD_LOG_LEVEL", "AMD_LOG_LEVEL_FILE")


class Runner:
    """State of one run: paths, the environment, and the processes it started."""

    def __init__(self, args: argparse.Namespace, work: pathlib.Path) -> None:
        self.args = args
        self.work = work
        self.binary = os.path.realpath(args.binary)
        self.rocm = os.path.realpath(args.rocm)
        self.env = {k: v for k, v in os.environ.items() if k not in CLEARED_ENV}
        self.bdf = ""
        self.procs: list[subprocess.Popen] = []
        self.checks: list[dict] = []
        self.excerpts: dict[str, str] = {}

    # ---- processes ----
    def spawn(
        self, command: list[str], log: pathlib.Path, limit: int, env: dict, stdin: int = subprocess.DEVNULL
    ) -> subprocess.Popen:
        """Start a command in its own session. ``timeout`` bounds it even if this runner is killed."""
        with open(log, "wb") as out:
            proc = subprocess.Popen(  # pylint: disable=consider-using-with
                ["timeout", "-k", "10", str(limit), *command],
                stdin=stdin,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        self.procs.append(proc)
        return proc

    def leftovers(self) -> list[int]:
        """PIDs still running the test program."""
        found = []
        for entry in pathlib.Path("/proc").glob("[0-9]*"):
            try:
                if os.readlink(entry / "exe") == self.binary:
                    found.append(int(entry.name))
            except OSError:
                continue
        return found

    def stop_all(self) -> None:
        """Kill every debugger and test program of this run that is still alive."""
        for proc in self.procs:
            if proc.poll() is None:
                _kill_group(proc)
                proc.wait()
        for pid in self.leftovers():
            _signal(pid, signal.SIGKILL)

    # ---- program without a debugger ----
    def probe(self, tag: str, mode: str) -> tuple[sc.Checks, list[int], str]:
        """Run the program alone. Returns its checks, the ring buffer values logged, and its PCI address."""
        log = self.work / f"{tag}.log"
        runtime_log = self.work / f"{tag}.runtime"
        env = {**self.env, **MODE_ENV[mode], "AMD_LOG_LEVEL": "3", "AMD_LOG_LEVEL_FILE": str(runtime_log)}
        returncode = self.spawn([self.binary, *map(str, SMALL)], log, PROBE_TIMEOUT, env).wait()
        lines = _read(log)
        checks = sc.Checks(tag)
        checks.add("exit code", returncode == 0, f"exit code {returncode}")
        sc.check_output(checks, lines, *SMALL)
        bdf = sc.find_start(lines)[1]
        if self.bdf:
            checks.add("GPU placement", bdf == self.bdf, f"ran on {bdf or 'unknown'}, expected {self.bdf}")
        if not _passed(checks):
            self.excerpts[tag] = _excerpt(lines)
        return checks, self.ring_values(runtime_log), bdf

    @staticmethod
    def ring_values(runtime_log: pathlib.Path) -> list[int]:
        """Distinct ring buffer values in the runtime logs of one process (the runtime appends _<pid>)."""
        text = "\n".join("\n".join(_read(path)) for path in runtime_log.parent.glob(runtime_log.name + "_*"))
        return sorted({int(value) for value in re.findall(r"device_mem_ring_buf (\d+)", text)})

    # ---- ROCgdb sessions ----
    def gdb_command(self, options: list[str], setup: list[str], script: list[str], size: tuple[int, int]) -> list[str]:
        """ROCgdb command line that debugs the program with the given commands."""
        commands = ["set pagination off", "set confirm off", *setup, *script]
        flags = [part for command in commands for part in ("-ex", command)]
        return [f"{self.rocm}/bin/rocgdb", "-nx", *options, *flags, "--args", self.binary, *map(str, size)]

    def session(self, kind: str) -> None:
        """Run one ROCgdb session, judge it, and check that the program is gone afterwards."""
        log = self.work / f"{kind}.log"
        runtime_log = self.work / f"{kind}.runtime"
        # Set inside ROCgdb, so the variables reach the program and not the debugger.
        program_env = {**MODE_ENV[self.args.mode], "AMD_LOG_LEVEL": "3", "AMD_LOG_LEVEL_FILE": str(runtime_log)}
        setup = [f"set environment {name} {value}" for name, value in program_env.items()]
        size = SMALL if kind == "breakpoint" else LARGE
        sent = -1
        if kind == "breakpoint":
            returncode = self.breakpoint_session(log, setup, size)
        elif kind == "sigint":
            returncode, sent = self.sigint_session(log, setup, size)
        else:
            returncode, sent = self.interrupt_session(log, setup, size)

        lines = _read(log)
        checks = sc.check_session(
            sc.Session(
                kind=kind,
                lines=lines,
                returncode=returncode,
                workgroups=size[0],
                launches=size[1],
                bdf=self.bdf,
                printf_line=self.args.printf_line,
                rocm=self.rocm,
                sent_after=sent,
                threshold=TRIGGER_LINES,
                hold=STOP_HOLD,
            )
        )
        sc.check_ring(checks, self.ring_values(runtime_log), MODE_RING[self.args.mode])
        left = self.leftovers()
        checks.add("no leftover process", not left, f"test program PIDs still running: {left}")
        self.stop_all()
        if not _passed(checks):
            self.excerpts[kind] = _excerpt(lines)
        self.checks += checks.items

    def breakpoint_session(self, log: pathlib.Path, setup: list[str], size: tuple[int, int]) -> int:
        """Stop twice on the kernel printf, then delete the breakpoint and run to the end."""
        script = [
            "set breakpoint pending on",
            f"break {sc.SOURCE_NAME}:{self.args.printf_line}",
            "run",
            "shell echo ROCGDB_STOP_1",
            "bt 1",
            "info sharedlibrary libamdhip64",
            "info dispatches",
            "continue",
            "shell echo ROCGDB_STOP_2",
            "bt 1",
            "delete",
            "continue",
        ]
        return self.spawn(self.gdb_command(["-batch"], setup, script, size), log, SESSION_TIMEOUT, self.env).wait()

    def sigint_session(self, log: pathlib.Path, setup: list[str], size: tuple[int, int]) -> tuple[int, int]:
        """Send SIGINT to the program itself while its first launch prints."""
        command = self.gdb_command(["-batch"], setup, ["run", *_inspect_commands()], size)
        proc = self.spawn(command, log, SESSION_TIMEOUT, self.env)
        sent = _wait_for_output(proc, log)
        if sent >= 0:
            pid = int(sc.find_start(_read(log))[0] or 0)
            if pid not in self.leftovers() or not _signal(pid, signal.SIGINT):
                sent = -1
        return proc.wait(), sent

    def interrupt_session(self, log: pathlib.Path, setup: list[str], size: tuple[int, int]) -> tuple[int, int]:
        """Type ``interrupt`` into a ROCgdb that runs the program in the background."""
        # The empty prompt keeps "(gdb) " off the program's output lines.
        command = self.gdb_command(["-q"], ["set height 0", "set prompt", *setup], ["run &"], size)
        proc = self.spawn(command, log, SESSION_TIMEOUT, self.env, stdin=subprocess.PIPE)
        sent = _wait_for_output(proc, log)
        if sent >= 0:
            _type(proc, [f"echo {sc.CMD_MARKER}\\n", "interrupt"])
            deadline = time.monotonic() + STOP_WAIT
            stopped = False
            while not stopped and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
                stopped = any(sc.STOP_TEXT in line for line in _read(log))
            if stopped:
                _type(proc, [*_inspect_commands(), "quit"])
            elif proc.poll() is None:
                _kill_group(proc)
        returncode = proc.wait()
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
        return returncode, sent

    # ---- after the sessions ----
    def health(self, index: str, since: float) -> None:
        """The GPU is idle, still runs the program, and the kernel log has no GPU error since the start."""
        busy = -1
        for _ in range(15):
            try:
                busy = node.gpu_process_count(self.rocm, "-g", index)
            except node.SetupError:
                busy = -1
            if busy == 0:
                break
            time.sleep(2)
        checks = self.probe("health", "default")[0]
        checks.add("GPU idle", busy == 0, f"{busy} process(es) on the GPU after the sessions (-1: amd-smi failed)")
        log = node.kernel_log()
        errors = node.gpu_errors([line for line in log if node.kernel_stamp(line) > since])
        checks.add(
            "kernel log", bool(log) and not errors, f"{len(errors)} GPU error line(s), log readable: {bool(log)}"
        )
        if errors:
            self.excerpts["kernel log"] = "\n".join(errors[:40])
        self.checks += checks.items

    def preflight(self) -> float:
        """Refuse a node that cannot give a verdict. Returns the kernel log time at the start."""
        node.require_ptrace()
        for tool in ("rocgdb", "amd-smi"):
            if not os.access(f"{self.rocm}/bin/{tool}", os.X_OK):
                raise node.SetupError(f"{tool} not found in the ROCm install")
        log = node.kernel_log()
        if not log:
            raise node.NotApplicableError("the kernel log is not readable (needs root or passwordless sudo dmesg)")
        busy = node.gpu_process_count(self.rocm)
        if busy:
            raise node.SetupError(f"{busy} GPU process(es) are running; the test needs every GPU of the node idle")
        return node.kernel_stamp(log[-1])

    def forced_mode(self, gfx: str, default_ring: list[int]) -> tuple[str, str]:
        """Run the program alone in the forced mode and judge the ring buffer the runtime logged."""
        checks, forced, _ = self.probe("probe_forced", self.args.mode)
        if not _passed(checks):
            return "FAIL", f"the program fails without a debugger in this mode: {_failures(checks)}"
        if not default_ring and not forced:
            raise node.SetupError("the HIP runtime logs no device_mem_ring_buf line")
        if self.args.mode == "system":
            return ("PASS" if forced == [0] else "FAIL"), f"device_mem_ring_buf {forced}, expected [0]"
        supported = node.device_ring_supported(gfx)
        if supported is None:
            raise node.SetupError(f"cannot parse the gfx target {gfx}")
        return node.device_ring_verdict(forced, default_ring, supported, node.large_bar(self.bdf))

    def run(self) -> tuple[str, str]:
        """Preflight, probes, sessions and health. Returns the status and its reason."""
        since = self.preflight()
        checks, default_ring, self.bdf = self.probe("probe_default", "default")
        if not _passed(checks):
            raise node.SetupError(f"the program fails without a debugger: {_failures(checks)}")
        index, gfx = node.find_gpu(self.rocm, self.bdf)
        print(f"GPU {index} ({self.bdf}, {gfx}), default device_mem_ring_buf {default_ring}", flush=True)

        if self.args.mode != "default":
            status, reason = self.forced_mode(gfx, default_ring)
            if status != "PASS":
                return status, f"{gfx}: {reason}"

        for kind in ("breakpoint", "sigint", "interrupt"):
            self.session(kind)
        self.health(index, since)
        failed = sum(not item["ok"] for item in self.checks)
        return ("FAIL" if failed else "PASS"), f"{failed} of {len(self.checks)} checks failed on {gfx}"


def _inspect_commands() -> list[str]:
    """Commands for an asynchronous stop: inspect the GPU, hold it stopped, resume."""
    return [
        "shell date +ROCGDB_INTERRUPTED=%s.%N",
        "bt 1",
        "info dispatches",
        "info threads",
        f"shell sleep {STOP_HOLD}",
        "shell date +ROCGDB_RESUMING=%s.%N",
        "continue",
    ]


def _wait_for_output(proc: subprocess.Popen, log: pathlib.Path) -> int:
    """Wait until the program has printed TRIGGER_LINES lines; return the count, or -1 if it never does."""
    while proc.poll() is None:
        count = sum(bool(sc.HC_LINE_RE.match(line)) for line in _read(log))
        if count >= TRIGGER_LINES:
            return count
        time.sleep(0.05)
    return -1


def _type(proc: subprocess.Popen, commands: list[str]) -> None:
    """Type commands into ROCgdb. A debugger that already died is reported by its exit code."""
    with contextlib.suppress(BrokenPipeError):
        proc.stdin.write("".join(f"{command}\n" for command in commands).encode())
        proc.stdin.flush()


def _signal(pid: int, number: int) -> bool:
    try:
        os.kill(pid, number)
    except OSError:
        return False
    return True


def _kill_group(proc: subprocess.Popen) -> None:
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGKILL)


def _read(path: pathlib.Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _excerpt(lines: list[str]) -> str:
    """Last lines of a log without the kernel printf output."""
    return "\n".join([line for line in lines if not sc.HC_LINE_RE.match(line)][-40:])[-4000:]


def _passed(checks: sc.Checks) -> bool:
    return all(item["ok"] for item in checks.items)


def _failures(checks: sc.Checks) -> str:
    return "; ".join(f"{item['name']}: {item['detail']}" for item in checks.items if not item["ok"])


def _on_sigterm(_signum: int, _frame: object) -> None:
    """Convert SIGTERM into SystemExit so finally cleanup runs."""
    raise SystemExit(1)


def main() -> None:
    """Run one ring buffer mode and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=sorted(MODE_ENV), required=True)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--rocm", required=True)
    parser.add_argument("--printf-line", type=int, required=True)
    args = parser.parse_args()

    # Turn a termination request into an exception, so the cleanup below still runs.
    signal.signal(signal.SIGTERM, _on_sigterm)
    work = pathlib.Path(tempfile.mkdtemp(prefix="rocgdb_hostcall_"))
    runner = Runner(args, work)
    try:
        status, reason = runner.run()
    except node.NotApplicableError as exc:
        status, reason = "SKIP", str(exc)
    except node.SetupError as exc:
        status, reason = "ERROR", str(exc)
    finally:
        runner.stop_all()
        shutil.rmtree(work, ignore_errors=True)
    report = {"status": status, "reason": reason, "checks": runner.checks, "excerpts": runner.excerpts}
    print(RESULT_PREFIX + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

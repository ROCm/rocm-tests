# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocprof_sys_attach_detach.py -- rocprof-sys-attach attaches to a running HIP process, detaches, and
re-attaches to the same PID.

The target is ``src/attach_workload.cpp``, started with ``ROCP_TOOL_ATTACH=1``. Two attach sessions write
perfetto and rocpd output. Each session is detached by pressing ENTER on the tool's stdin.

Markers: the tests/e2e/profiler profile supplies hw.gpu, layer.debug_stack, e2e.stack and os.linux. The test
declares ci.nightly (one GPU, about a minute) and runtime.fast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
import shlex
import uuid

import pytest

logger = logging.getLogger(__name__)

_SESSIONS = 2
_WORKLOAD_SECONDS = 180
_ATTACHED_SECONDS = 3
_INTER_SESSION_SECONDS = 5
_TIMEOUT = 900.0
# Detach does not remove the roctx callback, so a second attach with roctx enabled crashes the target.
_ROCM_DOMAINS = "hip_api,hsa_api"

_SESSION_SCRIPT = r"""
WORKLOAD="$(readlink -f "$WORKLOAD")" || exit 91
cd "$W" || exit 90
ROCP_TOOL_ATTACH=1 "$WORKLOAD" "$WORKLOAD_SECONDS" > workload.log 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
for n in $(seq 1 "$SESSIONS"); do
  ready=0
  for _ in $(seq 240); do
    kill -0 $PID 2>/dev/null || break
    if cat /proc/$PID/task/*/comm 2>/dev/null | grep -qx rocp-bg-attach; then ready=1; break; fi
    sleep 0.25
  done
  echo "READY $n $ready"
  log="$W/attach_$n.log"
  : > "$log"
  ( for _ in $(seq 120); do grep -q 'Attached to process' "$log" && break; sleep 0.25; done
    sleep "$ATTACHED_SECONDS"; echo ) \
    | $PRIV env ROCPROFSYS_ROCM_DOMAINS="$DOMAINS" "ROCM_PATH=$ROCM_PATH" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" \
      timeout 300 "$TOOL" -o "$W/output" -p $PID -F perfetto,rocpd > "$log" 2>&1
  rc=${PIPESTATUS[1]}
  [ -z "$PRIV" ] || $PRIV chown -R "$(id -u):$(id -g)" "$W"
  echo "EXIT $n $rc"
  echo "ATTACHED $n $(grep -c 'Attached to process' "$log")"
  echo "ALIVE $n $(kill -0 $PID 2>/dev/null && echo 1 || echo 0)"
  find "$W" -type f \( -name '*.db' -o -name '*.proto' -o -name '*.pftrace' \) ! -name '.*' -printf "FILE $n %s %p\n"
  find "$W" -type f -name '*.db' ! -name '.*' | while read -r db; do
    if python3 -c "
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
sys.exit(0 if conn.execute('PRAGMA quick_check').fetchone()[0] == 'ok' else 1)
" "$db" 2>/dev/null; then echo "DB_OK $n $db"; else echo "DB_BAD $n $db"; fi
  done
  tail -n 20 "$log" | sed "s/^/LOG$n: /"
  [ "$n" -lt "$SESSIONS" ] && sleep "$GAP"
done
echo DONE
exit 0
"""

_FILE_RE = re.compile(r"^FILE (\d+) (\d+) (\S+)$", re.MULTILINE)
_DB_INDEX_RE = re.compile(r"-(\d+)\.db$")


@dataclass
class _Session:
    exit_code: int | None = None
    attached: int = 0
    alive: bool = False
    files: dict[str, int] = field(default_factory=dict)
    db_ok: set[str] = field(default_factory=set)
    db_bad: set[str] = field(default_factory=set)
    log: list[str] = field(default_factory=list)


def _parse(stdout: str) -> dict[int, _Session]:
    sessions = {n: _Session() for n in range(1, _SESSIONS + 1)}
    for line in stdout.splitlines():
        parts = line.split(" ", 3)
        tag = parts[0]
        if tag.startswith("LOG") and tag.endswith(":"):
            sessions[int(tag[3:-1])].log.append(line.split(": ", 1)[1] if ": " in line else "")
            continue
        if len(parts) < 3 or not parts[1].isdigit() or int(parts[1]) not in sessions:
            continue
        session = sessions[int(parts[1])]
        if tag == "EXIT":
            session.exit_code = int(parts[2])
        elif tag == "ATTACHED":
            session.attached = int(parts[2])
        elif tag == "ALIVE":
            session.alive = parts[2] == "1"
        elif tag == "FILE" and len(parts) == 4:
            session.files[parts[3]] = int(parts[2])
        elif tag == "DB_OK":
            session.db_ok.add(parts[2])
        elif tag == "DB_BAD":
            session.db_bad.add(parts[2])
    return sessions


_PTRACE_DENIED_RE = re.compile(r"Operation not permitted.*PTRACE_SEIZE|PTRACE_SEIZE.*Operation not permitted")


def _elevation_plan(executor) -> tuple[str, bool]:
    """Return the initial privilege prefix for ``rocprof-sys-attach`` and whether a ``sudo -n`` retry is possible.

    At ``ptrace_scope=1`` a tool may only ptrace its own descendants, so the attach runs under ``sudo -n`` upfront.
    At scope 0 it runs unprivileged and sudo is kept as a fallback for environments that deny ptrace anyway.
    Skips when no route can succeed.
    """
    uid = executor.run("id -u", timeout=60.0).stdout.strip()
    scope = executor.run("cat /proc/sys/kernel/yama/ptrace_scope 2>/dev/null || echo 0", timeout=60.0).stdout.strip()
    level = int(scope) if scope.isdigit() else 0
    if level >= 3:
        pytest.skip(f"kernel.yama.ptrace_scope={level} forbids attaching to a running process")
    if uid == "0":
        return "", False
    has_sudo = executor.run("sudo -n true", timeout=60.0).ok
    if level == 0:
        return "", has_sudo
    if has_sudo:
        return "sudo -n", False
    pytest.skip(f"kernel.yama.ptrace_scope={level} requires root or passwordless sudo to attach to a sibling process")
    return "", False


def _attach_denied(stdout: str, sessions: dict) -> bool:
    """True when the attach script hit the ptrace permission error and no session attached."""
    return bool(_PTRACE_DENIED_RE.search(stdout)) and not any(session.attached for session in sessions.values())


def _run_attach(executor, rock_dir: str, attach_env: dict, priv: str):
    """Run the two-session attach script once with a fresh output root and return ``(result, sessions)``."""
    root = f"/tmp/rocprof-sys-attach-{uuid.uuid4().hex[:12]}"
    env = {"W": root, **attach_env, "PRIV": priv}
    exports = "\n".join(f"export {key}={shlex.quote(value)}" for key, value in env.items())
    script = f'{exports}\nexport PATH={shlex.quote(rock_dir + "/bin")}:"$PATH"\nmkdir -p "$W"\n{_SESSION_SCRIPT}'
    try:
        result = executor.run(f"bash -c {shlex.quote(script)}", timeout=_TIMEOUT)
        assert (
            result.ok
        ), f"attach script failed (exit={result.exit_code}):\n{result.stdout[-3000:]}\n{result.stderr[-1000:]}"
        assert "DONE" in result.stdout, f"attach script did not finish:\n{result.stdout[-3000:]}"
        return result, _parse(result.stdout)
    finally:
        executor.run(f"rm -rf {shlex.quote(root)}", timeout=60.0)


@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_attach_detach_live_attach(
    target_executor, rocprof_sys_attach: str, attach_workload: str, rock_dir: str, ld_path: dict
):
    """Attach, detach and re-attach to one PID; each session yields non-empty perfetto and valid rocpd output.

    Per session: the tool exits 0 and prints ``Attached to process``, the target survives the detach, a new
    rocpd ``.db`` passes SQLite ``quick_check`` and carries the session index, and a new perfetto trace exists.
    """
    priv, can_retry_with_sudo = _elevation_plan(target_executor)
    attach_env = {
        "WORKLOAD": attach_workload,
        "TOOL": rocprof_sys_attach,
        "WORKLOAD_SECONDS": str(_WORKLOAD_SECONDS),
        "SESSIONS": str(_SESSIONS),
        "ATTACHED_SECONDS": str(_ATTACHED_SECONDS),
        "GAP": str(_INTER_SESSION_SECONDS),
        "DOMAINS": _ROCM_DOMAINS,
        "ROCM_PATH": rock_dir,
        "HIP_PATH": rock_dir,
        "LD_LIBRARY_PATH": ld_path["LD_LIBRARY_PATH"],
    }
    result, sessions = _run_attach(target_executor, rock_dir, attach_env, priv)
    if can_retry_with_sudo and _attach_denied(result.stdout, sessions):
        logger.info("unprivileged attach denied by ptrace; retrying the attach script with sudo -n")
        priv = "sudo -n"
        result, sessions = _run_attach(target_executor, rock_dir, attach_env, priv)
    if _attach_denied(result.stdout, sessions):
        route = priv or "unprivileged"
        reason = (
            f"rocprof-sys-attach was denied ptrace access on the {route} route (EPERM); this environment does not "
            "allow attaching to a sibling process. Needs kernel.yama.ptrace_scope=0 or CAP_SYS_PTRACE."
        )
        logger.warning("SKIP test_attach_detach_live_attach: %s", reason)
        pytest.skip(reason)

    seen: set[str] = set()
    for n, session in sessions.items():
        label = f"session {n}"
        tail = "\n".join(session.log)
        assert session.exit_code == 0, f"{label}: rocprof-sys-attach exit {session.exit_code}\n{tail}"
        assert session.attached >= 1, f"{label}: no 'Attached to process' message\n{tail}"
        assert session.alive, f"{label}: target process exited after detach\n{tail}"

        new = {path: size for path, size in session.files.items() if path not in seen}
        dbs = sorted(path for path in new if path.endswith(".db"))
        protos = sorted(path for path in new if path.endswith((".proto", ".pftrace")))
        assert dbs, f"{label}: no new rocpd .db file\n{tail}"
        assert protos, f"{label}: no new perfetto trace\n{tail}"
        empty = [path for path in dbs + protos if new[path] == 0]
        assert not empty, f"{label}: empty output files: {empty}"
        bad = [path for path in dbs if path in session.db_bad or path not in session.db_ok]
        assert not bad, f"{label}: rocpd integrity check failed: {bad}"
        indices = [int(m.group(1)) for m in map(_DB_INDEX_RE.search, dbs) if m]
        assert not indices or (n - 1) in indices, f"{label}: expected rocpd session index {n - 1}, got {indices}"
        seen.update(new)

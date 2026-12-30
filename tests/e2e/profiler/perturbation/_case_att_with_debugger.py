# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Thread trace with a debugger attached.

rocgdb attaches to a process running under rocprofv3 --att (every shader engine) and lists GPU agents. Oracle: the
traced target exits 0 (a crash after rocgdb detaches is a finding), the thread trace is written, and rocgdb sees the
agents or ends normally with a line that names the conflict (thread trace, busy/EBUSY, amd-dbgapi or enable_debug
failures; a generic "fatal" or bare "not supported", gdb's own "Attaching to process" line, the libthread_db notice and
the bare "No agents are currently active" do not count; rocgdb killed by a signal or its time limit is a finding). Needs
root or passwordless sudo (ptrace) and rocgdb; where the kernel refuses rocgdb's ptrace (gdb's "ptrace: Operation not
permitted.", a container without CAP_SYS_PTRACE) and it lists no agents, the case is not applicable.
"""

from __future__ import annotations

import re

from tests.common.profiler.command import join
from tests.common.profiler.hw_profile import se_mask
from tests.common.profiler.node_helper.exit_status import TIME_LIMIT_RCS, describe, shell_rc
from tests.common.profiler.node_helper.refusal import crashed
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, need_feature, no_result, run_exits, with_exit_findings

# a line that names the conflict with the thread trace (generic failures such as "fatal" or a bare "not supported" do
# not count)
REFUSAL = re.compile(
    r"thread trace|\bbusy\b|EBUSY|amd-dbgapi.*(fail|error|busy|not )|enable_debug|precondition"
    r"|(AMD ?GPU|agent).*(fail|not (available|supported))",
    re.I,
)
IGNORE = re.compile(r"^Attaching to (process|program)|libthread_db|No agents are currently active")
PTRACE_DENIED = re.compile(r"^ptrace: Operation not permitted", re.M)
NO_PTRACE = (
    "rocgdb cannot attach to a running process here: it printed 'ptrace: Operation not permitted.' and lists no "
    "agents (the kernel refuses to let it trace a process it did not start: Yama ptrace_scope 1 without "
    "CAP_SYS_PTRACE; a container needs --cap-add SYS_PTRACE)"
)


def judge(res: dict) -> Verdict:
    exits = []
    if "target_rc" in res:
        exits, _ = run_exits(
            [{"rc": res["target_rc"], "profiled": True, "where": "target", "text": res.get("target_tail", "")}]
        )
    return with_exit_findings(_judge(res), exits)


def _judge(res: dict) -> Verdict:
    gdb = res.get("gdb") or ""
    agents = gdb.count("AMDGPU Agent")
    why = next((x for x in gdb.splitlines() if not IGNORE.search(x) and REFUSAL.search(x)), "")[:120]
    ev = {"target_rc": res.get("target_rc"), "gdb_agents": agents, "att_files": res.get("att_files")}
    grc = shell_rc(res.get("gdb_rc"))
    if grc in (126, 127):
        return Verdict(INFRA_ERROR, reason=f"rocgdb did not start (rc {res.get('gdb_rc')})", evidence=ev)
    gdb_failed = grc is None or grc in TIME_LIMIT_RCS or crashed(grc)
    if not res.get("att_files"):
        return Verdict.from_findings([Finding("att", "no_thread_trace", "no .att file written")], evidence=ev)
    if agents > 0:
        return Verdict(PASS, evidence=ev)
    if PTRACE_DENIED.search(gdb):
        return Verdict(UNSUPPORTED, reason=NO_PTRACE, evidence=ev)
    if gdb_failed:
        return Verdict.from_findings(
            [Finding("gdb", "debugger_did_not_finish", f"rocgdb: {describe(grc)} with no agents listed")], evidence=ev
        )
    if why:
        return Verdict(PASS, evidence={**ev, "refusal": why})
    last = next((x for x in reversed(gdb.splitlines()) if x.strip()), "")[:120]
    return Verdict.from_findings(
        [Finding("gdb", "debugger_silently_sees_nothing", f"no agents and no refusal; last line: {last}")], evidence=ev
    )


def run(ctx: CaseContext) -> Verdict:
    v = need_feature(ctx, "att")
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "rocgdb attaches to the traced process (ptrace)")
    if not ctx.sh(f"test -x {join([ctx.node.rock_dir + '/bin/rocgdb'])}").ok:
        return Verdict(INFRA_ERROR, reason="rocgdb not found in the ROCm install")
    spec = {"bin": ctx.binaries["attach_target"], "se_mask": se_mask("all", ctx.hw())}
    res, tail = drive(ctx, "att_with_debugger.py", spec, timeout=900)
    if res is None:
        return no_result("att_with_debugger.py", tail)
    return judge(res)

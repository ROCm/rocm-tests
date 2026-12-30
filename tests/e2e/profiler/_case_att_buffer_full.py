# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Thread-trace buffer limits: a full buffer must be reported, a small one must not abort the application.

att_long runs one dispatch of k_long (4096 workgroups x 256 threads, 20,000 dependent FMAs per thread, result checked on
the host), traced with ``rocprofv3 --att --kernel-include-regex k_long``. --att-buffer-size is shared by the enabled
shader engines (SEs). Runs (one each, every run limited to 600 s):
  one_se_default  default buffer and SE mask (control: complete trace, decoded waves started = waves ended)
  all_se_16mb     --att-buffer-size 16 MB, every SE: a trace cut at the buffer limit must come with a buffer-full
                  message (rocprofv3 output). Cut = a per-SE file at its share, or decoded waves started > ended
  all_se_small    --att-buffer-size 64 KB x SEs (share below the 128 KB minimum), every SE: the application must not be
                  aborted (an up-front refusal that names the buffer size is fine; a run that exits 0 must have the
                  right result)
Not run here: --att-no-intercept with every SE (it can reset every GPU of the node).
"""

from __future__ import annotations

import re

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

DEFAULT_BUF = 384 << 20  # rocprofv3 --help: default 384 MB
FULL_MSG = re.compile(r"buffer (is )?full|full buffer", re.I)
KNOWN = {
    ("all_se_16mb", "buffer_full_not_reported"): "att_buffer_full_silent",
    ("all_se_small", "application_aborted"): "att_small_buffer_abort",
}
MIN_DOC_BUF = 1 << 20  # documented minimum of --att-buffer-size
ABORT_RC = (134, -6)


def result(rc: int, txt: str, scan: dict | None, buf: int) -> dict:
    sc = scan or {}
    sizes = list(sc.get("att_sizes") or [])
    share = buf // len(sizes) - 24 if sizes else 0
    st, en = (sc.get("att_waves") or [None, None])[:2]
    return dict(
        rc=rc,
        app_ok=bool(re.search(r"DONE.*ok=1", txt)),
        files=len(sizes),
        cut=sum(1 for s in sizes if share and s >= share),
        share=share,
        largest=max(sizes, default=0),
        full_msg=len(FULL_MSG.findall(txt)),
        data_lost=txt.count("Data Lost"),
        incomplete=txt.count("Wave incomplete"),
        started=st,
        ended=en,
        refusal=bool(re.search(r"buffer.size", txt, re.I)) and not re.search(r"DONE", txt),
    )


def checks(name: str, r: dict) -> list[tuple[str, str]]:
    if r["rc"] == 124:
        return [("hang", "no exit within 600 s")]
    out = []
    aborted = r["rc"] in (134, -6, 139, -11)
    if name == "all_se_small":
        if aborted:
            out.append(("application_aborted", f"rc {r['rc']}"))
        elif r["rc"] != 0 and not r["refusal"]:
            out.append(("failed_without_message", f"rc {r['rc']}"))
        elif r["rc"] == 0 and not r["app_ok"]:
            out.append(("workload_wrong", "exit 0 without a DONE ok=1 line"))
        return out
    if aborted or r["rc"] != 0:
        return [("application_aborted" if aborted else "failed", f"rc {r['rc']}")]
    if not r["app_ok"]:
        out.append(("workload_wrong", "no DONE ok=1 line"))
    if not r["files"]:
        out.append(("no_trace", "no .att file"))
    if name == "one_se_default":
        if r["cut"] or (r["started"] is not None and r["started"] != r["ended"]):
            out.append(
                ("control_trace_incomplete", f"{r['cut']} files at the buffer share, waves {r['started']}/{r['ended']}")
            )
    elif (r["cut"] or (r["started"] or 0) > (r["ended"] or 0)) and not r["full_msg"]:
        out.append(
            (
                "buffer_full_not_reported",
                f"{r['cut']} of {r['files']} files cut at {r['share']} bytes, waves "
                f"{r['started']}/{r['ended']}, no buffer-full message ({r['data_lost']} 'Data Lost', "
                f"{r['incomplete']} 'Wave incomplete' decoder warnings)",
            )
        )
    return out


def known_key(name: str, check: str, rc: int) -> str | None:
    """The small-buffer defect is an abort (SIGABRT); a segfault there is another defect."""
    if (name, check) == ("all_se_small", "application_aborted") and rc not in ABORT_RC:
        return None
    return KNOWN.get((name, check))


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    if not supports("att", hw):
        return Verdict(UNSUPPORTED, reason=f"no thread trace on {hw.get('gfx') or 'this GPU'}")
    exe = ctx.binaries["att_long"]
    rr = ctx.run([exe, "1", "4096", "20000"], cwd=ctx.work, timeout=300, label="workload")
    if rr.rc or not re.search(r"DONE.*ok=1", rr.output):
        return Verdict(INFRA_ERROR, reason=f"the workload fails without a profiler (rc {rr.rc})")
    se = int(hw.get("se_count") or 32)
    allse = f"0x{(1 << min(se, 32)) - 1:x}"
    small = 64 * 1024 * se
    runs = {
        "one_se_default": ([], DEFAULT_BUF),
        "all_se_16mb": (["--att-buffer-size", str(16 << 20), "--att-shader-engine-mask", allse], 16 << 20),
        "all_se_small": (["--att-buffer-size", str(small), "--att-shader-engine-mask", allse], small),
    }
    findings, reported, checked = [], [], []
    for name, (opts, buf) in runs.items():
        d = ctx.path(name)
        rp = f"{d}/rp"
        argv = [
            ctx.rocprofv3,
            "--att",
            "--kernel-include-regex",
            "k_long",
            *opts,
            "-d",
            rp,
            "-o",
            "run",
            "--",
            exe,
            "1",
            "4096",
            "20000",
        ]
        rr = ctx.run(
            argv,
            cwd=d,
            timeout=600,
            make_cwd=True,
            label=name,
            scan=rp,
            scan_opts={"kernel_names": False, "att_kernel": "k_long"},
            rm=[rp, f"{d}/.rocprofv3"],
        )
        r = result(rr.rc, rr.output, rr.scan, buf)
        found = checks(name, r)
        ctx.log(
            f"{name:15} rc={r['rc']} wall={rr.duration}s app_ok={int(r['app_ok'])} att_files={r['files']} "
            f"files_at_share={r['cut']} share={r['share']} largest={r['largest']} full_msgs={r['full_msg']} "
            f"data_lost={r['data_lost']} wave_incomplete={r['incomplete']} waves={r['started']}/{r['ended']} "
            + (" ".join(c for c, _ in found) or "ok")
        )
        if r["files"] and r["started"] is None and name != "all_se_small":
            reported.append(
                f"{name}: no decoded instructions of k_long on the traced CU; wave completeness not checked"
            )
        for check, detail in found:
            if name == "all_se_small" and check == "application_aborted" and buf < MIN_DOC_BUF:
                # below the documented 1 MB minimum (GPUs with fewer than 16 SEs): an abort is invalid-input handling,
                # not the known defect (an in-range value that aborts)
                reported.append(f"{name}: {check}: {detail} (buffer {buf} bytes, below the documented 1 MB minimum)")
                continue
            findings.append(Finding(name, check, detail, known_key(name, check, r["rc"])))
        if name == "all_se_16mb" and r["rc"] == 0:
            checked.append("att_buffer_full_silent")
        if name == "all_se_small" and r["rc"] != 124 and buf >= MIN_DOC_BUF:
            checked.append("att_small_buffer_abort")
    v = Verdict.from_findings(findings, reported=reported, evidence={"se": se, "se_mask": allse}).mark_checked(*checked)
    if small < MIN_DOC_BUF:
        v.mark_not_applicable(
            "att_small_buffer_abort", f"{se} shader engines: the small buffer is below the 1 MB minimum"
        )
    return v

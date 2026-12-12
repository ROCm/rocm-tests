# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Wave counters per HIP stream against rocprof-compute's Total Wavefronts metric.

spi_streams launches the same 1,216-wave kernel (304 workgroups x 256 threads) 200 times on each of 4 HIP streams, one
stream after the other; each stream has its own kernel name (fixed_waves<0..3>). rocprofv3 --pmc collects SQ_WAVES and
the counters of rocprof-compute's "Total Wavefronts" metric for this GPU, read from its analysis config
(<gfx>/0700_wavefront.yaml): one GPU's config uses SPI_CSN_WAVE, which by its definition counts compute pipe 0 only, so
streams whose queue is on another pipe read 0; another's sums the counters of every pipe. HIP's default hardware-queue
count and GPU_MAX_HW_QUEUES=8. Oracle: on every stream the mode of the metric (sum of its counters) equals the mode of
SQ_WAVES. Without rocprof-compute's analysis config there is nothing to judge (the raw counter's one-pipe count is its
definition): not applicable.
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import counter_stats, fixed_waves, need_counters, stat_int


def known_key(metric: list[str]) -> str | None:
    """The metric's formula is the known defect when it is SPI_CSN_WAVE alone (one pipe by definition)."""
    return "wavefront_metric_one_pipe" if metric == ["SPI_CSN_WAVE"] else None


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    hw = ctx.hw()
    gfx, w = hw.get("gfx", ""), fixed_waves(hw)
    metric = ctx.tool("profile_tools.py", "wavefront_counters", ctx.node.rock_dir, gfx).split()
    if not metric:
        return Verdict(
            UNSUPPORTED,
            reason=f"no rocprof-compute analysis config for {gfx} (0700_wavefront.yaml Total "
            "Wavefronts); the raw SPI counters are not judged",
        )
    v = need_counters(ctx, *metric)
    if v:
        return v
    ev: dict = {"gfx": gfx, "metric_source": "rocprof-compute_config", "metric": "+".join(metric)}
    bad = []
    for mq in ("default", "8"):
        d = ctx.path(f"mq{mq}")
        rr = ctx.run(
            [
                ctx.rocprofv3,
                "--pmc",
                "SQ_WAVES",
                *metric,
                "-f",
                "csv",
                "-d",
                d,
                "-o",
                "run",
                "--",
                ctx.binaries["spi_streams"],
                "4",
                "200",
                "20000",
            ],
            cwd=ctx.work,
            timeout=900,
            env=None if mq == "default" else {"GPU_MAX_HW_QUEUES": mq},
            unset=["GPU_MAX_HW_QUEUES"] if mq == "default" else (),
            label=f"mq{mq}",
        )
        if rr.rc != 0 or not re.search(r"^DONE", rr.output, re.M):
            return Verdict(FAIL, findings=[Finding(f"hw_queues_{mq}", "run_failed", f"rc {rr.rc}")], evidence=ev)
        for s in range(4):
            sq = counter_stats(ctx, d, "SQ_WAVES", f"fixed_waves<{s}>")
            a = stat_int(sq, "mode")
            total, parts = 0, []
            for c in metric:
                x = stat_int(counter_stats(ctx, d, c, f"fixed_waves<{s}>"), "mode")
                if x == -1:
                    return Verdict(INFRA_ERROR, reason=f"hw_queues={mq} stream={s}: no {c} rows", evidence=ev)
                total += x
                parts.append(f"{c}={x}")
            ctx.log(f"hw_queues={mq} stream={s} SQ_WAVES={sq} metric={total} {' '.join(parts)}")
            ev[f"q{mq}_s{s}"] = f"{a}/{total}"
            if a != w:
                return Verdict(
                    INFRA_ERROR, reason=f"hw_queues={mq} stream={s}: SQ_WAVES mode {a}, not {w}", evidence=ev
                )
            if total != a:
                bad.append((f"q{mq}_stream{s}", total))
        ctx.rm(d)
    key = known_key(metric)
    v = Verdict.from_findings(
        [Finding(n, f"metric={t}", f"Total Wavefronts {t}, SQ_WAVES {w}", key) for n, t in bad], evidence=ev
    )
    if key:
        return v.mark_checked(key)
    return v.mark_not_applicable("wavefront_metric_one_pipe", f"the metric is {'+'.join(metric)} on {gfx}")

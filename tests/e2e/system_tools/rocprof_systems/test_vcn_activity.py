# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_vcn_activity.py -- rocprofiler-systems trace of rocDecode video decoding with VCN metrics.

Validates:
    1. ``rocprof-sys-instrument`` rewrites the rocDecode ``videoDecode`` sample and exits 0.
    2. ``rocprof-sys-run`` executes the rewritten binary on the sample H.264 clip with
       AMD SMI metrics including ``vcn_activity`` and exits 0.
    3. A non-empty Perfetto trace is written to the profiler output directory.
    4. When amd-smi reports ``vcn_activity`` (for example MI325X), the trace contains the VCN activity counter,
       so the metric was sampled and recorded, not just a trace file written. GPUs that report only
       ``vcn_busy`` (for example MI350X) have no such counter to record, so steps 1-3 are the pass criteria.

Prerequisites:
    GPU with a VCN video engine (the test is skipped otherwise), cmake, ``rocprof-sys-instrument`` and
    ``rocprof-sys-run`` under ``<rock_dir>/bin``, and the rocDecode sample source and clip under
    ``<rock_dir>/share/rocdecode``.
"""

from __future__ import annotations

import shlex

import pytest

_CLIP_REL = "share/rocdecode/video/AMD_driving_virtual_20-H264.264"
_SMI_METRICS = "busy,temp,power,mem_usage,vcn_activity"
_INSTRUMENT_TIMEOUT_SECS = 600.0
_RUN_TIMEOUT_SECS = 900.0
_SHORT_CMD_TIMEOUT_SECS = 60.0
_GREP_TIMEOUT_SECS = 300.0
# Spellings of the VCN activity counter track in the Perfetto trace (matched case-insensitively).
_VCN_TRACK_NAMES = ("vcn_activity", "vcn activity")


def _trace_has_vcn_activity(target_executor, profile_dir: str) -> bool:
    """Return True when any non-empty Perfetto trace holds a VCN activity counter track name."""
    for name in _VCN_TRACK_NAMES:
        # grep exits 1 on no match, so only its listed output is meaningful.
        result = target_executor.run(
            rf"find {profile_dir} -type f \( -name '*.proto' -o -name '*.pftrace' \) -size +0 -print0"
            f" | xargs -0 -r grep -aliF -e {shlex.quote(name)}; true",
            timeout=_GREP_TIMEOUT_SECS,
        )
        if result.stdout.strip():
            return True
    return False


@pytest.mark.runtime.medium
def test_vcn_activity(
    vcn_capable, vcn_activity_metric, target_executor, rock_dir: str, ld_path: dict, videodecode_binary: str
):
    """Instrument and run videoDecode under rocprof-sys with VCN activity sampling."""
    workdir = target_executor.run("mktemp -d", timeout=_SHORT_CMD_TIMEOUT_SECS)
    assert workdir.ok, f"mktemp failed: {workdir.stderr[:500]}"
    assert workdir.stdout.strip(), "mktemp returned no directory"
    out = workdir.stdout.strip().splitlines()[-1]
    out_q = shlex.quote(out)
    profile_dir = shlex.quote(f"{out}/profile")
    rewritten = shlex.quote(f"{out}/videodecode.instr")
    clip = shlex.quote(f"{rock_dir}/{_CLIP_REL}")
    env = (
        f"env PATH={shlex.quote(rock_dir + '/bin')}:\"$PATH\" "
        f"LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])} "
        f"ROCPROFSYS_OUTPUT_PATH={profile_dir} ROCPROFSYS_TRACE=true "
        f"ROCPROFSYS_AMD_SMI_METRICS={shlex.quote(_SMI_METRICS)}"
    )
    try:
        instrument = target_executor.run(
            f"{env} rocprof-sys-instrument -o {rewritten} --env ROCPROFSYS_SAMPLING_DELAY=5.0 "
            f"-- {shlex.quote(videodecode_binary)}",
            timeout=_INSTRUMENT_TIMEOUT_SECS,
        )
        assert instrument.ok, (
            f"rocprof-sys-instrument failed (exit={instrument.exit_code}):\n"
            f"stdout: {instrument.stdout[-2000:]}\nstderr: {instrument.stderr[:1000]}"
        )

        run = target_executor.run(
            f"{env} rocprof-sys-run --verbose=1 --sampling-freq=100 -- {rewritten} -i {clip}",
            timeout=_RUN_TIMEOUT_SECS,
        )
        assert run.ok, (
            f"rocprof-sys-run failed (exit={run.exit_code}):\n"
            f"stdout: {run.stdout[-2000:]}\nstderr: {run.stderr[:1000]}"
        )

        traces = target_executor.run(
            rf"find {out_q}/profile -type f \( -name '*.proto' -o -name '*.pftrace' \) -size +0",
            timeout=_SHORT_CMD_TIMEOUT_SECS,
        )
        assert traces.ok, f"Trace search failed (exit={traces.exit_code}): {traces.stderr[:500]}"
        assert (
            traces.stdout.strip()
        ), f"No non-empty Perfetto trace under {out}/profile; run output tail: {run.stdout[-1000:]}"

        # The VCN counter track can only exist where amd-smi reports vcn_activity. On GPUs that report only
        # vcn_busy (MI350X) the instrument + run exit 0 and the non-empty trace above are the pass criteria.
        if vcn_activity_metric:
            assert _trace_has_vcn_activity(target_executor, profile_dir), (
                f"Perfetto trace under {out}/profile has no VCN activity counter ({list(_VCN_TRACK_NAMES)}); "
                f"run output tail: {run.stdout[-1000:]}"
            )
    finally:
        target_executor.run(f"rm -rf {out_q}", timeout=_SHORT_CMD_TIMEOUT_SECS)

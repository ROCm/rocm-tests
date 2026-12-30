# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_vcn_tracing_phase2.py -- rocprofiler-systems sampling of rocDecode batch decoding with the rocdecode_api domain.

Validates:
    1. ``rocprof-sys-sample`` runs the rocDecode ``videoDecodeBatch`` sample over the installed video
       directory with the ``rocdecode_api`` domain enabled and exits 0.
    2. A non-empty Perfetto trace is written to the profiler output directory.
    3. The trace contains ``rocDec`` or ``rocdecode``, and a VA-API call (``vaInitialize`` or another ``va*``
       entry point such as ``vaTerminate``).

Prerequisites:
    GPU with a VCN video engine (the test is skipped otherwise), cmake, ``rocprof-sys-sample`` under
    ``<rock_dir>/bin``, and the rocDecode ``videoDecodeBatch`` sample source and ``video`` directory under
    ``<rock_dir>/share/rocdecode``.
"""

from __future__ import annotations

import shlex

import pytest

_VIDEO_DIR_REL = "share/rocdecode/video"
_ROCM_DOMAINS = "hip_runtime_api,marker_api,kernel_dispatch,memory_copy,scratch_memory,rocdecode_api"
# vaInitialize is often missing because libva is initialised before sampling attaches, while later VA-API calls
# (vaDisplayIsValid, vaDestroySurfaces, vaTerminate) are traced, so any VA-API call proves VA-API tracing.
_TRACE_GROUPS = (
    ("rocDec", "rocdecode"),
    ("vaInitialize", "vaTerminate", "vaDisplayIsValid", "vaDestroySurfaces", "vaCreateSurfaces", "vaCreateContext"),
)
_SAMPLE_TIMEOUT_SECS = 900.0
_CLEANUP_TIMEOUT_SECS = 60.0
_SHORT_CMD_TIMEOUT_SECS = 60.0
_GREP_TIMEOUT_SECS = 300.0


def _trace_contains(target_executor, profile_dir: str, names: tuple[str, ...]) -> bool:
    """Return True when any of ``names`` occurs as a literal byte string in any Perfetto trace."""
    for name in names:
        # grep exits 1 on no match, so only its listed output is meaningful.
        result = target_executor.run(
            rf"find {profile_dir} -type f \( -name '*.proto' -o -name '*.pftrace' \) -size +0 -print0"
            f" | xargs -0 -r grep -alF -e {shlex.quote(name)}; true",
            timeout=_GREP_TIMEOUT_SECS,
        )
        if result.stdout.strip():
            return True
    return False


@pytest.mark.runtime.medium
def test_vcn_tracing_phase2(vcn_capable, target_executor, rock_dir: str, ld_path: dict, videodecodebatch_binary: str):
    """Sample videoDecodeBatch under rocprof-sys with rocdecode_api tracing and check the trace content."""
    workdir = target_executor.run("mktemp -d", timeout=_SHORT_CMD_TIMEOUT_SECS)
    assert workdir.ok, f"mktemp failed: {workdir.stderr[:500]}"
    assert workdir.stdout.strip(), "mktemp returned no directory"
    out = workdir.stdout.strip().splitlines()[-1]
    out_q = shlex.quote(out)
    profile_dir = shlex.quote(f"{out}/profile")
    video_dir = shlex.quote(f"{rock_dir}/{_VIDEO_DIR_REL}")
    env = (
        f"env PATH={shlex.quote(rock_dir + '/bin')}:\"$PATH\" "
        f"LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])} "
        f"ROCPROFSYS_OUTPUT_PATH={profile_dir} "
        f"ROCPROFSYS_ROCM_DOMAINS={shlex.quote(_ROCM_DOMAINS)}"
    )
    try:
        run = target_executor.run(
            f"{env} rocprof-sys-sample -v 2 -PTHD -- {shlex.quote(videodecodebatch_binary)} -i {video_dir} -t 1",
            timeout=_SAMPLE_TIMEOUT_SECS,
        )
        assert run.ok, (
            f"rocprof-sys-sample failed (exit={run.exit_code}):\n"
            f"stdout: {run.stdout[-2000:]}\nstderr: {run.stderr[:1000]}"
        )

        traces = target_executor.run(
            rf"find {profile_dir} -type f \( -name '*.proto' -o -name '*.pftrace' \) -size +0",
            timeout=_SHORT_CMD_TIMEOUT_SECS,
        )
        assert traces.ok, f"Trace search failed (exit={traces.exit_code}): {traces.stderr[:500]}"
        assert (
            traces.stdout.strip()
        ), f"No non-empty Perfetto trace under {out}/profile; run output tail: {run.stdout[-1000:]}"

        for names in _TRACE_GROUPS:
            assert _trace_contains(
                target_executor, profile_dir, names
            ), f"Perfetto trace contains none of {list(names)}; run output tail: {run.stdout[-1000:]}"
    finally:
        target_executor.run(f"rm -rf {out_q}", timeout=_CLEANUP_TIMEOUT_SECS)

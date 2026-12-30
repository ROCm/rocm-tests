# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 configurations under test.

``queue_path`` and ``serializes`` record what rocprofiler-sdk is expected to do
(registration.cpp: any counter / ATT / PC-sampling / SPM / HIP-graph /
HIP-event / kernel-replay context forces the legacy InterceptQueue, which
drops HIP queue priority and CU mask; counter collection, ATT and SPM also
serialize dispatches).  The driver checks the rocprofv3 log against
``queue_path`` so a silent change in SDK behaviour is reported.

``threshold_pct`` is the allowed slowdown of the steady-state iteration time;
``None`` means report-only (expected to be workload-dependent, e.g. serialized
modes).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Mode:
    id: str
    flags: list[str]
    description: str
    queue_path: str | None = None  # "inline" | "legacy" | None (no profiler)
    serializes: bool = False
    threshold_pct: float | None = None
    needs_trace_check: bool = True
    env: dict[str, str] = field(default_factory=dict)
    wrap: bool = True  # False: a reference run without rocprofv3 (only env differs from the baseline)

    @property
    def is_baseline(self) -> bool:
        return not self.flags and not self.env

    @property
    def profiled(self) -> bool:
        return self.wrap and not self.is_baseline


BASELINE = Mode("baseline", [], "no profiler", needs_trace_check=False)
# Plain PyTorch already loads rocprofiler-sdk through Kineto, so the baseline is an SDK-loaded process; this is the
# true no-SDK reference (rocprofiler-register disabled). Every mode is also reported against it (vs_no_sdk), and the
# mode itself is the always-loaded cost: the baseline against these runs (limit 1%, tier T0b, on gated workloads).
NO_SDK = "no_sdk"

MODES: dict[str, Mode] = {
    m.id: m
    for m in (
        BASELINE,
        Mode(
            NO_SDK,
            [],
            "no profiler and no SDK: ROCPROFILER_REGISTER_ENABLED=0; judged: the baseline (Kineto loads the SDK) "
            "against it (limit 1%, tier T0b)",
            threshold_pct=1.0,
            needs_trace_check=False,
            env={"ROCPROFILER_REGISTER_ENABLED": "0"},
            wrap=False,
        ),
        Mode(
            "sdk_idle",
            ["--benchmark-mode", "disabled-sdk-contexts", "--kernel-trace"],
            "tool loaded, API tables wrapped, contexts never started (limit 1%, tier T0b)",
            queue_path=None,
            threshold_pct=1.0,
            needs_trace_check=False,
        ),
        Mode("marker", ["--marker-trace"], "roctx only", queue_path="inline", threshold_pct=2.0),
        Mode(
            "kernel",
            ["--kernel-trace", "--marker-trace"],
            "kernel dispatch trace (inline interception); markers only window the trace",
            queue_path="inline",
            threshold_pct=5.0,
        ),
        Mode(
            "kernel_buffer_only",
            ["--benchmark-mode", "sdk-buffer-overhead", "--kernel-trace"],
            "SDK records generated into buffers, tool discards them",
            queue_path="inline",
            threshold_pct=5.0,
            needs_trace_check=False,
        ),
        Mode(
            "hip_runtime",
            ["--hip-runtime-trace", "--kernel-trace", "--marker-trace"],
            "HIP runtime API + kernels; enables HIP graph/event tracing (legacy queues)",
            queue_path="legacy",
            threshold_pct=15.0,
        ),
        Mode(
            "sys",
            ["--sys-trace"],
            "rocprofv3 --sys-trace as users run it (legacy queues)",
            queue_path="legacy",
            threshold_pct=15.0,
        ),
        Mode(
            "sys_inline",
            ["--sys-trace", "--hip-graph-trace", "False", "--hip-event-trace", "False"],
            "--sys-trace without HIP graph/event tracing; isolates legacy-queue cost vs 'sys'",
            queue_path="inline",
            threshold_pct=15.0,
        ),
        Mode(
            "pmc",
            ["--pmc", "SQ_WAVES", "GRBM_COUNT", "--marker-trace"],
            "dispatch counter collection (legacy queues, serialized dispatch)",
            queue_path="legacy",
            serializes=True,
            threshold_pct=None,
        ),
        Mode(
            "pc_sampling",
            [
                "--pc-sampling-unit",
                "time",
                "--pc-sampling-method",
                "host_trap",
                "--pc-sampling-interval",
                "1000",
                "--marker-trace",
            ],
            "host-trap PC sampling (legacy queues)",
            queue_path="legacy",
            threshold_pct=None,
            env={"ROCPROFILER_PC_SAMPLING_BETA_ENABLED": "on"},
        ),
    )
}

DEFAULT_MODES = ["baseline", "sdk_idle", "kernel", "hip_runtime", "sys", "sys_inline"]


def get_modes(ids: list[str]) -> list[Mode]:
    unknown = [i for i in ids if i not in MODES]
    if unknown:
        raise KeyError(f"unknown mode(s) {unknown}; known: {sorted(MODES)}")
    modes = [MODES[i] for i in ids]
    if not any(m.is_baseline for m in modes):
        modes.insert(0, BASELINE)
    return modes

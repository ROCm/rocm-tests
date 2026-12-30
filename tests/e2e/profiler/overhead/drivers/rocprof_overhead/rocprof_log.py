# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Parse rocprofv3 stderr for timing phases and queue-interception decisions."""

from dataclasses import dataclass, field
import re

_PHASE_RE = re.compile(r"\[rocprofv3\] (tool initialization|output generation|tool finalization)" r" ::\s+([\d.]+) sec")
_QI_RE = re.compile(r"ROCPROFILER_QUEUE_INTERPOSITION=(true|false)")
_RESULT_RE = re.compile(r"Opened result file: (\S+)")
# Warning-level lines (printed at the default log level) for a queue replaced by a ROCr InterceptQueue.
# hsa/queue_controller.cpp:230-237 (rocm-systems 25004c63 / 8fb40e82) prints "priority and CU mask"; SDKs before
# 2026-10 printed "CU-mask" (queue_controller.cpp:213). One line per replaced queue counts once.
_PRIORITY_DROP_RE = re.compile(
    r"\[queue-intercept\] replacing hsa_amd_queue_create queue"
    r"|priority and CU[- ]mask from the descriptor are not preserved"
)
# registration.cpp: ROCPROFILER_QUEUE_INTERPOSITION=true asked for, but a context needs the legacy path (warning level).
_FALLBACK_RE = re.compile(r"Falling back to non-inline\s+intercept")
# Info-level lines (only with --log-level info).
_LEGACY_CREATE = "creating queue via LEGACY path"
_INLINE_CREATE = "via INLINE path"


@dataclass
class RocprofLog:
    phases_s: dict[str, float] = field(default_factory=dict)
    queue_interposition: bool | None = None
    priority_dropped_warnings: int = 0
    inline_fallback_warnings: int = 0
    legacy_queue_creates: int = 0
    inline_queue_creates: int = 0
    result_files: list[str] = field(default_factory=list)

    @property
    def observed_queue_path(self) -> str:
        """``legacy`` if HIP queues were replaced, ``inline`` if confirmed inline,
        ``not_legacy`` when only the absence of the (warning-level) replacement
        message is known.  The decision line itself is info-level and is only
        present with ``--log-level info``."""
        if self.priority_dropped_warnings or self.legacy_queue_creates or self.inline_fallback_warnings:
            return "legacy"
        if self.queue_interposition is not None:
            return "inline" if self.queue_interposition else "legacy"
        if self.inline_queue_creates:
            return "inline"
        return "not_legacy"

    def matches(self, expected: str | None) -> bool | None:
        if expected is None:
            return None
        observed = self.observed_queue_path
        if expected == "legacy":
            return observed == "legacy"
        return observed != "legacy"

    def to_dict(self):
        d = dict(self.__dict__)
        d["observed_queue_path"] = self.observed_queue_path
        return d


def parse(text: str) -> RocprofLog:
    log = RocprofLog()
    for name, value in _PHASE_RE.findall(text):
        # The first application process reports last; keep the largest value so
        # profiled helper subprocesses (sh -c ...) do not mask it.
        key = name.replace(" ", "_")
        log.phases_s[key] = max(log.phases_s.get(key, 0.0), float(value))
    qi = _QI_RE.findall(text)
    if qi:
        log.queue_interposition = qi[-1] == "true"
    log.priority_dropped_warnings = sum(1 for line in text.splitlines() if _PRIORITY_DROP_RE.search(line))
    log.inline_fallback_warnings = len(_FALLBACK_RE.findall(text))
    log.legacy_queue_creates = text.count(_LEGACY_CREATE)
    log.inline_queue_creates = text.count(_INLINE_CREATE)
    log.result_files = _RESULT_RE.findall(text)
    return log

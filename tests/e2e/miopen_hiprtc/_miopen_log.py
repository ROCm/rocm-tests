# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Parse the MIOpen runtime log written at log level 6 with option logging on."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

_MISSED = re.compile(r'Unable to load binary for:\s*"?([^";\s]+)')
_LOADED = re.compile(r'Successfully loaded binary for:\s*"?([^";\s]+)')
_SAVED = re.compile(r'Saving binary for:\s*"?([^";\s]+)')
_API_CALL = re.compile(r"\b(miopen[A-Z]\w*)\(")
_RNN_MODE = re.compile(r"\brnnMode = (\d+)")
_COMPILE_OPTIONS = re.compile(r"\[LogOptions\]\s*(.*)")
_INCLUDE_FLAG = re.compile(r'(?:-I|-isystem|-idirafter|-iquote|/imsvc)\s*("[^"]+"|\S+)')
_FAILURE = re.compile(
    r"HIPRTC_ERROR\w*|fatal error:|[^\s]' file not found|Code object build failed|^MIOpen(?:\([^)]*\))?: Error\b",
    re.IGNORECASE | re.MULTILINE,
)
_INCLUDE_CHAIN = re.compile(r"^\s*In file included from (.+)$", re.MULTILINE)
_MAX_REPORTED_LINES = 20


@dataclass(frozen=True)
class MiopenLog:
    """What one MIOpen process logged about kernel compilation and API use."""

    missed: tuple[str, ...]
    loaded: tuple[str, ...]
    saved: tuple[str, ...]
    failures: tuple[str, ...]
    compile_options: tuple[str, ...]
    include_paths: tuple[str, ...]
    include_chain: tuple[str, ...]
    api_calls: Counter
    rnn_modes: frozenset[int]

    @property
    def uncompiled(self) -> tuple[str, ...]:
        """Kernels with more cache misses than saves; one kernel name can be built with several option sets."""
        return tuple(sorted(Counter(self.missed) - Counter(self.saved)))

    def calls_matching(self, pattern: str) -> int:
        """Return how many logged MIOpen API calls match the regular expression."""
        regex = re.compile(pattern)
        return sum(count for name, count in self.api_calls.items() if regex.fullmatch(name))


def parse_miopen_log(text: str) -> MiopenLog:
    """Extract compilation events, failures, compile options and API calls from *text*."""
    options = tuple(match.group(1).strip() for match in _COMPILE_OPTIONS.finditer(text))
    includes: list[str] = []
    for line in options:
        includes.extend(token.strip('"') for token in _INCLUDE_FLAG.findall(line))
    failures = tuple(line.strip() for line in text.splitlines() if _FAILURE.search(line))
    return MiopenLog(
        missed=tuple(_MISSED.findall(text)),
        loaded=tuple(_LOADED.findall(text)),
        saved=tuple(_SAVED.findall(text)),
        failures=failures[:_MAX_REPORTED_LINES],
        compile_options=options[:_MAX_REPORTED_LINES],
        include_paths=tuple(dict.fromkeys(includes)),
        include_chain=tuple(dict.fromkeys(_INCLUDE_CHAIN.findall(text)))[:_MAX_REPORTED_LINES],
        api_calls=Counter(_API_CALL.findall(text)),
        rnn_modes=frozenset(int(mode) for mode in _RNN_MODE.findall(text)),
    )

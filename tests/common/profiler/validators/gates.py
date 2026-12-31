# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hardware gates: why a test cannot run on this GPU, as a skip reason or an UNSUPPORTED verdict.

Built on the hardware profile of ``tests/common/profiler/hw_profile.py`` (one profile per session and GPU, the same for
rocprofv3, rocprof-sys and rocprof-compute tests). Like ``hw_profile.supports``, a gate treats *unknown* as *not
unsupported*: when the profile could not read a fact, the test runs and shows the tool's own error, it is not skipped.

``require`` returns an UNSUPPORTED :class:`~tests.common.profiler.verdict.Verdict`, which ``verdict.outcome`` turns into
``pytest.skip("TEST PLATFORM: ...")``; the other functions return the reason text (or None) for tests that decide
themselves.
"""

from __future__ import annotations

from collections.abc import Iterable

from tests.common.profiler import hw_profile
from tests.common.profiler.verdict import UNSUPPORTED, Verdict

# the feature names ``hw_profile.supports`` knows, with the text used in a reason
FEATURES: dict[str, str] = {
    "pcs": "PC sampling",
    "pcs_host_trap": "PC sampling method 'host_trap'",
    "pcs_stochastic": "PC sampling method 'stochastic'",
    "spm": "streaming performance monitor (SPM)",
    "att": "advanced thread trace (ATT)",
    "xnack": "XNACK",
}

_PCS_METHODS = ("host_trap", "stochastic")


def unsupported_reason(feature: str, prof: dict) -> str | None:
    """None when the GPU supports *feature* (a key of :data:`FEATURES`), else the reason text."""
    if feature not in FEATURES:
        raise ValueError(f"unknown feature {feature!r}; known: {sorted(FEATURES)}")
    if hw_profile.supports(feature, prof):
        return None
    return f"{FEATURES[feature]} is not supported on {prof.get('gfx') or 'this GPU'}"


def pc_sampling_skip_reason(method: str, prof: dict) -> str | None:
    """None when PC sampling *method* (``host_trap`` or ``stochastic``) is supported, else the reason text."""
    if method not in _PCS_METHODS:
        raise ValueError(f"unknown PC sampling method {method!r}; known: {list(_PCS_METHODS)}")
    return unsupported_reason(f"pcs_{method}", prof)


def missing_counters(names: Iterable[str], prof: dict) -> list[str]:
    """The counters of *names* the GPU has neither under that name nor under its family equivalent."""
    return [n for n in names if not hw_profile.counter(n, prof)]


def arch_reason(prof: dict, allowed: Iterable[str]) -> str | None:
    """None when the GPU's gfx name starts with one of *allowed* (``"gfx9"``, ``"gfx94"``, ``"gfx950"``), else the
    reason text. Unknown gfx name (profile without it): None."""
    prefixes = tuple(allowed)
    gfx = prof.get("gfx") or ""
    if not gfx or not prefixes or gfx.startswith(prefixes):
        return None
    return f"{gfx} is not one of the architectures this test covers ({', '.join(prefixes)})"


def require(
    prof: dict,
    features: Iterable[str] = (),
    counters: Iterable[str] = (),
    arch: Iterable[str] = (),
) -> Verdict | None:
    """An UNSUPPORTED verdict naming every missing *feature*, *counter* and architecture mismatch, or None when the GPU
    has them all."""
    reasons = [r for f in features if (r := unsupported_reason(f, prof))]
    absent = missing_counters(counters, prof)
    if absent:
        reasons.append(f"counters not available on {prof.get('gfx') or 'this GPU'}: {', '.join(absent)}")
    if (r := arch_reason(prof, arch)) is not None:
        reasons.append(r)
    if not reasons:
        return None
    return Verdict(UNSUPPORTED, reason="; ".join(reasons))

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Find the zero-size guard in the hipstdpar v1 interposer header.

``__hipstdpar_aligned_alloc`` allocates with libc memalign and then calls
hipMemAdvise on the block, which rejects a zero-length range. A fixed header
returns before that call when the requested size is zero.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from tests.e2e.compiler.hipstdpar._constants import ALIGNED_ALLOC_FUNCTION

# A test of n against zero: n == 0, 0 == n, n == 0u, !n and the like.
_ZERO_TEST = r"(?:\bn\s*==\s*0[uUlL]*\b|\b0[uUlL]*\s*==\s*n\b|!\s*n\b)"
# `if (<condition>) return ...`, the condition allowing one level of nested
# parentheses, as in `__builtin_expect(n == 0, 0)`.
_GUARD = re.compile(r"if\s*\((?P<cond>(?:[^()]|\([^()]*\))*)\)\s*(?:\{\s*)?return\b[^;]*;(?:\s*\})?")
# The call, not the word: a fixed header names hipMemAdvise in a comment too.
_ADVISE_CALL = re.compile(r"\bhipMemAdvise\s*\(")


class GuardAudit(NamedTuple):
    """What the audit found in ``__hipstdpar_aligned_alloc``."""

    defined: bool  # the function is defined in the header
    advises: bool  # the function calls hipMemAdvise
    guard: str | None  # the statement that returns before hipMemAdvise


def strip_comments(text: str) -> str:
    """Remove C and C++ comments."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def function_body(text: str, name: str) -> str:
    """The body of the definition of ``name``, braces included, or ''."""
    for match in re.finditer(r"\b" + re.escape(name) + r"\s*\(", text):
        depth, index = 0, match.end() - 1
        # Skip the parameter list, then expect a body rather than a ';'.
        while index < len(text):
            if text[index] == "(":
                depth += 1
            elif text[index] == ")":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        rest = re.match(r"[^;{]*\{", text[index + 1 :])
        if not rest:
            continue
        start = index + 1 + rest.end()
        depth, end = 1, start
        while end < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        return text[start - 1 : end]
    return ""


def find_guard(body: str) -> str | None:
    """The early return for n == 0 that precedes the first hipMemAdvise call."""
    call = _ADVISE_CALL.search(body)
    for match in _GUARD.finditer(body[: call.start()] if call else body):
        if re.search(_ZERO_TEST, match.group("cond")):
            return " ".join(match.group(0).split())
    return None


def audit(header_text: str) -> GuardAudit:
    """Audit the text of ``interpose_allocations_v1.hpp``."""
    body = function_body(strip_comments(header_text), ALIGNED_ALLOC_FUNCTION)
    return GuardAudit(defined=bool(body), advises=bool(_ADVISE_CALL.search(body)), guard=find_guard(body))

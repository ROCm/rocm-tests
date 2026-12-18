# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Constants for the hipstdpar zero-size allocation tests."""

from __future__ import annotations

RESULT_PREFIX = "##ZERO_SIZE_RESULT##"
CASE_TIMEOUT_S = 120.0

# Interposer variants built with --hipstdpar-interpose-alloc: the default
# (v1: libc memalign + hipMemAdvise) and the hipMallocManaged-based v0.
VARIANTS = ("v1", "v0")
# --hipstdpar without allocation interposition: libc's own answers.
REFERENCE_VARIANT = "reference"

V1_HEADER_RELPATH = "include/thrust/system/hip/hipstdpar/impl/interpose_allocations_v1.hpp"
ALIGNED_ALLOC_FUNCTION = "__hipstdpar_aligned_alloc"

CXX_CASES = (
    "operator_new",
    "operator_new_array",
    "operator_new_distinct",
    "operator_new_aligned",
    "operator_new_array_overaligned",
    "operator_new_nothrow",
    "operator_new_aligned_nothrow",
    "allocator_allocate",
)
# realloc/reallocarray of a null pointer are malloc in disguise, and memalign is
# rewritten to __hipstdpar_aligned_alloc; all reach the same zero-length path.
C_CASES = (
    "malloc",
    "calloc",
    "aligned_alloc",
    "memalign",
    "posix_memalign",
    "realloc_null",
    "reallocarray_null",
)

# The interposed functions the probe's own code must call.
REQUIRED_CALLS = frozenset(
    {
        "__hipstdpar_operator_new",
        "__hipstdpar_operator_new_aligned",
        "__hipstdpar_operator_new_nothrow",
        "__hipstdpar_operator_new_aligned_nothrow",
        "__hipstdpar_malloc",
        "__hipstdpar_calloc",
        "__hipstdpar_aligned_alloc",
        "__hipstdpar_posix_aligned_alloc",
        "__hipstdpar_realloc",
        "__hipstdpar_realloc_array",
    }
)

# What the interposer's abort path prints. Any of these in a run's output is the
# failure signature, whatever the exit code says.
FAILURE_SIGNATURES = (
    "Failed __hipstdpar_operator_new_aligned",
    "terminate called after throwing",
)

FAULT_PATTERNS = (
    r"Memory access fault by GPU node",
    r"HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION",
    r"HSA_STATUS_ERROR_MEMORY_FAULT",
    r"hipErrorIllegalAddress",
)

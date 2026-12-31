# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Output validators shared by the rocprofv3, rocprof-systems and rocprof-compute tests.

A validator reads one tool output (csv, json, rocpd database, thread-trace payload, Perfetto trace, rocprof-compute
profile) and records its check results in a :class:`~tests.common.profiler.validators.base.Checks`, which turns into a
:class:`~tests.common.profiler.verdict.Verdict` (so known defects and skips map to pytest outcomes the same way as for
the defect-regression cases).
"""

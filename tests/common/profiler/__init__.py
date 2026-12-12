# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared helpers for profiler tests (rocprofv3, rocprofiler-sdk, torch.profiler, Triton Proton).

Controller side: command builders (``command``), node access and staging (``node``), the no-output stall watcher
(``run``), verdict mapping to pytest outcomes (``verdict``), privilege and risky-test gates (``priv``, ``risky``),
GPU-idle checks (``gpu_idle``) and the per-session hardware profile cache (``hw_profile``).
Node side (standard library only, staged to the GPU node; drivers find it through ROCM_TEST_PROFILER_NODE_HELPER):
``node_helper/profiler_node.py`` (the run wrapper and other subcommands), ``attach_session`` (live attach sessions),
``procs`` (process trees, bounded runs, GPU holders), ``privileged`` (commands as root), ``klog`` (kernel log),
``stacks`` (thread stacks of hung processes), ``refusal`` (what counts as a refusal) and ``rocprofv3_options`` (the
one list of rocprofv3 options, constraints and interactions).
"""

#!/usr/bin/env bash
# MIT License
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD="${BUILD_DIR:-$SCRIPT_DIR/build}"
BIN="${1:-$BUILD/hwq_multistream_throughput_bench}"
OUT="${2:-$SCRIPT_DIR/results/profiler_run}"
MODE="${DEBUG_HIP_DYNAMIC_QUEUES:-2}"

mkdir -p "$OUT"
export DEBUG_HIP_DYNAMIC_QUEUES="$MODE"

if command -v rocprofv3 >/dev/null 2>&1; then
  rocprofv3 --output-format pftrace -d "$OUT" -- "$BIN" --streams=8 --kernels=16 --iters=64 || true
elif command -v rocprof >/dev/null 2>&1; then
  rocprof --stats -o "$OUT/rocprof.csv" "$BIN" --streams=8 --kernels=16 --iters=64 || true
else
  echo "No rocprofv3/rocprof in PATH; running binary without profiler."
  "$BIN" --streams=8 --kernels=16 --iters=64
fi

if [[ -f "$SCRIPT_DIR/analyze_traces.py" ]]; then
  python3 "$SCRIPT_DIR/analyze_traces.py" "$OUT" || true
fi

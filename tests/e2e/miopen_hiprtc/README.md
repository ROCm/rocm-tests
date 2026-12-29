# MIOpen runtime compilation (HIPRTC) on Windows

**Test name:** `miopen_hiprtc` (cold-cache HIPRTC via PyTorch)

**Test type:** Functional / regression (positive). Clean and `dev_tools` nodes
are held to the same pass criteria.

Functional tests for MIOpen kernels compiled at runtime through HIPRTC, starting
from an empty kernel cache. Driven through PyTorch on a Windows node. The suite
records the GPU architecture and the node's toolchain (clean ROCm install versus
MSVC Build Tools + Windows SDK) on every test.

## Flow

```mermaid
flowchart TD
  A[Fresh MIOpen cache + AMD_COMGR_CACHE=0] --> B[PyTorch op fwd/bwd or training loop]
  B --> C{MIOpen enabled?}
  C -->|yes| D[Parse MIOpen log: API / miss / save / HIPRTC]
  C -->|no| E[Fallback: no MIOpen API or compile]
  D --> F[Assert compile success + numeric vs CPU]
  E --> G[Assert operator still correct]
  F --> H[Pass / Fail with diagnostics]
  G --> H
```

## What is covered

| Test | What it does |
|------|----------------|
| `test_batchnorm2d_fwd_bwd_cold_cache` | BatchNorm2d forward + backward (fp32 and fp16 input, fp32 weights) |
| `test_gru_fwd_bwd_cold_cache` | Two-layer GRU forward + backward |
| `test_lstm_fwd_bwd_cold_cache` | Two-layer LSTM forward + backward |
| `test_batchnorm_gru_lstm_training_loop_cold_cache` | Short BatchNorm2d + GRU + LSTM training loop |
| `test_miopen_disabled_uses_native_kernels` | Same operators with MIOpen disabled in PyTorch |
| `test_miopen_log_parser` (CPU-only) | Parser and pass/fail rules (no GPU) |

Pytest collects **22** items from these cases (parametrization + 14 parser unit
tests).

Operator coverage is BatchNorm2d, GRU and LSTM. BatchNorm1d and BatchNorm3d are
not covered.

## Pass / fail criteria

The criteria are the same on `clean` and `dev_tools` nodes. Pin a job with
`ROCM_TEST_WINDOWS_TOOLCHAIN` when needed.

### Cold-cache cases

A cold-cache test **passes** only when all of the following hold:

1. The workload process exits 0 and prints a result line.
2. MIOpen API calls for the operator (forward and backward) appear in the log, with the
   GRU and/or LSTM mode for the recurrent operators (GRU mode `3`, LSTM mode `2`).
3. At least one kernel misses the empty cache and every missed kernel is built and saved.
4. No HIPRTC / COMGR failure lines are logged.
5. Numerical checks against a CPU float32 reference succeed. Enforced in
   `src/miopen_hiprtc_workload.py` (`_TOLERANCE` / `_LOSS_TOLERANCE`):
   - Operators: max relative difference `diff / max(1.0, |ref|)` ≤ `1e-4` (float32)
     or ≤ `1e-2` (float16) on forward output and all gradients; gradients are finite
     and the input gradient is non-zero.
   - Training loop: each step’s loss differs from the CPU by at most `1e-3` absolute,
     every loss is finite, and the final loss is lower than the first.
6. The temporary MIOpen cache is non-empty after a successful compile.

A cold-cache test **fails** when any of the above is false. The failure message
includes HIPRTC options, include paths / include chain, compiler failure lines,
toolchain label, environment snapshot, and a stderr tail.

A HIPRTC error on a clean install (no MSVC STL / Windows SDK headers), such as a
missing `<type_traits>`, is the regression this suite detects. MIOpen builds
whose HIPRTC kernel includes still depend on host headers fail there.

### MIOpen-disabled controls

**Pass** when the operator still runs correctly with
`torch.backends.cudnn.enabled=False` and no MIOpen API call, kernel lookup, or
compile failure is logged for that path.

### Parser unit tests

All `test_miopen_log_parser.py` cases **pass** without a GPU.

### Fail summary

| Cases | Fail when |
|-------|-----------|
| Cold-cache | Missing MIOpen path, HIPRTC compile failure, numerical mismatch beyond the tolerances above, or empty kernel cache after a reported compile |
| MIOpen-disabled | The operator fails, or MIOpen is still used |
| Any GPU case | Toolchain pin mismatch |

## Layout

| Path | Role |
|------|------|
| `src/miopen_hiprtc_workload.py` | Node-side PyTorch workload (cold cache + MIOpen logging) |
| `conftest.py` | Runner fixture, toolchain pin, Allure attachments |
| `_miopen_log.py` | MIOpen log parser |
| `_checks.py` | Pass/fail rules and diagnostics |
| `test_miopen_hiprtc.py` | GPU tests (`os.windows`, `ci.nightly`) |
| `test_miopen_log_parser.py` | CPU-only parser / check unit tests (`ci.pr`) |

## Prerequisites

- Windows host with an AMD GPU and ROCm for Windows.
- A Python interpreter that has ROCm PyTorch installed (the framework's Linux
  PyTorch provisioner is not used here). Set `ROCM_TEST_TORCH_PYTHON` to that
  interpreter; do not use `require_torch` / `torch_python` for this suite.
  Workloads still run through `target_executor`, not `subprocess`.
- Toolchain jobs:
  - `dev_tools`: Visual Studio Build Tools + Windows SDK present.
  - `clean`: no MSVC STL / Windows SDK headers.

## Environment variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `ROCM_TEST_TORCH_PYTHON` | Yes | Absolute path to the node Python that has ROCm PyTorch |
| `ROCM_TEST_WINDOWS_TOOLCHAIN` | No | Pin the job to `clean` or `dev_tools`. Mismatch fails the run |

## How to run

From the repo root on a Windows machine (or a Windows remote node):

```bash
# Point at the Python that has ROCm PyTorch
set ROCM_TEST_TORCH_PYTHON=C:\path\to\python.exe

# Optional: pin this job to a clean install or to Build Tools + SDK
set ROCM_TEST_WINDOWS_TOOLCHAIN=dev_tools

# Collect (no GPU)
pytest tests/e2e/miopen_hiprtc --collect-only -q --no-gpu

# CPU-only parser / check tests (PR gate)
pytest tests/e2e/miopen_hiprtc/test_miopen_log_parser.py --no-gpu -v

# Full GPU suite
pytest tests/e2e/miopen_hiprtc -m "hw.gpu" --gpu-arch gfx1200 -v

# One operator
pytest tests/e2e/miopen_hiprtc/test_miopen_hiprtc.py::test_batchnorm2d_fwd_bwd_cold_cache -v --gpu-arch gfx1200
```

PowerShell equivalents:

```powershell
$env:ROCM_TEST_TORCH_PYTHON = "C:\path\to\python.exe"
$env:ROCM_TEST_WINDOWS_TOOLCHAIN = "dev_tools"
pytest tests/e2e/miopen_hiprtc -m "hw.gpu" --gpu-arch gfx1200 -v
```

Remote Windows node (**untested**; the workload script is meant to be staged
through the executor):

```bash
pytest tests/e2e/miopen_hiprtc -m "hw.gpu" --remote-node host.yaml --gpu-arch gfx1200 -v
```

`os.windows` is evaluated on the machine running pytest. Drive the suite from a
Windows host, or use a Windows coordinator, when collecting the GPU tests.

## Validation status

Still pending:

- A passing cold-cache run on a `clean` node.
- gfx1151.
- Remote Windows nodes.
- CI jobs for the `clean` and `dev_tools` configurations.

## Notes

- Each run creates a fresh temporary MIOpen cache; the user's global MIOpen
  cache is not modified.
- Compiling every kernel from a cold cache can take several minutes; the run
  timeout is 1500 seconds (`RUN_TIMEOUT_SECS` in `_constants.py`).
- These tests do not require `--rock-dir`. The ROCm runtime comes from the
  PyTorch / ROCm wheels installed in the Python named by `ROCM_TEST_TORCH_PYTHON`.

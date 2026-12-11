# ROCm Graph + Profiling Deadlock Detection Tests

Pytest-based test suite that detects deadlocks, hangs, and regressions caused by packet/signal reordering when the PyTorch profiler is active during CUDA/HIP graph capture and replay on ROCm GPUs. Tests exercise ~1B-parameter GPT models in bfloat16 to match real-world vendor benchmarking workloads (gpt-3-6.7B field scenario).

## Test Overview

| Test File                          | Class                           | # Subtests      |
| ---------------------------------- | ------------------------------- | --------------- |
| `test_graph_profiling.py`          | `TestGraphReplayUnderProfiling` | 4               |
|                                    | `TestProfilerGraphBlocker`      | 3               |
|                                    | **Classes: 2**                  | **Total: 7**    |
| `test_fusion_toggles.py`           | `TestFusionToggleGraph`         | 10              |
|                                    | `TestHeavyBatchFusion`          | 3               |
|                                    | **Classes: 2**                  | **Total: 13**   |
| `test_high_freq_capture.py`        | `TestHighFreqCapture`           | 5               |
|                                    | **Classes: 1**                  | **Total: 5**    |
| `test_signal_dependency_stress.py` | `TestSignalDependencyCycle`     | 5               |
|                                    | `TestSignalPoolStress`          | 7               |
|                                    | **Classes: 2**                  | **Total: 12**   |
| `test_batch_backend_variants.py`   | `TestBatchSizeSensitivity`      | 8               |
|                                    | `TestBackendVariants`           | 7               |
|                                    | **Classes: 2**                  | **Total: 15**   |
| `test_capture_abort_watchdog.py`   | `TestCaptureAbort`              | 4               |
|                                    | `TestWatchdogTimeout`           | 5               |
|                                    | **Classes: 2**                  | **Total: 9**    |
| `test_e2e_pipeline.py`             | `TestE2EPipeline`               | 6               |
|                                    | **Classes: 1**                  | **Total: 6**    |
| **Grand Total**                    | **12 Classes**                  | **67 Subtests** |

---

## Prerequisites

- ROCm-compatible GPU (CUDA/HIP)
- PyTorch with ROCm support (`torch.cuda` / HIP backend)
- Python packages: `pytest`
- Optional: `pytest-html` for HTML report generation

```bash
pip install pytest pytest-html
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.1
```

OR

```bash
**Take Any Pytorch docker from the latest release**
```

## Set Up Environment

```bash
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
```

## Usage

```bash
./run_all.sh                       # Run all tests
./run_all.sh --tier1               # Run Tier-1 blocker tests only
./run_all.sh -k "TestSignal"       # Run specific test class/pattern
./run_all.sh --html=report.html    # Generate HTML report

pytest -v test_graph_profiling.py  # Run a single test file
```

## Environment Variables

| Variable                | Default | Purpose                           |
| ----------------------- | ------- | --------------------------------- |
| `PROFILING`             | `1`     | Enable PyTorch profiler           |
| `USE_GRAPH`             | `1`     | Enable CUDA graph capture/replay  |
| `HIP_LAUNCH_BLOCKING`   | `0`     | Synchronous kernel launch (debug) |
| `ROCBLAS_USE_HIPBLASLT` | `1`     | Use hipBLASLt for BLAS operations |
| `MIOPEN_FIND_MODE`      | `3`     | MIOpen kernel search mode         |
| `MIOPEN_FIND_ENFORCE`   | `3`     | MIOpen kernel enforcement mode    |

---

## Shared Infrastructure (`conftest.py`)

Provides fixtures, model definitions, and utilities used across all tests:

- **Fixtures:** `device` (GPU selection), `profiler_dir` (trace output), `deadlock_watchdog` (SIGALRM-based timeout), `clean_extension_cache`
- **Models:** `GPTModel` (~1B-param GPT-like), `FusableConvNet` (BN/Conv/Linear fusion patterns), `AttentionModel` (scaled dot-product attention paths)
- **Helpers:** `capture_graph()`, `replay_and_sync()`, `make_profiler()`, `measure_step_times()`, `assert_traces_valid()`, `assert_no_hang()`
- **Constants:** `DEADLOCK_TIMEOUT_SEC=120`, `NO_PROGRESS_THRESHOLD_SEC=60`, `REGRESSION_TOLERANCE_PCT=10`

---

## Test Files and Subtests

### 1. `test_graph_profiling.py` — Graph Replay Under Profiling

Detects deadlocks from packet/signal reordering when profiling is active during CUDA graph capture and replay. Institutionalizes the exact field repro as a Tier-1 blocker.

#### Class: `TestGraphReplayUnderProfiling`

| Subtest                                       | Description                                                                                                                                              |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_graph_replay_completes_with_profiling`  | **Tier-1.** Runs 15 replay steps with a ~1B-param bfloat16 GPT model. Asserts all steps complete without hanging and profiler trace files are generated. |
| `test_profiler_artifacts_are_parsable`        | Replays 8 steps and verifies that profiler output files are valid, parsable JSON traces.                                                                 |
| `test_no_watchdog_trigger_during_replay`      | Runs 15 steps and asserts no individual step exceeds the 60s no-progress threshold.                                                                      |
| `test_iteration_time_comparable_across_steps` | Runs 5 warmup replays then 15 profiled steps. Asserts no step regresses beyond 10x the median time (catches outlier hangs).                              |

#### Class: `TestProfilerGraphBlocker`

| Subtest                                 | Description                                                                                                                                       |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_exact_repro_config_bfloat16`      | **Tier-1.** Exact reproduction of the field config: ~1B-param model, bfloat16, batch_size=2, 15 steps with profiling+graphs enabled. |
| `test_profiling_without_graph_baseline` | Sanity baseline with `USE_GRAPH=0`: runs eager-mode inference with profiling to confirm profiling alone works.                                    |
| `test_graph_without_profiling_baseline` | Sanity baseline with `PROFILING=0`: runs graph replay without profiling to confirm graphs alone work.                                             |

---

### 2. `test_fusion_toggles.py` — Fusion Toggle Combinations

Ensures operator fusion (BN+act, Conv+act, Linear+act) does not cause ordering issues when profiling and graphs are both enabled.

#### Class: `TestFusionToggleGraph`

| Subtest                                      | Description                                                                                                                                                                          |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `test_fusion_combo_completes_with_profiling` | Parametrized across all 8 combinations of `{use_bn, use_conv_act, use_linear_act}`. Each combo runs 30 iterations of graph replay with profiling. Verifies no hang and valid traces. |
| `test_all_fusions_enabled`                   | Maximum fusion scenario: all three fused paths active with a larger model (128 channels, 4x4 batch, 64x64 input).                                                                    |
| `test_no_fusions_enabled`                    | Baseline with all fusions disabled to establish a reference.                                                                                                                         |

#### Class: `TestHeavyBatchFusion`

| Subtest                                | Description                                                                                                                                                  |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `test_attention_fusion_50_iterations`  | 55 iterations of SDPA-based attention graph replay with a ~1B-param bfloat16 attention model. Stresses fusion+profiling interaction.                         |
| `test_transformer_fusion_heavy_replay` | 55 iterations of ~1B-param GPT model graph replay with all fusions enabled. Asserts multiple trace files generated.                                          |
| `test_mixed_conv_attention_fusion`     | Captures and replays both a ConvNet graph and an AttentionModel graph in the same profiling session (20 interleaved steps). Detects cross-model state leaks. |

---

### 3. `test_high_freq_capture.py` — High-Frequency Graph Capture/Re-capture

Exposes accumulation bugs in profiling markers across repeated capture/replay cycles. Detects progressive slowdowns and stalls caused by marker residue from prior captures.

#### Class: `TestHighFreqCapture`

| Subtest                                          | Description                                                                                                                                                        |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `test_100_capture_replay_cycles`                 | 100 cycles of capture-then-replay. Each cycle creates a fresh graph, replays it, and destroys it. Asserts every cycle completes within 60s.                        |
| `test_200_capture_replay_cycles_stress`          | Extended 200-cycle stress test for marker accumulation bugs. 600s timeout.                                                                                         |
| `test_no_progressive_slowdown`                   | 100 cycles, then compares average replay time of the first half vs. second half. Asserts the second half is not more than 3x slower (detects gradual degradation). |
| `test_profiler_markers_consistent_across_cycles` | 80 cycles using a `FusableConvNet` model. Verifies that profiler produces valid markers throughout and generates at least 3 trace files.                           |
| `test_multi_replay_per_capture`                  | 50 capture cycles, each with 5 replays per captured graph (250 total replays). Detects per-graph marker accumulation.                                              |

---

### 4. `test_signal_dependency_stress.py` — Signal Dependency & Pool Stress

Validates that command submission avoids circular waits when profiling markers are present across multiple CUDA streams and varying HIP signal pool sizes.

#### Class: `TestSignalDependencyCycle`

| Subtest                                     | Description                                                                                                                                  |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_multi_stream_event_dependencies`      | 4 streams with chained cross-stream event dependencies (stream N waits on stream N-1). 20 iterations under profiling.                        |
| `test_reverse_ordered_event_waits`          | Records events on 4 streams then waits in reverse order on stream 0 to provoke potential circular dependencies.                              |
| `test_many_streams_event_fan_out`           | Fan-out pattern: 1 producer stream broadcasts via event to 16 consumer streams. 15 iterations under profiling.                               |
| `test_graph_capture_with_multi_stream_sync` | Graph capture on stream 1, replayed with event-based sync to stream 2 running independent work. 15 steps under profiling.                    |
| `test_no_hard_hang_on_risky_ordering`       | 8 streams with near-circular event dependencies (each stream waits on the previous). 30 iterations checking each sync stays under threshold. |

#### Class: `TestSignalPoolStress`

| Subtest                              | Description                                                                                                                |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `test_varying_signal_pool_sizes`     | Parametrized across `ROC_SIGNAL_POOL_SIZE` values {8, 64, 256, 1024}. Runs graph replay under profiling at each pool size. |
| `test_small_pool_no_starvation`      | Pool size=4: 30 graph replay steps to verify no signal starvation with minimal pool.                                       |
| `test_large_pool_no_regression`      | Pool size=4096: 15 steps to verify large pools don't regress performance.                                                  |
| `test_pool_stress_with_many_streams` | Pool size=16 + 8 streams with chained events, 50 iterations. Maximum signal pressure scenario.                             |

---

### 5. `test_batch_backend_variants.py` — Batch Size & Backend Variants

Detects topology-sensitive regressions across batch sizes and backend-specific execution paths (FlashAttention, Aiter).

#### Class: `TestBatchSizeSensitivity`

| Subtest                                     | Description                                                                                                                         |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `test_graph_profiling_across_batch_sizes`   | Parametrized across batch sizes {1, 2, 8}. ~1B-param model, 15 replay steps with profiling. Asserts no deadlocks at any batch size. |
| `test_profiler_completeness_per_batch_size` | Parametrized across batch sizes {1, 2, 8}. 10 steps, validates profiler traces are complete and parsable for each batch size.       |
| `test_batch_size_1_minimal_topology`        | Batch size=1 with ~1B-param model: simplest graph topology, 15 steps, hang detection.                                               |
| `test_batch_size_8_larger_topology`         | Batch size=8 with ~1B-param model: most complex graph topology, 15 steps, hang and trace validation.                                |

#### Class: `TestBackendVariants`

| Subtest                                  | Description                                                                                                                                               |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_flash_attention_toggle`            | Parametrized `{True, False}`. Tests graph profiling with FlashAttention enabled vs. Math backend fallback. Skips gracefully if backend unavailable.       |
| `test_memory_efficient_attention_toggle` | Parametrized `{True, False}`. Tests memory-efficient attention backend vs. Math backend with profiling+graphs.                                            |
| `test_aiter_backend_toggle`              | Parametrized `USE_AITER={0, 1}`. Verifies profiling+graphs work with Aiter backend enabled and disabled.                                                  |
| `test_all_backends_sequential`           | Runs all three SDPA backends (Flash, Math, Efficient) sequentially in the same profiling session. Detects residual state issues between backend switches. |

---

### 6. `test_capture_abort_watchdog.py` — Capture Abort & Watchdog Timeouts

Verifies clean teardown on graph capture failures and ensures graceful failure (not permanent hang) under timeout/watchdog scenarios.

#### Class: `TestCaptureAbort`

| Subtest                                        | Description                                                                                                                                       |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_invalid_op_aborts_capture_cleanly`       | Injects an uncapturable CPU-to-GPU transfer inside a graph capture region. Asserts the capture raises an exception instead of deadlocking.        |
| `test_subsequent_capture_succeeds_after_abort` | After a failed capture (bad model), immediately captures a valid model. Verifies the runtime recovers and replay works.                           |
| `test_no_lingering_signals_after_abort`        | After capture failure, performs a full profiled graph replay session with a GPT model. Detects residual signal interference from the prior abort. |
| `test_repeated_abort_recovery_cycles`          | 10 cycles of intentional abort followed by successful capture+replay. Asserts failures don't accumulate across cycles.                            |

#### Class: `TestWatchdogTimeout`

| Subtest                                           | Description                                                                                                                 |
| ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `test_system_remains_responsive_under_load`       | 20 profiled graph replay steps with a GPT model. Asserts no individual step makes the system unresponsive (each under 60s). |
| `test_concurrent_streams_no_indefinite_hang`      | 8 concurrent CUDA streams running matrix multiplications, 20 iterations under profiling. Detects indefinite queue stalls.   |
| `test_graceful_timeout_with_artificial_cpu_delay` | Introduces 100ms CPU-side sleep between graph replays. Verifies CPU delays don't trigger GPU-side deadlocks.                |
| `test_rapid_sync_cycles_no_queue_stuck`           | 100 rapid graph replay + synchronize cycles. Asserts kernel queues never get stuck (each sync under 10s).                   |
| `test_mixed_graph_eager_with_profiling`           | Alternates between graph replay and eager-mode inference across 20 steps under profiling. Detects mode-switching hangs.     |

---

### 7. `test_e2e_pipeline.py` — End-to-End Vendor Benchmarking Pipeline

Simulates a real vendor benchmarking pipeline with forward/backward passes, optimizer steps, and graph capture. Implements A/B comparison infrastructure for cross-ROCm-drop regression detection.

#### Class: `TestE2EPipeline`

| Subtest                                                | Description                                                                                                                                                                  |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_full_training_pipeline_with_graph_and_profiling` | **Tier-1.** Full forward+backward+optimizer pipeline: ~1B-param bfloat16 model, 15 training steps with profiling. Validates no hang and valid trace output.                  |
| `test_inference_pipeline_with_graph_capture`           | Captures a ~1B-param model graph once, then replays 15 steps under profiling. Pure inference pipeline validation.                                                            |
| `test_pipeline_iteration_latency_stability`            | 15 training steps. Records per-step times, computes statistics (mean, median, min, max), saves results to JSON. Asserts no step exceeds 10x the median.                      |
| `test_pipeline_profiling_off_baseline`                 | Sanity baseline: runs 15 training steps with `PROFILING=0` and `USE_GRAPH=0` to confirm the model and optimizer work without graph/profiling overhead.                       |
| `test_a_b_comparison_framework`                        | Captures inference timing metrics (step times, mean/median in ms), device info, ROCm drop version, and profiler trace counts into a JSON file for cross-drop A/B comparison. |
| `test_multi_dtype_pipeline`                            | Runs 5 training steps each for `float32` and `bfloat16` with a ~1B-param model. Verifies the pipeline works across data types.                                               |

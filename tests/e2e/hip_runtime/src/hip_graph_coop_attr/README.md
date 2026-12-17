# HIP graph cooperative kernel-node attribute test

System test for a HIP defect: `hipKernelNodeAttributeCooperative` set on a
graph kernel node is stored and can be read back, but the node is still
launched non-cooperatively. A kernel that calls `grid.sync()` inside such a
node therefore misbehaves.

Existing defect The pytest wrapper marks the case `xfail(strict=False)`
so it reports under KNOWN_ISSUES until the fix lands, then becomes XPASS.

The graph node's launch path uses the cooperative flag captured when the node
was constructed and never consults the value written by
`hipGraphKernelNodeSetAttribute`.

## What the test does

The kernel has every block publish a value, call `grid.sync()`, then read the
neighbouring block's value. The output is only correct when the whole grid
really synchronizes, so a non-cooperative launch cannot pass by accident.

Three phases run, each in its own process so that a GPU fault or a hang in one
phase does not take down the harness:

| Phase    | What it does                                                        |
| -------- | ------------------------------------------------------------------- |
| `info`   | Reports device, loaded HIP runtime, and cooperative-launch support    |
| `direct` | Control: `hipLaunchCooperativeKernel`, must pass for the run to count |
| `graph`  | Graph node with the cooperative attribute set after `hipGraphAddKernelNode` |

Each phase process is capped at 30 seconds, so a non-cooperative `grid.sync()`
that deadlocks is reported as `TIMEOUT` rather than hanging the suite.

## Run via pytest (preferred)

```sh
pytest tests/e2e/hip_runtime/test_hip_graph_coop_attr.py -v --gpu-arch gfx942
```

The framework builds `graph_coop_attr_test` through the session fixture and
runs it with `ROCM_PATH` / `LD_LIBRARY_PATH` pointing at the selected ROCm
install.

## Standalone CMake build

```sh
cmake -S . -B build \
  -DROCM_TEST_CMAKE_MODULE_DIR=<rocm-tests>/framework/builder/cmake \
  -DROCM_PATH=/opt/rocm \
  -DGPU_ARCH=gfx942 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/graph_coop_attr_test
```

## Exit codes

| Code | Meaning                                                            |
| ---- | ------------------------------------------------------------------ |
| 0    | Pass: the graph node honours the cooperative attribute              |
| 1    | Fail: the attribute is accepted but ignored at launch               |
| 2    | Error: HIP API failure, or the control launch did not pass          |
| 77   | Skip: the device does not support cooperative launch                |

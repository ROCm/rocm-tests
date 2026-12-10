# cgroup_memory_exhaustion_gpu_hang

Checks that a HIP inference submission still returns once the process sits at a 32 GiB cgroup (v1 or v2) memory cap, rather
than hanging forever.

Five HIP sessions open on device 0: one scored path and four workers. After a 4 MiB warmup submit, the workers allocate
random resident host buffers (200 MiB to 5 GiB), charge those pages against the cgroup, and keep running a
scale-bias-relu epilogue until usage is within 8 MiB of the cap. If usage is still farther under the limit after the
fill, the harness exits `ERROR`. The scored session then issues one more submit
(`hipMemcpyAsync` -> `hipLaunchKernelEx` -> `hipStreamSynchronize`) and times how long the call takes to return.

## Prerequisites

- Linux host with either the cgroup v1 memory controller under `/sys/fs/cgroup/memory`, or a cgroup v2 hierarchy with the
  memory controller enabled in the root `cgroup.subtree_control`, and sudo rights to create and write the cgroup. The
  hierarchy is detected automatically. Under v2, `memory.swap.max=0` is set so swap cannot keep usage below the cap.
- About 32 GiB of free host RAM headroom so the cgroup fill can reach the cap without killing system processes.
- ROCm with `amdclang++`, HIP, `cmake`, `timeout` and `runuser`.
- An AMD GPU visible to ROCm. `run.sh` detects the arch via `rocm_agent_enumerator`, `amdgpu-arch` or `rocminfo`.

Set the ROCm environment first:

```bash
export HIP_PLATFORM=amd
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
export HIP_DEVICE_LIB_PATH=$ROCM_PATH/lib/llvm/amdgcn/bitcode
```

## Run standalone

```bash
cd tests/e2e/hip_runtime/src/cgroup_memory_exhaustion
./run.sh                     # builds into ./build, creates the cgroup, runs the workload
GPU_TARGETS=gfx942 ./run.sh  # override arch auto-detection
```

Manual build, as an alternative to the build step inside `run.sh`:

```bash
mkdir build && cd build
cmake .. -DROCM_PATH=$ROCM_PATH -DGPU_TARGETS=gfx942
make -j $(nproc)
```

Inspect `cgroup_memory_exhaustion_gpu_hang_result.txt` and stdout for `RESULT: PASS` / `FAIL` / `ERROR` and the exit
code.

## Run through pytest

```bash
pytest tests/e2e/hip_runtime/test_cgroup_memory_exhaustion_gpu_hang.py --gpu-arch gfx942 -v
```

The pytest test builds the workload through the framework builder and runs the same cgroup flow inline. It skips when
passwordless sudo, a writable cgroup v1/v2 memory controller, or 32 GiB of available RAM is missing.

## Pass / fail criteria

- **PASS** (exit 0): the scored submit returns (any HIP status) in under 10 seconds after the cap is reached; the
  summary prints `RESULT: PASS`.
- **FAIL** (exit 1): the submit does not return within 10 seconds or returns after 10 seconds or more, or a signal
  killed a worker before a result file was written.
- **ERROR** (exit 2): harness failure such as a missing cgroup, wrong arch, HIP init or warmup failure, usage below the
  cap after the fill, or a build failure.

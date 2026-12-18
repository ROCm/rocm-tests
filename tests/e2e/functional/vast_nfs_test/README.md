# vast_nfs_test

## Use case

GPU nodes use the VAST NFS client (`vastnfs-dkms`) for shared storage. The client replaces the kernel's `sunrpc`, `nfs` and `rpcrdma` modules. The suite checks two things. First, that `amdgpu` loads next to those modules. Second, that data made on the GPUs can be written to an NFS export through that client and read back intact, on one node and across nodes.

Type : Functional

## Known incompatibility

`amdgpu` 31.40.1 to 31.70.0 imports `rpc_clnt_iterate_for_each_xprt` from `sunrpc` when the module loads. The VAST `sunrpc` exports that symbol with a different CRC, so `amdgpu` does not load and the node has no GPU:

```
amdgpu: disagrees about version of symbol rpc_clnt_iterate_for_each_xprt
amdgpu: Unknown symbol rpc_clnt_iterate_for_each_xprt (err -22)
```

`amdgpu` 31.70.1 and later resolve the symbol at run time with `symbol_get()`, so `modinfo -F depends amdgpu` no longer lists `sunrpc`. The release is encoded at the end of the module version: `7.2.3.31700100` is 31.70.1, `6.19.14.31400100` is 31.40.1.

## Tests

| Test | Runs on | Checks |
|---|---|---|
| `test_amdgpu_loads_with_vast_nfs` | The host where pytest runs (`hw.cpu_only`) | `amdgpu` loads next to the VAST `sunrpc` and binds every AMD GPU. |
| `test_candidate_amdgpu_loads_with_vast_nfs` | The host where pytest runs (`hw.cpu_only`) | The `amdgpu.ko` named by `ROCM_TEST_VAST_NFS_AMDGPU_KO` would load next to the VAST `sunrpc`. Use it before installing a driver. Skipped when the variable is unset. |
| `test_vast_nfs_gpu_round_trip` | The execution node, all GPUs | File operations (write, `fsync`, rename, `O_DIRECT` read-back, delete) and a GPU to NFS to GPU round trip on every GPU. |
| `test_vast_nfs_cross_node_gpu_data` | Every node of a `--remote-node` fleet (2 or more) | All nodes run the round trip at the same time. Then each node writes one file per GPU, and the next node verifies those files on its own GPUs. |

The two driver checks read the module files on disk and do not load anything. For the `amdgpu` that `modprobe` would load (or the candidate file), they compare:

- the release decoded from the module version,
- whether `modinfo -F depends` lists `sunrpc`,
- the CRC `amdgpu` expects for `rpc_clnt_iterate_for_each_xprt` (`modprobe --dump-modversions`) with the CRC the installed `sunrpc` exports (its `__kcrctab` entry).

`test_amdgpu_loads_with_vast_nfs` then compares that prediction with the GPUs bound to `amdgpu` (sysfs) and the KFD GPU nodes. It does not acquire a GPU, so it still runs when `amdgpu` failed to load. GPU tests on such a node fail at GPU acquisition with "No GPUs detected".

| `amdgpu` on disk vs VAST `sunrpc` | GPUs bound to `amdgpu` | Result |
|---|---|---|
| Compatible | All | PASS |
| Compatible | Not all | FAIL: `amdgpu` should load; reboot if the driver was installed after the last boot |
| Incompatible | None | FAIL: known incompatibility, with the CRCs and the fix |
| Incompatible | All (an older, compatible `amdgpu` is still loaded) | FAIL: latent incompatibility; `amdgpu` will not load at the next boot |
| 31.70.1 or newer, but depends on `sunrpc` | Any | FAIL: the `symbol_get()` fix has regressed |
| VAST NFS not installed, or no AMD GPU | — | SKIP |

## Prerequisites

- The VAST NFS client (`vastnfs-dkms`, or the `vastnfs` RPM). Without it, the tests skip.
- ROCm with `hipcc`. `src/gpu_nfs_test.cpp` is built once per session; `--gpu-arch` selects `--offload-arch`, otherwise `hipcc` detects it.
- On each node: `modinfo`, `modprobe`, `readelf` (binutils), `od`, `findmnt`, and `zstd` or `xz` when the kernel modules are compressed.
- Single node: either `ROCM_TEST_VAST_NFS_DIR`, or passwordless `sudo` and a running NFS server (`nfs-server` / `nfs-kernel-server`). Without `ROCM_TEST_VAST_NFS_DIR`, the test exports a scratch directory to `127.0.0.1` and mounts it with `vers=3,proto=tcp,nconnect=4,hard`, so the traffic goes through the VAST `sunrpc` and `nfs` modules. The export and the mount are removed after the test.
- Multi-node: `--remote-node host.yaml` with two or more nodes. Each node mounts the same export at `ROCM_TEST_VAST_NFS_DIR`, writable by the test user, and has ROCm at the same path. When a node cannot see the built binary, the test copies it to the shared mount and runs that copy, so the mount must allow `exec`.

Each test works in its own `vast_nfs_test.XXXXXX` directory under the NFS directory and deletes it afterwards.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `ROCM_TEST_VAST_NFS_DIR` | unset | An NFS directory mounted through the VAST client. Required for the multi-node test. The single-node test uses it instead of the loopback export. |
| `ROCM_TEST_VAST_NFS_SIZE_MB` | `256` | MiB written and read per GPU (and per file). |
| `ROCM_TEST_VAST_NFS_AMDGPU_KO` | unset | An `amdgpu.ko` (plain, `.zst`, `.xz` or `.gz`) for `test_candidate_amdgpu_loads_with_vast_nfs`. |

## Run

```
# Single node, loopback export through the VAST client
pytest tests/e2e/functional/vast_nfs_test -v --rock-dir /opt/rocm

# Single node, existing VAST mount
ROCM_TEST_VAST_NFS_DIR=/mnt/vast/scratch pytest tests/e2e/functional/vast_nfs_test -v --rock-dir /opt/rocm

# Multi-node
ROCM_TEST_VAST_NFS_DIR=/mnt/vast/scratch pytest tests/e2e/functional/vast_nfs_test -v --rock-dir /opt/rocm \
    --remote-node host.yaml -k cross_node

# Check an amdgpu.ko before installing it
ROCM_TEST_VAST_NFS_AMDGPU_KO=/path/to/amdgpu.ko pytest tests/e2e/functional/vast_nfs_test -v -k candidate
```

## gpu_nfs_test

```
gpu_nfs_test <roundtrip|write|verify> <dir> [--tag T] [--size-mb N] [--files K]
```

One host thread per GPU; all GPUs run in parallel.

- `roundtrip`: GPU N fills a buffer with a kernel, writes it to `<dir>/<tag>.N.bin`, and calls `fsync`. It reads the file back with `O_DIRECT`, which bypasses the NFS client page cache, so the data comes back over the NFS transport. A second kernel verifies the data, and the file is deleted.
- `write`: GPU N writes `<dir>/<tag>.N.bin` and keeps it.
- `verify`: reads `<dir>/<tag>.K.bin` for K = 0 to `files - 1` with `O_DIRECT`, spreads the files over the GPUs, and verifies each one on a GPU.

The data pattern depends only on the tag and the file index, so any GPU on any node can verify a file. The program prints one line per file and a `RESULT: PASS|FAIL <passed>/<total> files passed` line. It exits with 0 when every file passed, 1 on any failure, and 2 on a usage error.

## Limitations

- The driver checks inspect the host where pytest runs. With `--remote-node`, a node whose `amdgpu` failed to load has no GPU, so the framework cannot acquire it and the multi-node test is skipped. Run the driver check on that node to get the diagnosis.
- Data moves between GPU and NFS through host memory (`hipMemcpy` plus POSIX I/O). This is not GPU-direct storage; hipFile is covered by `tests/e2e/hipfile`.
- NFS over RDMA, collective workloads reading from the export, persistence across reboots, and `amdgpu` upgrades are not automated here.

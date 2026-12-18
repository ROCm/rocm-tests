# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Constants for tests/e2e/functional/vast_nfs_test/."""

from __future__ import annotations

import pathlib

# Absolute so the build does not depend on the directory pytest was started from.
SRC = str(pathlib.Path(__file__).resolve().parent / "src" / "gpu_nfs_test.cpp")
BINARY_NAME = "gpu_nfs_test"
BUILD_SUBDIR = "functional/vast_nfs_test"

# An NFS directory that is already mounted through the VAST client. Required by the multi-node test, where
# every node must mount the same export at this path. The single-node test uses it instead of a loopback mount.
NFS_DIR_ENV = "ROCM_TEST_VAST_NFS_DIR"
# Bytes moved per GPU (or per file) by gpu_nfs_test, in MiB.
SIZE_MB_ENV = "ROCM_TEST_VAST_NFS_SIZE_MB"
DEFAULT_SIZE_MB = 256
# An amdgpu.ko (plain or .zst/.xz/.gz) to check against the installed VAST sunrpc before it is installed.
AMDGPU_KO_ENV = "ROCM_TEST_VAST_NFS_AMDGPU_KO"

# Loopback export used by the single-node test when NFS_DIR_ENV is unset. NFSv3 over TCP keeps the mount
# independent of RDMA hardware while still going through the VAST sunrpc/nfs modules.
LOOPBACK_EXPORT_OPTS = "rw,sync,no_root_squash,insecure"
LOOPBACK_MOUNT_OPTS = "vers=3,proto=tcp,nconnect=4,hard"

# amdgpu 31.40.1 - 31.70.0 imports this sunrpc symbol at link time, so with vastnfs-dkms installed the
# module fails to load ("disagrees about version of symbol"). 31.70.1 and later resolve it with symbol_get().
SUNRPC_SYMBOL = "rpc_clnt_iterate_for_each_xprt"
FIXED_AMDGPU_VERSION = (31, 70, 1)
FIX_HINT = "install amdgpu 31.70.1 or newer (no sunrpc dependency), or remove vastnfs-dkms"

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for container multi-tenant robustness tests."""
import os
import pytest


@pytest.fixture(scope="session")
def tenant_workload_binary(cmake_build_dir, rock_dir, gpu_arch):
    """Build gpu_tenant_workload binary."""
    build = cmake_build_dir(
        src="tests/e2e/robustness/container_multi_tenant/src",
        subdir="container_multi_tenant",
        rocm_path=rock_dir,
        gpu_arch=gpu_arch,
        gpu_arch_var="GPU_ARCH",
    )
    tenant_bin = os.path.join(build, "gpu_tenant_workload")
    assert os.path.exists(tenant_bin), f"gpu_tenant_workload not found at {tenant_bin}"
    return tenant_bin


@pytest.fixture(scope="session")
def ipc_test_binary(cmake_build_dir, rock_dir, gpu_arch):
    """Build hip_ipc_test binary."""
    build = cmake_build_dir(
        src="tests/e2e/robustness/container_multi_tenant/src",
        subdir="container_multi_tenant",
        rocm_path=rock_dir,
        gpu_arch=gpu_arch,
        gpu_arch_var="GPU_ARCH",
    )
    ipc_bin = os.path.join(build, "hip_ipc_test")
    assert os.path.exists(ipc_bin), f"hip_ipc_test not found at {ipc_bin}"
    return ipc_bin

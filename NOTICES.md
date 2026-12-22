# Third-Party Notices

This project is licensed under the MIT License (see `LICENSE`). It also relies on
third-party software that is **downloaded at test runtime** and is **not** vendored
into this repository. Each such dependency remains under its own license; the
notices below are provided for attribution.

## CoralGemm

- **Repository:** https://github.com/AMD-HPC/CoralGemm
- **License:** MIT
- **Used by:** `tests/e2e/system_tools/amd_smi/test_ubb_power.py`
  (`test_ubb_power_workload` — cloned at test runtime as a GPU workload generator)

The MIT License text is reproduced at the repository link above.
No CoralGemm source files are committed to this repository.

## Orochi

- **Repository:** https://github.com/GPUOpen-LibrariesAndSDKs/Orochi.git
- **License:** MIT
- **Copyright (c):** 2022 Advanced Micro Devices, Inc.
- **Used by:** `tests/e2e/system_tools/orochi/` (cloned at runtime; see the
  `orochi_scripts_dir` fixture in `tests/e2e/system_tools/orochi/conftest.py`).

The Orochi sources are fetched and built during test execution to validate
runtime dynamic loading behavior against the ROCm install under test. No Orochi
source files are redistributed as part of this repository; only the pytest
harness is checked in here.

## HeCBench

- Used by: `tests/e2e/compiler/hecbench/` (cloned at runtime; see the
  `hecbench_repo` fixture in `tests/e2e/compiler/hecbench/conftest.py`).
- Upstream: https://github.com/zjin-lcf/HeCBench
- License: BSD 3-Clause (see the `LICENSE` file in the upstream repository).
- Copyright (c) 2020, Argonne National Laboratory (Zheming Jin);
  Copyright (c) 2020-, Oak Ridge National Laboratory (Zheming Jin).

The HeCBench benchmark sources are fetched during test execution and compiled/run
on AMD GPU hardware. No HeCBench source is redistributed as part of this
repository; only the benchmark selection list (`subset.json`, MIT, see its
`.license` sidecar) and the pytest harness are checked in here.

## mixbench

- Used by: `tests/e2e/hip_runtime/test_hip_mixbench.py` (cloned at runtime; see the
  `_mixbench_repo` / `mixbench_hip_binary` fixtures in
  `tests/e2e/hip_runtime/conftest.py`).
- Upstream: https://github.com/ekondis/mixbench
- License: GNU General Public License v2 (see the `LICENSE` file in the upstream
  repository).
- Copyright (c) Elias Konstantinidis (in collaboration with Yiannis Cotronis).

The mixbench-hip microbenchmark sources are fetched during test execution and
compiled/run on AMD GPU hardware. No mixbench source is redistributed as part of
this repository; only the pytest harness is checked in here. mixbench is licensed
under GPL-2.0 license; it is neither vendored nor linked into this project's own
sources — it is built and executed as a standalone external binary at test time.

## PyFR and PyFR-Test-Cases

- Used by: `tests/e2e/hip_runtime/hip_graph_low_roi_collapse/` (see the `pyfr_case`
  fixture in its `conftest.py`).
- PyFR upstream: https://github.com/PyFR/PyFR — installed from PyPI (`pyfr==3.1`) into a
  throwaway virtual environment at test runtime. License: BSD 3-Clause (see the `LICENSE`
  file in the upstream repository).
- PyFR-Test-Cases upstream: https://github.com/PyFR/PyFR-Test-Cases — the
  `2d-couette-flow` case is cloned at test runtime, pinned to a fixed commit.
  License: Creative Commons Attribution 4.0 International (CC BY 4.0).

Neither PyFR nor the test-case mesh and configuration are redistributed as part of this
repository; only the pytest harness is checked in here.

## ROCmValidationSuite (RVS)

- Used by: `tests/common/rvs/installer.py` and `tests/e2e/system_tools/rvs/conftest.py`
  (cloned at test runtime; see `build_rvs_from_source` in `tests/common/rvs/installer.py`).
- Upstream: https://github.com/ROCm/ROCmValidationSuite
- License: MIT (see the `LICENSE` file in the upstream repository).
- Copyright (c) 2018-2025 Advanced Micro Devices, Inc. All rights reserved.

The ROCmValidationSuite sources are fetched during test execution, built with CMake,
and run on AMD GPU hardware. No RVS source is redistributed as part of this repository;
only the pytest harness is checked in here.

## rocm-systems / libhsakmt (kfdtest)

- Used by: `tests/common/kfd/installer.py` and `tests/e2e/kfd/conftest.py`
  (sparse-cloned at test runtime; see `build_kfdtest_binary` in `tests/common/kfd/installer.py`).
- Upstream: https://github.com/ROCm/rocm-systems (sparse subtree: `projects/rocr-runtime/libhsakmt`)
- License: MIT (see `LICENSE.md` in the upstream repository).
- Copyright (c) 2016 Advanced Micro Devices, Inc. All rights reserved.

The libhsakmt/kfdtest sources are fetched during test execution, built with CMake,
and run on AMD GPU hardware. No kfdtest source is redistributed as part of this
repository; only the pytest harness is checked in here.

## rocHPL

- Used by: `tests/e2e/hpc/rochpl/conftest.py` (cloned at test runtime; see `_ROCHPL_URL` in
  `tests/e2e/hpc/rochpl/conftest.py`).
- Upstream: https://github.com/ROCm/rocHPL
- License: BSD 3-Clause (AMD modifications); original HPL core under BSD 4-Clause (see LICENSE file in the upstream repository).
- Copyright (c) Advanced Micro Devices, Inc.
- Original HPL Copyright (c) 2000-2008 University of Tennessee, Knoxville, Innovative Computing Laboratory.

The rocHPL sources are fetched during test execution, built via its `install.sh` wrapper
against an MPI runtime and rocBLAS, and run on AMD GPU hardware. No rocHPL source is
redistributed as part of this repository; only the pytest harness is checked in here.

## ROCm Libraries (hipBLAS samples)

- Used by: `tests/e2e/rocm_libs/test_hipblas_samples.py` (cloned at runtime; see the
  `hipblas_samples_bin_dir` fixture in `tests/e2e/rocm_libs/conftest.py`).
- Upstream: https://github.com/ROCm/rocm-libraries
- Sparse subtree: `projects/hipblas`
- License: MIT (see the `LICENSE.md` file in the upstream repository).
- Copyright (c) Advanced Micro Devices, Inc.

The hipBLAS sample binaries are either fetched from the pre-installed ROCm package
or built at test runtime via a sparse clone of ROCm/rocm-libraries. No hipBLAS
source is redistributed as part of this repository; only the pytest harness is
checked in here.

## hipFile

- Used by: `tests/e2e/hipFile/` (cloned at runtime; see the `hipfile_install_prefix`
  fixture in `tests/e2e/hipFile/conftest.py`).
- Upstream: https://github.com/ROCm/rocm-systems
- Sparse subtree: `projects/hipfile` (ref `release/therock-10.2`, overridable via
  `ROCM_TEST_HIPFILE_REF`)
- License: MIT (see the license file in the upstream `projects/hipfile` subtree).
- Copyright (c) Advanced Micro Devices, Inc.

The hipFile library sources are fetched during test execution via a sparse clone of
ROCm/rocm-systems, built into a private prefix under `output/`, and used to build
and run the system test on AMD GPU hardware. No hipFile source is redistributed as
part of this repository; only the first-party system test and the pytest harness are
checked in here.

## Kokkos

- Used by: `tests/e2e/hpc/kokkos/test_gpu_rdc_kokkos.py` (cloned at runtime; see the
  `kokkos_rdc_build` fixture in `tests/e2e/hpc/kokkos/conftest.py`).
- Upstream: https://github.com/kokkos/kokkos
- License: Apache License v2.0 with LLVM Exceptions (see the `LICENSE` file in the upstream repository).
- Copyright (c) 2022 National Technology & Engineering Solutions of Sandia, LLC (NTESS).

The Kokkos performance-portability library sources are fetched during test execution,
built with HIP RDC enabled, and run on AMD GPU hardware. No Kokkos source is
redistributed as part of this repository; only the pytest harness is checked in here.

## GROMACS

- Used by: `tests/e2e/hpc/gromacs/test_gromacs_functional.py` (cloned at runtime).
- Upstream: https://gitlab.com/gromacs/gromacs
- License: GNU Lesser General Public License, version 2.1 (see `COPYING.LIB`).
- The build also compiles OpenUCX (BSD 3-Clause) and Open MPI 4.1.4 (BSD 3-Clause).

The GROMACS sources are fetched during test execution, built with HIP and MPI, and
the unit ctest suite is run on AMD GPU hardware. No GROMACS source is redistributed
as part of this repository; only the pytest harness is checked in here.

## RAJA

- Used by: `tests/e2e/hpc/raja/test_raja_functional.py` (cloned at runtime; see the
  `raja_functional_build` fixture in `tests/e2e/hpc/raja/conftest.py`).
- Upstream: https://github.com/LLNL/RAJA
- License: BSD 3-Clause (see the `LICENSE` file in the upstream repository).
- Copyright (c) 2016-2026, Lawrence Livermore National Security, LLC.

The RAJA performance-portability library sources are fetched during test execution,
built with HIP, and the unit ctest suite is run on AMD GPU hardware. No RAJA source
is redistributed as part of this repository; only the pytest harness is checked in here.

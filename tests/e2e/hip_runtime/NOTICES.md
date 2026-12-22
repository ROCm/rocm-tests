# Notices and Attributions

The end-to-end test scripts in this directory are part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and are governed by its
primary MIT license. During execution, some of these scripts clone, build, and run
an external project that carries its own licensing and copyright terms.

The purpose of this notice is attribution and provenance clarity. The repository
does not vendor or redistribute the `hip-tests` source tree or any built binaries;
the test fixture obtains them from upstream at runtime into the gitignored
`output/` build tree. The upstream checkout retains its own license file. If any
downstream packaging flow redistributes the cloned source or built binaries, that
redistribution must retain the upstream copyright notices, license terms, and
disclaimers.

---

## Third-Party Runtime Dependencies

### 1. hip-tests (HIP samples suite)

The `hip_samples_repo` fixture performs a blob-filtered sparse clone of the
`projects/hip-tests/samples/` subtree from [ROCm/rocm-systems](https://github.com/ROCm/rocm-systems)
at runtime. The `hip_sample_build` and `hip_sample_spirv_build` factories then
configure and build individual samples as self-contained CMake projects (the
SPIR-V variant builds the same sources with `-DCMAKE_HIP_ARCHITECTURES=amdgcnspirv`).
The clone ref is the rocm-systems commit the installed ROCm was built from (the
TheRock manifest `pin_sha`), falls back to `develop` when the install has no
manifest, and is overridable via `ROCM_TEST_ROCM_SYSTEMS_REF`.

Only the `samples/` subtree is fetched; the upstream `catch/` unit-test suite and
its own third-party dependencies are not downloaded by this module.

- **Copyright:** Copyright (C) Advanced Micro Devices, Inc.
- **License:** MIT License
- **Upstream repository:** https://github.com/ROCm/rocm-systems (projects/hip-tests)
- **Upstream license file:** https://github.com/ROCm/rocm-systems/blob/develop/projects/hip-tests/LICENSE.md

---

### 2. ROCm runtime libraries

Binaries built in this directory link against the HIP runtime from the ROCm
installation on the target host. The `rock_mps_test` build additionally links
hipBLASLt, hipRTC, and amd-smi when those components are present in the install.
None of these libraries are distributed by this repository; each retains the
license terms shipped with the ROCm installation.

---

## Redistribution Guidance

The `rocm-tests` files in this directory are MIT-licensed first-party test code.
The `hip-tests` checkout and the built sample binaries are runtime artifacts under
`output/`, not vendored source in this repository. If a release, container image,
build cache, or test artifact bundle includes the cloned `hip-tests` source or the
binaries built from it, include the upstream `LICENSE.md` with that distributed
material.

---

## First-Party Test Code

All sources under `tests/e2e/hip_runtime/src/` — including the self-contained
`split_barrier_stress`, `mps`, `ipc_module_load`, `partition_isolation`, and `xnack`
projects — are AMD-authored code, copyright Advanced Micro Devices, Inc.,
licensed under the MIT License (the same license as the parent repository). They
are committed to this repository rather than fetched at runtime. Apart from
`src/xnack/bit_extract.cpp`, they do not derive from `hip-tests` source code.

`src/xnack/bit_extract.cpp` is adapted from the AMD `bit_extract` HIP sample, now
`samples/0_Intro/bit_extract/bit_extract.cpp` in
[ROCm/hip-tests](https://github.com/ROCm/hip-tests) (MIT License), at revision
[`ef2751c`](https://github.com/ROCm/hip-tests/blob/ef2751c120cbb57127a2c8ead96a5edf991e8915/samples/0_Intro/bit_extract/bit_extract.cpp).
It keeps the upstream copyright and permission notice. The local changes add an
SPDX line, check for kernel launch errors, and free the buffers before returning.

---

*This file is provided for compliance with the attribution clauses of the external
dependencies used by this module. It is an engineering-compliance summary, not
legal advice; final sign-off for any product distribution should come from AMD
OSS/legal review. For questions about licensing, consult the upstream repository
linked above.*

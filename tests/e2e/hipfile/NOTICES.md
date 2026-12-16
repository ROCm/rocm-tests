# Notices and Attributions

The end-to-end test scripts in this directory are part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and are governed by its
primary MIT license. During execution, these scripts clone, build, and run an
external project that carries its own licensing and copyright terms.

The purpose of this notice is attribution and provenance clarity. The repository
does not vendor or redistribute the `hipfile` source tree or any built binaries;
the test fixtures obtain them from upstream at runtime into the gitignored
`output/` build tree. The upstream checkout retains its own license file. If any
downstream packaging flow redistributes the cloned source or built binaries, that
redistribution must retain the upstream copyright notices, license terms, and
disclaimers.

---

## Third-Party Runtime Dependencies

### 1. hipFile (AMD Infinity Storage)

The `hipfile_install_prefix` fixture performs a blob-filtered sparse clone of the
`projects/hipfile` subtree from the
[ROCm/rocm-systems](https://github.com/ROCm/rocm-systems) monorepo at runtime
(`git clone --filter=blob:none --sparse --no-checkout`, then checkout of that
subtree only; the rest of the monorepo is not fetched). The fixture then builds
and installs hipFile with CMake into a private prefix under `output/`, and the
`hipfile_system_test_binary` fixture builds the first-party system test against
that prefix.

The clone ref defaults to the `release/therock-10.2` branch and is overridable
via `ROCM_TEST_HIPFILE_REF`. The ref is a branch, not a pinned commit, so the
fetched source can change when the branch moves; set the variable to a tag or
commit SHA for a reproducible build. The fixture also asserts that the upstream
license file is present in the checkout.

- **Used by:** `tests/e2e/hipfile/conftest.py` (the `hipfile_install_prefix` fixture
  triggers the clone and build)
- **Copyright:** Copyright (C) Advanced Micro Devices, Inc.
- **License:** MIT License
- **Upstream repository:** https://github.com/ROCm/rocm-systems (projects/hipfile)
- **Upstream license file:** the license file shipped in the `projects/hipfile`
  subtree of the upstream checkout

---

## Redistribution Guidance

The `rocm-tests` files in this directory are MIT-licensed first-party test code.
The `hipfile` checkout, its private install prefix, and the built system-test
binary are runtime artifacts under `output/`, not vendored source in this
repository. If a release, container image, build cache, or test artifact bundle
includes the cloned `hipfile` source or the binaries built from it, include the
upstream license file with that distributed material.

---

## First-Party Test Code

`src/hipFile_system_test.cpp` is an AMD-authored test program (Copyright (c) 2026
Advanced Micro Devices, Inc., MIT License; the full permission notice is
preserved in the file header). `src/CMakeLists.txt` and the Python files in this
directory (`conftest.py`, `_constants.py`, `test_hipfile_system_tests.py`,
`__init__.py`) are original AMD-authored code, copyright Advanced Micro Devices,
Inc., licensed under the MIT License (the same license as the parent repository).
They are committed to this repository rather than fetched at runtime. They link
against the hipFile API at build time but do not copy or derive from hipFile
source code.

---

*This file is provided for compliance with the attribution clauses of the external
dependencies used by this module. It is an engineering-compliance summary, not
legal advice; final sign-off for any product distribution should come from AMD
OSS/legal review. For questions about licensing, consult the upstream repository
linked above.*

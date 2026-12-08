# Notices and Attributions

The end-to-end test scripts in this directory are part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and are governed by its
primary MIT license. During execution, these scripts may clone, build, and run
external projects that carry their own licensing and copyright terms.

The purpose of this notice is attribution and provenance clarity. The repository
does not vendor or redistribute the FBGEMM source tree; the test fixture obtains
it from upstream at runtime. The upstream checkout retains its own `LICENSE` file.
If any downstream packaging flow redistributes the cloned source or built artifacts,
that redistribution must retain the upstream copyright notices, license terms, and
disclaimers.

---

## Third-Party Runtime Dependencies

### 1. FBGEMM (Facebook Binary Embeddings with GPU Optimization)

This test suite clones the FBGEMM repository at runtime, validates split
table-batched embedding (TBE) performance with FP16 weights in unified virtual
memory (UVM), and validates the FP16 cache correctness via the FBGEMM cache
pipeline tests.

FBGEMM is an open-source project maintained by Meta (Facebook) and the community.
The ROCm variant is compatible with the mainline repository.

- **Upstream repository:** https://github.com/pytorch/FBGEMM
- **Upstream license file:** https://github.com/pytorch/FBGEMM/blob/main/LICENSE
- **License:** Apache License 2.0
- **Copyright:** Meta Platforms, Inc. and affiliates

#### License — Apache 2.0

The Apache License 2.0 is a permissive open-source license permitting both
commercial and private use, with attribution requirements. For the full text,
refer to the upstream `LICENSE` file or:

https://www.apache.org/licenses/LICENSE-2.0

---

### 2. PyTorch and the ROCm Compute Stack

The FBGEMM benchmark is built as a PyTorch extension. The benchmark and cache
correctness tests are compiled and run against the PyTorch build and the ROCm
compute libraries (HIP runtime, hipcc, and ROCm libraries) supplied by the
container image at runtime.

These are separate runtime dependencies with their own licenses and are **not**
distributed within this repository. Refer to each project's own license for
compliance requirements:

- [PyTorch](https://github.com/pytorch/pytorch) — BSD 3-Clause License
- ROCm compute libraries — see the license shipped with the installed ROCm stack

---

## Redistribution Guidance

The `rocm-tests` source files in this directory are MIT-licensed first-party test
code. The FBGEMM checkout is a runtime artifact, not vendored source in this
repository. If a release, container image, cache, or test artifact bundle includes
the cloned FBGEMM source, include the corresponding upstream `LICENSE` file with
that distributed material.

---

*This file is provided for compliance with the attribution clauses of the external
dependencies used by this module. For questions about licensing, consult the
upstream repositories linked above.*

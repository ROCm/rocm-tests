# Notices and Attributions

The end-to-end test scripts in this directory are part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and are governed by its
primary MIT license. During execution, these scripts may clone and run external
projects that carry their own licensing and copyright terms.

The purpose of this notice is attribution and provenance clarity. The repository
does not vendor or redistribute the PyTorch source tree; the test fixture obtains a
sparse checkout of it (the root files, `test/` and `.ci/docker/`) from upstream at
runtime. The upstream checkout retains its own `LICENSE`. If any downstream
packaging flow redistributes the cloned source, that redistribution must retain the
upstream copyright notices, license terms, and disclaimers.

---

## Third-Party Runtime Dependencies

### 1. PyTorch (ROCm)

This test suite clones the ROCm PyTorch fork at runtime, at the commit the installed
torch wheel was built from (`torch.version.git_version`), and runs its
`test/test_transformers.py` suite against that wheel.

`ROCm/pytorch` is the ROCm variant of PyTorch. It is a fork of
[pytorch/pytorch](https://github.com/pytorch/pytorch); the fork's changes and the
original PyTorch source are both governed by the same BSD-style 3-clause license.

- **Fork parent:** https://github.com/pytorch/pytorch
- **Upstream repository:** https://github.com/ROCm/pytorch
- **Upstream license file:** https://github.com/ROCm/pytorch/blob/develop/LICENSE
- **Original Work:** Copyright (c) 2016- Facebook, Inc (Adam Paszke), Copyright (c) 2014- Facebook, Inc
  (Soumith Chintala), and the other PyTorch and Caffe2 copyright holders listed in the upstream `LICENSE`.
- **License:** BSD 3-Clause License

#### License — BSD 3-Clause (as stated in the upstream `LICENSE`)

```
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

---

### 2. PyTorch CI Test Requirements

Before the run, the fixture installs the checkout's `.ci/docker/requirements-ci.txt`
from PyPI into the managed PyTorch environment, with the installed torch pinned.
These packages (pytest, hypothesis, expecttest, numpy, scipy and the rest of that
file) are separate runtime dependencies with their own licenses and are **not**
distributed within this repository.

---

### 3. PyTorch, AOTriton and the ROCm Compute Stack

The suite runs against the torch wheel installed by the shared PyTorch provisioner
(`tests/common/ml_provisioning/`) and the ROCm libraries of the stack under test.
The attention kernels it exercises come from AOTriton, which ships inside the torch
wheel.

These are separate runtime dependencies with their own licenses and are **not**
distributed within this repository:

- [PyTorch](https://github.com/pytorch/pytorch) — BSD 3-Clause License
- [AOTriton](https://github.com/ROCm/aotriton) — MIT License
- ROCm compute libraries — see the license shipped with the installed ROCm stack

---

## Redistribution Guidance

The `rocm-tests` source files in this directory are MIT-licensed first-party test
code. The PyTorch checkout and the installed packages are runtime artifacts, not
vendored source in this repository. If a release, container image, cache, or test
artifact bundle includes the cloned PyTorch source, include the corresponding
upstream `LICENSE` file with that distributed material.

---

*This file is provided for compliance with the attribution clauses of the external
dependencies used by this module. For questions about licensing, consult the
upstream repositories linked above.*

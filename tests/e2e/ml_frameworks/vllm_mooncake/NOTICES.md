# Notices and Attributions

The end-to-end test scripts in this directory are part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and are governed by its
primary MIT license. During execution, these scripts start third-party software
and download third-party model weights that carry their own licensing and
copyright terms.

The purpose of this notice is attribution and provenance clarity. The repository
does not vendor or redistribute vLLM, Mooncake, the Python packages listed below,
or any model weights. They are installed by the environment that runs the test
(`ROCM_TEST_VLLM_PYTHON` or the provisioned PyTorch environment), and the model
is downloaded from the Hugging Face Hub at runtime into the local Hugging Face
cache. Each project retains its own license. If any downstream packaging flow
redistributes these components or the downloaded weights, that redistribution
must retain the corresponding copyright notices, license terms, and disclaimers.

---

## Third-Party Runtime Dependencies

### 1. vLLM

The workload launches `vllm.entrypoints.openai.api_server` as separate prefill and
decode processes and drives them over HTTP. KV blocks move between them through
vLLM's `MooncakeConnector`.

- **Upstream repository:** https://github.com/vllm-project/vllm
- **Upstream license file:** https://github.com/vllm-project/vllm/blob/main/LICENSE
- **License:** Apache License 2.0

The vLLM environment may be supplied by the official ROCm container image
(`vllm/vllm-openai-rocm`). Such an image bundles many additional components, each
under its own license; refer to the license information shipped with the image.

### 2. Mooncake Transfer Engine

Mooncake's transfer engine registers GPU memory for the KV-cache transfer. It is
imported by vLLM's `MooncakeConnector` and by the environment probe.

- **Upstream repository:** https://github.com/kvcache-ai/Mooncake
- **Upstream license file:** https://github.com/kvcache-ai/Mooncake/blob/main/LICENSE-APACHE
- **License:** Apache License 2.0

### 3. Python Packages

The workload imports the following packages from the environment that runs it:

| Package | License | Project |
|---|---|---|
| `httpx` | BSD 3-Clause License | https://github.com/encode/httpx |
| `huggingface_hub` | Apache License 2.0 | https://github.com/huggingface/huggingface_hub |
| PyTorch (`torch`) | BSD 3-Clause License | https://github.com/pytorch/pytorch |

The ROCm compute stack (HIP runtime and the RDMA and DMABUF libraries used for
memory registration) comes from the installed ROCm stack or container image; see
the license shipped with it.

### 4. Model Weights — Llama 3.1

The default model is `NousResearch/Meta-Llama-3.1-70B-Instruct`, a third-party
mirror on the Hugging Face Hub of Meta's Llama 3.1 70B Instruct model. The weights
are downloaded at runtime and are never stored in this repository. The mirror is
not operated by Meta or AMD, and its availability or terms may change.

- **Original publisher:** Meta Platforms, Inc.
- **Mirror:** https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct
- **License:** Llama 3.1 Community License Agreement
  (https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/blob/main/LICENSE)
- **Acceptable Use Policy:** https://llama.meta.com/llama3_1/use-policy

```
Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
```

Points that apply to anyone running or redistributing this test:

- Use of the weights is subject to the Llama 3.1 Community License and the
  Acceptable Use Policy. The test sends only randomly generated token IDs and
  discards the generated output.
- Redistributing the weights, or a product or service that contains them,
  requires providing a copy of the license, displaying "Built with Llama", and
  retaining the attribution notice above. None of this applies to the runtime
  download performed here.
- Licensees whose products exceeded 700 million monthly active users on the
  Llama 3.1 release date must obtain a separate license from Meta.
- Setting `ROCM_TEST_VLLM_MODEL` selects a different model. That model's own
  license then governs, and this notice does not cover it.

---

## Redistribution Guidance

The `rocm-tests` source files in this directory are MIT-licensed first-party test
code. vLLM, Mooncake, the Python packages, and the model weights are runtime
artifacts, not vendored source in this repository. If a release, container image,
cache, or test artifact bundle includes any of them, include the corresponding
upstream license files with that distributed material, and for the Llama weights
follow the redistribution terms of the Llama 3.1 Community License.

---

*This file is provided for compliance with the attribution clauses of the external
dependencies used by this module. For questions about licensing, consult the
upstream projects linked above.*

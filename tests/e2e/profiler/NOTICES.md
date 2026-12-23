# Notices and Attributions

The test scripts in this directory and its sub-areas are part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and are governed by its primary MIT license. During execution,
some cases use third-party software and model files that carry their own license terms.

The purpose of this notice is attribution and provenance clarity. No third-party file is vendored into or
redistributed by this repository: the Perfetto trace processor is downloaded at runtime into the execution node's
cache, and the Hugging Face models are read from the node's Hugging Face cache, which the node's owner fills
beforehand. If a release, container image, cache or test artifact bundle includes any of these files, that
distribution must carry the upstream license and notices listed below.

---

## Third-Party Runtime Dependencies

### 1. Perfetto trace processor

The area provisions a pinned `trace_processor_shell` from a Perfetto release once per session: it downloads the
release archive from GitHub into the node user's cache (`~/.cache/rocm-tests/perfetto/<version>/`) and checks the
archive's and the binary's SHA-256 before it is used. Downloads follow `ROCM_TEST_PKG_ON_MISSING`; a trace processor
given in `ROCM_TEST_PROFILER_TRACE_PROCESSOR` is used instead.

- **Upstream repository:** https://github.com/google/perfetto (release `v57.2`, `linux-amd64.zip`)
- **Upstream license file:** https://github.com/google/perfetto/blob/v57.2/LICENSE
- **License:** Apache License 2.0 (a few upstream files are under the BSD 3-Clause license of The Chromium Authors,
  as the upstream license file lists)
- **Used by:** `tests/common/profiler/node_helper/trace_processor.py` (provisioning; `tests/e2e/profiler/conftest.py`
  runs it before the first case), and the cases that read Perfetto traces through it.

### 2. Hugging Face models

The cases below load these models, or only their configuration, from the node's Hugging Face cache with
`HF_HUB_OFFLINE=1` at the pinned revisions in `tests/e2e/profiler/_hf.py`. The tests never download them; when the
files are not cached, the case is BLOCKED and names the `hf download <model> --revision <revision>` command that
pre-fetches them.

| Model | Revision | License | Used by |
|---|---|---|---|
| [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | `86b5e0934494bd15c9632b12f734a8a67f723594` | Apache License 2.0 | `overhead/_case_hf_models.py`, `overhead/drivers/hf_bench.py` |
| [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | Apache License 2.0 | `overhead/_case_hf_models.py`, `overhead/drivers/hf_bench.py`, `thirdpartytools/test_vllm_torch_profiler.py` |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache License 2.0 | `overhead/_case_vllm_prefill.py`, `overhead/_case_vllm_serving.py`, `overhead/drivers/vllm_prefill.py`, `overhead/drivers/vllm_serve.py`, `pytorch/drivers/vllm_check.py` |
| [Qwen/Qwen2-7B](https://huggingface.co/Qwen/Qwen2-7B) (configuration only) | `453ed1575b739b5b03ce3758b23befdb0967f40e` | Apache License 2.0 | `overhead/_case_llm_fsdp.py`, `overhead/drivers/llm_fsdp.py`, `perturbation/_case_training_soak.py`, `perturbation/workloads/llm_soak.py` |
| [Qwen/Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct) | `f2826a00ceef68f0f2b946d945ecc0477ce4450c` | Apache License 2.0 | `overhead/_case_vllm_replicas.py`, `perturbation/_case_vllm_attach_cycles.py` |
| [RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8](https://huggingface.co/RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8) | `8bde01a8b2d1da0dbcb3ba298efc5387fead8d57` | Llama 3.1 Community License | `overhead/_case_vllm_tp8_serving.py`, `perturbation/_case_serving_soak.py`, `fidelity/_case_vllm_graph_decode.py` |

Paths are relative to `tests/e2e/profiler/`. Each model's license is in its repository on Hugging Face (`LICENSE` file
or model card). The Llama 3.1 model is a quantization of Meta's Llama 3.1 70B Instruct and is governed by the
[Llama 3.1 Community License](https://www.llama.com/llama3_1/license/): it is used only from the node's cache and is
never downloaded by the tests. Whoever redistributes it (for example in a cache or image) must meet that license's
redistribution terms, including providing a copy of the license with it and displaying "Built with Llama".

---

## Redistribution Guidance

The `rocm-tests` source files in this directory are MIT-licensed first-party test code. The trace processor and the
model files are runtime artifacts, not vendored files of this repository. If a release, container image, cache or test
artifact bundle includes them, include the corresponding upstream license (and, for the Llama 3.1 model, meet the Llama
3.1 Community License's redistribution terms) with that distributed material.

---

*This file is provided for compliance with the attribution clauses of the external dependencies used by this area. For
questions about licensing, consult the upstream repositories linked above.*

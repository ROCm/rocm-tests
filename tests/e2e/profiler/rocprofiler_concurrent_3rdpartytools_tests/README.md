# rocprofiler concurrent third-party tools tests

## TP-VLLM-01: vLLM torch profiler with rocprofiler-sdk

`test_vllm_torch_profiler.py` validates the **ROCm vLLM container image** (its bundled ROCm,
PyTorch, and `rocprofiler-sdk`, rather than `--rock-dir`) on a single ROCm GPU. The image's ROCm,
HIP, PyTorch, vLLM, and `librocprofiler-sdk` versions are reported in the verdict evidence.

The test runs inside the ROCm vLLM Docker container, which the framework's `ContainerExecutor`
manages (pull if missing, start, run, and `docker rm -f` on teardown, including on failure). If
`docker` is not available locally, the test skips with `BLOCKED`.

Model loading follows the area's offline pinned-revision rule (`tests/e2e/profiler/_hf.py`): the
default model (`TinyLlama/TinyLlama-1.1B-Chat-v1.0` at pinned revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`) is loaded with `HF_HUB_OFFLINE=1` from the node's
Hugging Face cache. If the model is not cached, the test skips with `BLOCKED` and prints the
`hf download` command to pre-fetch it.

Inside the container, the test:

1. Starts `vllm serve` offline with `--revision`/`--tokenizer-revision` and the torch profiler enabled.
2. Runs `vllm bench serve --profile` against it (`num_prompts=2`, `input_len=32`, `output_len=8`).
3. Samples `/proc/*/maps` during the profile (recorded as informational evidence only).
4. Evaluates the verdict (`tests/common/profiler/verdict.py`):
   - `vllm bench serve` exits 0.
   - The server stays up and logs no crash, abort, or worker death.
   - A non-empty **worker** trace exists (excluding the API server frontend trace) with at least
     `num_prompts * output_len` (16) positive-duration `kernel` events.
   - Environment/startup failures are reported as `BLOCKED` or `INFRA_ERROR` with server logs attached.

Markers: `ci.weekly`, `runtime.medium`, and `container`. The `tests/e2e/profiler` profile supplies
`hw.gpu`, `layer.debug_stack`, `e2e.stack`, and `os.linux`.

## Files

- `__init__.py`: package marker.
- `conftest.py`: default image (`rocm/vllm:latest`), offline pinned model spec, and `require_docker` fixture.
- `test_vllm_torch_profiler.py`: the TP-VLLM-01 test.

## How to run

Run these on a bare-metal ROCm host with Docker, a GPU, and the pinned model pre-fetched into the
Hugging Face cache (`hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --revision fe8a4ea1ffedaf415f4da2f062534de366a451e6`).

```bash
cd rocm-tests
python3 -m venv ~/venv-rocm-tests
source ~/venv-rocm-tests/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
export VLLM_DOCKER_IMAGE="rocm/vllm:latest"
export VLLM_TEST_MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
pytest tests/e2e/profiler/rocprofiler_concurrent_3rdpartytools_tests/test_vllm_torch_profiler.py -v -s
```

Use `export`, not a plain shell assignment. Otherwise the test process does not see the variable and
falls back to the default model.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `VLLM_DOCKER_IMAGE` | `rocm/vllm:latest` | Container image (`VLLM_CONTAINER_IMAGE` is also accepted). |
| `VLLM_TEST_MODEL` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Model served by `vllm serve` (optional `VLLM_TEST_MODEL_REVISION` pins its revision). |
| `ROCM_TEST_PROFILER_HF_HUB` | `$HOME/.cache/huggingface/hub` | Area Hugging Face hub cache mounted into the container. |
| `VLLM_RENDER_GID` | target Docker host `/dev/dri/renderD128` GID | Numeric GID override passed to `--group-add` (auto-detected on the Docker host by default). |
| `VLLM_TEST_PORT` | `8000` | Port for the vLLM server. |
| `VLLM_HEALTH_TIMEOUT` | `1200` | Seconds to wait for the server to become healthy. |
| `VLLM_BENCH_TIMEOUT` | `600` | Seconds allowed for `vllm bench serve`. |
| `VLLM_FLUSH_TIMEOUT` | `120` | Seconds to wait for the profiler trace to flush. |
| `VLLM_STOP_TIMEOUT` | `120` | Seconds to wait for the server to stop. |

The image is pulled only if it is not already present. The Hugging Face cache is bind-mounted into
the container and read with `HF_HUB_OFFLINE=1`.

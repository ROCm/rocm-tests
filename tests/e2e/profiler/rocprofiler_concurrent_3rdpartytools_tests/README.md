# rocprofiler concurrent third-party tools tests

## TP-VLLM-01: vLLM torch profiler with rocprofiler-sdk

`test_vllm_torch_profiler.py` checks that vLLM's torch profiler records GPU kernels through
rocprofiler-sdk on a single ROCm GPU.

The test runs inside the ROCm vLLM Docker container, which the framework's `ContainerExecutor`
manages (pull if missing, start, run, and `docker rm -f` on teardown, including on failure). It then:

1. Starts `vllm serve` with the torch profiler enabled.
2. Runs `vllm bench serve --profile` against it.
3. Samples `/proc/*/maps` during the profile.
4. Checks the results:
   - `vllm bench serve` exits 0.
   - The server stays up and logs no crash, abort, or worker death.
   - A non-empty worker trace exists and has at least one `kernel` event with duration > 0.
   - `librocprofiler-sdk` is mapped in a container process during the profile.
   - The test fails if `libroctracer` is mapped without `librocprofiler-sdk`.

Markers: `ci.nightly`, `ci.weekly`, `runtime.medium`, and `container`. The `tests/e2e/profiler` profile
supplies `hw.gpu`, `layer.debug_stack`, `e2e.stack`, and `os.linux`.

## Files

- `__init__.py`: package marker.
- `conftest.py`: default image (`rocm/vllm:latest`) and model, and the environment overrides.
- `test_vllm_torch_profiler.py`: the TP-VLLM-01 test.

## How to run

Run these on a bare-metal ROCm host with Docker and a GPU.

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
| `VLLM_TEST_MODEL` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Model served by `vllm serve`. |
| `VLLM_RENDER_GID` | target Docker host `/dev/dri/renderD128` GID | Numeric GID override passed to `--group-add` (auto-detected on the Docker host by default). |
| `VLLM_TEST_PORT` | `8000` | Port for the vLLM server. |
| `VLLM_HEALTH_TIMEOUT` | `1200` | Seconds to wait for the server to become healthy. |
| `VLLM_BENCH_TIMEOUT` | `600` | Seconds allowed for `vllm bench serve`. |
| `VLLM_FLUSH_TIMEOUT` | `120` | Seconds to wait for the profiler trace to flush. |
| `VLLM_STOP_TIMEOUT` | `120` | Seconds to wait for the server to stop. |

The image is pulled only if it is not already present. The Hugging Face cache is bind-mounted from
`$HOME/.cache/huggingface`, so the model is downloaded once and reused.

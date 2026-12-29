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
- `test_jax_profiling.py`: the TP-JAX-01 to TP-JAX-06 tests (see the end of this file).
- `drivers/jax_profiling.py`: the JAX workload and trace checks, run by `test_jax_profiling.py`; also usable on its own.
- `_offline/`: offline tests of the JAX verdict mapping and driver (`hw.cpu_only`, `ci.pr`).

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
pytest tests/e2e/profiler/thirdpartytools/test_vllm_torch_profiler.py -v -s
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

## TP-JAX-01 to TP-JAX-06: jax.profiler with rocprofiler-sdk

`test_jax_profiling.py` runs LLM inference (4 to 8 billion parameters) in JAX on a single ROCm GPU and checks the trace
that `jax.profiler` records through the ROCm profiling libraries, and what the tracing costs.

| Test | What it checks | Limit |
| --- | --- | --- |
| `tp_jax_01_trace` | GPU kernel dispatches in prefill and every decode step, ROCm profiler library loaded, same token ids traced and untraced | all checks pass |
| `tp_jax_02_decode_steady_state` | decode overhead | 15 % and 2.0 us per dispatch |
| `tp_jax_03_prefill_length_sweep` | prefill overhead for prompts of 512, 2048 and 8192 tokens | 5 % |
| `tp_jax_04_trace_start_stop` | trace start, stop and serialization | no hang, no failure |
| `tp_jax_05_idle_and_dormant` | overhead with the SDK loaded but idle, and after a trace has stopped | 1 % |
| `tp_jax_06_annotation` | cost of `TraceAnnotation` and `StepTraceAnnotation` | 2 % |

Markers: `ci.weekly` and `runtime.medium`; the `tests/e2e/profiler` profile supplies the others.

### Precondition: a running JAX container

Unlike the vLLM test, this test does not pull or start a container. Do that first, and run pytest inside the container.
Without JAX the tests skip with `BLOCKED`.

On the host, from the `rocm-tests` checkout:

```bash
docker pull rocm/jax:latest
docker run -it --rm --ipc=host --network=host \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    -v "$PWD:/rocm-tests" -w /rocm-tests \
    -v "$HOME/models:/models" \
    rocm/jax:latest bash
```

The `/models` mount is where the model file from the next section appears inside the container. If the container
cannot open `/dev/dri/renderD*`, also add `--group-add "$(stat -c %g /dev/dri/renderD128)"`.

### Download the model (host, optional)

The default preset needs no download. Download the GGUF model only to run TP-JAX-01 with real weights. The file is
about 4.7 GB. Run this on the host, before starting the container:

```bash
python3 -m pip install -U "huggingface_hub>=0.26" transformers tokenizers
cd ~
hf download bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf --local-dir ./models
```

The file lands in `~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf`, which the container sees as
`/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf`. Use `-U` so that `hf` is the current command. Hugging Face needs no token
for this public model. If the download stops, run the same `hf download` command again; it resumes.

### Run

Inside the container, with the image's own Python (a new virtual environment would not see JAX):

```bash
python3 -m pip install -r requirements.txt numpy tokenizers transformers
export JAX_TEST_MODEL=/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf   # omit to use the preset with random weights
python3 -m pytest tests/e2e/profiler/thirdpartytools/test_jax_profiling.py -v -s
or
python3 -m pytest tests/e2e/profiler/thirdpartytools/test_jax_profiling.py --rock-dir "$ROCM_PATH" -v -s
```

Use `export`, not a plain shell assignment, so the pytest process sees the variable. ROCm is auto-detected from
`ROCM_PATH`, `/opt/rocm`, or the pip `_rocm_sdk_core` package; pass `--rock-dir <path>` only to override it.

Add `-k tp_jax_02` to run one test. The overhead tests need a GPU that no other process is using.

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `JAX_TEST_MODEL` | `qwen25_7b_q4km` | Preset, GGUF file or local model directory, 4 to 8 billion parameters. The preset needs no files and uses random weights. TP-JAX-01 loads the real weights of a file or directory; the overhead tests always use random weights. |
| `ROCM_TEST_PROFILER_REPEATS` | `5` | Repeats per configuration in TP-JAX-02, 03, 05 and 06. |
| `ROCM_TEST_PROFILER_REQUIRE_IDLE` | unset | `1` skips the tests when another process uses a GPU. |
| `ROCM_TEST_PROFILER_KEEP_OUTPUTS` | unset | `1` keeps the traces and JSON reports in the work directory under `/tmp`. |

### Results

- Fail: a trace check failed, an overhead is above its limit, or a run hung.
- Skip with `INCONCLUSIVE`: the confidence interval spans the limit. Run again with `ROCM_TEST_PROFILER_REPEATS=10`.
- Skip with `BLOCKED`: something is missing in the environment (JAX, a GPU, the model file); the reason names it.
- Fail with `INFRA_ERROR`: the ROCm in `--rock-dir` has no profiling library, or the driver gave no report.

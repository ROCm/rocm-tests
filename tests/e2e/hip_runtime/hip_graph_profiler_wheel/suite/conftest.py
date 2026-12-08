# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# Lint relaxed to keep the suite code as written.
# ruff: noqa: B007, C901, I001, N806, PT022, RUF059, SIM105

"""
Shared fixtures, model definitions, and utilities for ROCm Graph + Profiling
deadlock detection tests.
"""

import gc
import json
import multiprocessing as _mp
import os
import signal
import shutil
import time
import traceback

import pytest
import torch
import torch.nn as nn


def pytest_configure(config):
    config.addinivalue_line("markers", "timeout(seconds): override the deadlock watchdog timeout")
    config.addinivalue_line(
        "filterwarnings",
        "ignore:.*Profiler clears events at the end of each cycle.*:UserWarning",
    )


DEADLOCK_TIMEOUT_SEC = 120
NO_PROGRESS_THRESHOLD_SEC = 60
REGRESSION_TOLERANCE_PCT = 10

# ~1B-parameter model configurations (bfloat16 ≈ 2 GB)
GPT_1B_CONFIG = dict(vocab=8192, dim=2048, heads=16, layers=20, seq_len=256)
ATTN_1B_CONFIG = dict(dim=2048, heads=16, layers=20, seq_len=256)


class DeadlockTimeoutError(Exception):
    pass


def _alarm_handler(signum, frame):
    raise DeadlockTimeoutError("Test exceeded timeout — potential deadlock or hang detected")


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def deadlock_watchdog(request):
    marker = request.node.get_closest_marker("timeout")
    seconds = marker.args[0] if marker else DEADLOCK_TIMEOUT_SEC
    prev = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(seconds)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, prev)


def _is_stream_capturing():
    """Return True if the current CUDA/HIP stream is in a capturing state."""
    if not torch.cuda.is_available():
        return False
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def safe_abort_capture(graph=None, stream=None):
    """Force-release capture state from a graph that failed mid-capture.

    On ROCm/HIP, when an op inside ``torch.cuda.graph(...)`` raises, the
    context manager's ``__exit__`` calls ``capture_end()`` but the stream can
    still be left in a capturing state. Any subsequent host-to-device copy,
    allocation, or even an unrelated kernel launch will then fail with
    ``HIP error: operation not permitted when stream is capturing`` or
    ``Offset increment outside graph capture encountered unexpectedly``.

    Cleanup steps (each best-effort):
      1. End the capture on the offending stream if still capturing.
      2. Call ``graph.reset()`` to release HIP graph resources that
         ``capture_end()`` alone does not free after an aborted capture.
      3. Drop references to the graph + stream, run gc.
      4. Switch the current stream back to a fresh one on the active device
         so any wedged stream can no longer be selected.
      5. Synchronize and empty the allocator cache.
    """
    if not torch.cuda.is_available():
        return

    if stream is not None:
        try:
            with torch.cuda.stream(stream):
                if _is_stream_capturing() and graph is not None:
                    try:
                        graph.capture_end()
                    except Exception:
                        pass
        except Exception:
            pass

    if graph is not None:
        try:
            graph.reset()
        except Exception:
            pass
        try:
            del graph
        except Exception:
            pass

    if stream is not None:
        try:
            del stream
        except Exception:
            pass

    gc.collect()
    gc.collect()

    try:
        dev = torch.cuda.current_device()
        fresh = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(fresh):
            pass
        torch.cuda.synchronize(dev)
    except Exception:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _flush_gpu():
    """Force-release all GPU resources held by Python objects."""
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        if _is_stream_capturing():
            safe_abort_capture()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("No CUDA/HIP GPU available")
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    _flush_gpu()
    yield dev
    if _is_stream_capturing():
        safe_abort_capture()
    fresh = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(fresh):
        pass
    torch.cuda.synchronize(dev)
    _flush_gpu()


@pytest.fixture
def profiler_dir(tmp_path):
    d = tmp_path / "profiler_traces"
    d.mkdir()
    return d


@pytest.fixture
def clean_extension_cache():
    cache = os.path.expanduser("~/.cache/torch_extensions")
    if os.path.isdir(cache):
        shutil.rmtree(cache, ignore_errors=True)
    yield


# ── Environment helpers ──────────────────────────────────────────────────────


def apply_graph_profiling_env(monkeypatch, profiling=1, use_graph=1, **extra):
    base = {
        "PROFILING": str(profiling),
        "USE_GRAPH": str(use_graph),
        "HIP_LAUNCH_BLOCKING": "0",
        "ROCBLAS_USE_HIPBLASLT": "1",
        "MIOPEN_FIND_MODE": "3",
        "MIOPEN_FIND_ENFORCE": "3",
    }
    base.update({k: str(v) for k, v in extra.items()})
    for k, v in base.items():
        monkeypatch.setenv(k, v)


# ── Model definitions ────────────────────────────────────────────────────────


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, ffn_mult=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Linear(dim * ffn_mult, dim),
        )

    def forward(self, x):
        h = self.ln1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        x = x + self.ffn(self.ln2(x))
        return x


class GPTModel(nn.Module):
    """Scaled-down GPT-like model exercising the same code paths as gpt-3-6.7B."""

    def __init__(self, vocab=1024, dim=256, heads=8, layers=4, seq_len=64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.pos_emb = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.seq_len = seq_len

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


class FusableConvNet(nn.Module):
    """Model with BN/Conv/Linear + activation patterns susceptible to fusion."""

    def __init__(self, ch=64, use_bn=True, use_conv_act=True, use_linear_act=True):
        super().__init__()
        feat = [nn.Conv2d(3, ch, 3, padding=1)]
        if use_bn:
            feat.append(nn.BatchNorm2d(ch))
        if use_conv_act:
            feat.append(nn.ReLU(inplace=True))
        feat.append(nn.Conv2d(ch, ch, 3, padding=1))
        if use_bn:
            feat.append(nn.BatchNorm2d(ch))
        if use_conv_act:
            feat.append(nn.ReLU(inplace=True))
        self.features = nn.Sequential(*feat)
        self.pool = nn.AdaptiveAvgPool2d(1)
        cls = [nn.Linear(ch, ch)]
        if use_linear_act:
            cls.append(nn.ReLU(inplace=True))
        cls.append(nn.Linear(ch, 10))
        self.classifier = nn.Sequential(*cls)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class AttentionModel(nn.Module):
    """Model exercising attention backends (scaled_dot_product_attention)."""

    def __init__(self, dim=256, heads=8, layers=4, seq_len=64):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "ln": nn.LayerNorm(dim),
                        "qkv": nn.Linear(dim, dim * 3),
                        "proj": nn.Linear(dim, dim),
                        "ffn_ln": nn.LayerNorm(dim),
                        "ffn": nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)),
                    }
                )
            )
        self.heads = heads
        self.head_dim = dim // heads

    def forward(self, x):
        B, T, C = x.shape
        for layer in self.layers:
            h = layer["ln"](x)
            qkv = layer["qkv"](h).reshape(B, T, 3, self.heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn_out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            attn_out = attn_out.transpose(1, 2).reshape(B, T, C)
            x = x + layer["proj"](attn_out)
            x = x + layer["ffn"](layer["ffn_ln"](x))
        return x


# ── Graph capture / replay helpers ───────────────────────────────────────────


def _graph_ctx(g, stream):
    """``torch.cuda.graph`` with thread-local error mode when supported.

    ``capture_error_mode='thread_local'`` prevents a failed capture in one
    test from poisoning the global capture state on HIP, which is what was
    causing every subsequent test to fail with ``operation not permitted
    when stream is capturing``.
    """
    try:
        return torch.cuda.graph(g, stream=stream, capture_error_mode="thread_local")
    except TypeError:
        return torch.cuda.graph(g, stream=stream)


def capture_graph(model, sample_input, num_warmup=3, stream=None):
    _flush_gpu()

    s = stream or torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(num_warmup):
            model(sample_input)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    try:
        with _graph_ctx(g, stream=s):
            static_out = model(sample_input)
    except Exception:
        safe_abort_capture(g, stream=s)
        raise
    return g, static_out


def replay_and_sync(graph, device, n=1):
    for _ in range(n):
        graph.replay()
    torch.cuda.synchronize(device)


# ── Profiler helpers ─────────────────────────────────────────────────────────


def make_profiler(trace_dir, wait=1, warmup=1, active=3, repeat=1):
    return torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(
            wait=wait,
            warmup=warmup,
            active=active,
            repeat=repeat,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(trace_dir)),
        record_shapes=True,
        with_stack=True,
    )


def assert_traces_valid(profiler_dir):
    traces = list(profiler_dir.rglob("*.json"))
    assert len(traces) > 0, "No profiler trace files generated"
    for f in traces:
        with open(f) as fh:
            data = json.load(fh)
        assert isinstance(data, (dict, list)), f"Trace {f.name} is not valid JSON"
    return traces


def measure_step_times(graph, device, num_steps, profiler=None):
    times = []
    for step in range(num_steps):
        t0 = time.monotonic()
        graph.replay()
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - t0
        times.append(elapsed)
        if profiler is not None:
            profiler.step()
    return times


def assert_no_hang(step_times, threshold=NO_PROGRESS_THRESHOLD_SEC):
    for i, t in enumerate(step_times):
        assert t < threshold, f"Step {i} took {t:.1f}s — exceeds no-progress threshold of {threshold}s"


# ── Subprocess isolation for capture-abort tests ─────────────────────────────
#
# On ROCm/HIP an aborted ``torch.cuda.graph(...)`` capture leaves the HIP
# driver's *process-global* stream-capture flag set. No in-process API
# (``capture_end``, ``CUDAGraph.reset``, fresh streams, ``empty_cache``,
# ``capture_error_mode='thread_local'``) is sufficient to clear it on this
# stack — every subsequent host→device copy or allocation in the same
# process raises ``HIP error: operation not permitted when stream is
# capturing``.
#
# To keep the failing-capture scenarios testable without poisoning the rest
# of the pytest session, the actual ``torch.cuda.graph`` block is executed
# in a freshly-spawned subprocess. The wedged HIP context dies with the
# child, and the parent retains a clean device for the recovery / good-path
# assertions that follow.


def _subprocess_entry(target, args, kwargs, conn):
    """Pickled child entrypoint: run ``target(*args, **kwargs)`` and ship the
    result (or the exception's repr + traceback) back over a Pipe."""
    try:
        result = target(*args, **kwargs)
        conn.send(("ok", result))
    except BaseException as exc:
        conn.send(("err", f"{type(exc).__name__}: {exc}", traceback.format_exc()))
    finally:
        try:
            conn.close()
        except Exception:
            pass


def run_in_subprocess(target, args=(), kwargs=None, timeout=120):
    """Run ``target(*args, **kwargs)`` in a fresh ``spawn`` subprocess.

    Returns the value the target returned.

    Raises:
        TimeoutError: if the subprocess does not finish within ``timeout`` s.
        RuntimeError: if the subprocess raised, with the child's exception
            repr and traceback embedded in the message.
        RuntimeError: if the subprocess died without sending a result
            (e.g. SIGKILL / segfault), including the exit code.

    ``target`` and ``args`` / ``kwargs`` must all be picklable, since
    ``spawn`` re-imports the module in the child. Define helpers at module
    scope, not inside test methods.
    """
    if kwargs is None:
        kwargs = {}

    ctx = _mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_subprocess_entry,
        args=(target, args, kwargs, child_conn),
    )
    proc.start()
    child_conn.close()

    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        raise TimeoutError(
            f"Subprocess running {getattr(target, '__name__', target)!r} " f"exceeded {timeout}s and was killed"
        )

    payload = None
    if parent_conn.poll():
        try:
            payload = parent_conn.recv()
        except EOFError:
            payload = None
    parent_conn.close()

    if payload is None:
        raise RuntimeError(
            f"Subprocess {getattr(target, '__name__', target)!r} died without "
            f"a result (exitcode={proc.exitcode}); likely a native crash."
        )

    if payload[0] == "ok":
        return payload[1]

    _kind, msg, tb = payload
    raise RuntimeError(
        f"Subprocess {getattr(target, '__name__', target)!r} raised:\n" f"{msg}\n\nChild traceback:\n{tb}"
    )


# ── Module-level workers used by TestCaptureAbort subprocesses ───────────────
#
# These must be picklable, so they live at module scope and import torch
# locally (the spawn child re-imports this module).


class _UncapturableOpWorker(nn.Module):
    """Same intent as the in-test ``UncapturableOp`` but defined here so
    pickling works under ``multiprocessing`` spawn."""

    def forward(self, x):  # type: ignore[override]
        cpu_t = torch.ones(1, device="cpu")
        return x + cpu_t.to(x.device)


def _bad_capture_worker(layer_dims, in_shape, num_warmup=3):
    """Run a deliberately-failing ``torch.cuda.graph`` capture in a fresh
    subprocess. Returns ``True`` if the capture raised as expected, ``False``
    otherwise. Any unexpected exception bubbles up to the parent via
    ``run_in_subprocess``.
    """
    import torch as _torch
    import torch.nn as _nn

    if not _torch.cuda.is_available():
        return False

    dev = _torch.device("cuda", 0)
    _torch.cuda.set_device(dev)

    layers = []
    for i in range(len(layer_dims) - 1):
        layers.append(_nn.Linear(layer_dims[i], layer_dims[i + 1]))
        if i == 0:
            layers.append(_UncapturableOpWorker())
    model = _nn.Sequential(*layers).to(dev).eval()
    sample = _torch.randn(*in_shape, device=dev)

    s = _torch.cuda.Stream(device=dev)
    with _torch.cuda.stream(s):
        for _ in range(num_warmup):
            try:
                model(sample)
            except Exception:
                pass
    _torch.cuda.synchronize()

    g = _torch.cuda.CUDAGraph()
    raised = False
    try:
        try:
            ctx = _torch.cuda.graph(g, stream=s, capture_error_mode="thread_local")
        except TypeError:
            ctx = _torch.cuda.graph(g, stream=s)
        with ctx:
            _ = model(sample)
    except Exception:
        raised = True
    finally:
        try:
            g.reset()
        except Exception:
            pass
        del g
        try:
            _torch.cuda.synchronize()
        except Exception:
            pass
    return raised

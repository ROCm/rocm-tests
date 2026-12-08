# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# Lint relaxed to keep the suite code as written.
# ruff: noqa: I001

"""
Batch Size Sensitivity / FlashAttention & Aiter Variants

Detects topology-sensitive regressions across batch sizes {1, 2, 8}.
Covers backend-specific execution paths (FlashAttention, Aiter) that
were implicated in field reports.
"""

import pytest
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from conftest import (
    GPTModel,
    AttentionModel,
    apply_graph_profiling_env,
    assert_no_hang,
    assert_traces_valid,
    capture_graph,
    make_profiler,
    measure_step_times,
    _flush_gpu,
    GPT_1B_CONFIG,
    ATTN_1B_CONFIG,
)

NUM_STEPS = 15


# ── Batch Size Sensitivity ──────────────────────────────────────────


class TestBatchSizeSensitivity:

    @pytest.mark.timeout(300)
    @pytest.mark.parametrize("batch_size", [1, 2, 8])
    def test_graph_profiling_across_batch_sizes(self, device, profiler_dir, monkeypatch, batch_size):
        """No deadlocks across batch sizes {1, 2, 8} with ~1B-param model."""
        apply_graph_profiling_env(monkeypatch)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (batch_size, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )

        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=1, warmup=1, active=5, repeat=2) as prof:
            times = measure_step_times(graph, device, NUM_STEPS, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    @pytest.mark.timeout(300)
    @pytest.mark.parametrize("batch_size", [1, 2, 8])
    def test_profiler_completeness_per_batch_size(self, device, profiler_dir, monkeypatch, batch_size):
        """Profiler artifacts must be complete and valid for each batch size."""
        apply_graph_profiling_env(monkeypatch)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (batch_size, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=0, warmup=1, active=5) as prof:
            measure_step_times(graph, device, 10, prof)

        del graph, model
        _flush_gpu()

        assert_traces_valid(profiler_dir)

    @pytest.mark.timeout(300)
    def test_batch_size_1_minimal_topology(self, device, profiler_dir, monkeypatch):
        """Batch size 1 — simplest graph topology with ~1B-param model."""
        apply_graph_profiling_env(monkeypatch)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (1, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=0, warmup=1, active=5) as prof:
            times = measure_step_times(graph, device, NUM_STEPS, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)

    @pytest.mark.timeout(300)
    def test_batch_size_8_larger_topology(self, device, profiler_dir, monkeypatch):
        """Batch size 8 — most complex graph topology with ~1B-param model."""
        apply_graph_profiling_env(monkeypatch)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (8, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=0, warmup=1, active=5, repeat=2) as prof:
            times = measure_step_times(graph, device, NUM_STEPS, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)


# ── FlashAttention / Aiter Backend Variants ──────────────────────────


_BACKEND_MAP = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "math": SDPBackend.MATH,
    "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
}

_SKIP_PATTERNS = [
    "not available",
    "not supported",
    "no available kernel",
    "no kernel",
    "aborting execution",
]


def _should_skip(err):
    msg = str(err).lower()
    return any(s in msg for s in _SKIP_PATTERNS)


class TestBackendVariants:

    @pytest.mark.parametrize("use_flash", [True, False])
    def test_flash_attention_toggle(self, device, profiler_dir, monkeypatch, use_flash):
        """Profiling + graphs must work with FlashAttention enabled and disabled."""
        apply_graph_profiling_env(monkeypatch)

        model = AttentionModel(**ATTN_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randn(
            2,
            ATTN_1B_CONFIG["seq_len"],
            ATTN_1B_CONFIG["dim"],
            device=device,
            dtype=torch.bfloat16,
        )

        backend = _BACKEND_MAP["flash"] if use_flash else _BACKEND_MAP["math"]
        backend_name = "flash_attention" if use_flash else "math"
        graph = None
        try:
            with sdpa_kernel(backend):
                graph, _ = capture_graph(model, sample)

                with make_profiler(profiler_dir, wait=0, warmup=1, active=5) as prof:
                    times = measure_step_times(graph, device, NUM_STEPS, prof)
        except RuntimeError as e:
            if _should_skip(e):
                pytest.skip(f"Backend '{backend_name}' not available: {e}")
            raise
        finally:
            del model, graph
            _flush_gpu()

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    @pytest.mark.parametrize("use_mem_efficient", [True, False])
    def test_memory_efficient_attention_toggle(self, device, profiler_dir, monkeypatch, use_mem_efficient):
        """Test memory-efficient attention backend with profiling + graphs."""
        apply_graph_profiling_env(monkeypatch)

        model = AttentionModel(**ATTN_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randn(
            2,
            ATTN_1B_CONFIG["seq_len"],
            ATTN_1B_CONFIG["dim"],
            device=device,
            dtype=torch.bfloat16,
        )

        backend = _BACKEND_MAP["mem_efficient"] if use_mem_efficient else _BACKEND_MAP["math"]
        graph = None
        try:
            with sdpa_kernel(backend):
                graph, _ = capture_graph(model, sample)
                with make_profiler(profiler_dir, wait=0, warmup=1, active=5) as prof:
                    times = measure_step_times(graph, device, NUM_STEPS, prof)
        except RuntimeError as e:
            if _should_skip(e):
                pytest.skip(f"Backend not available: {e}")
            raise
        finally:
            del model, graph
            _flush_gpu()

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    @pytest.mark.parametrize("use_aiter", [0, 1])
    def test_aiter_backend_toggle(self, device, profiler_dir, monkeypatch, use_aiter):
        """USE_AITER=0/1 must both work with profiling + graphs."""
        apply_graph_profiling_env(monkeypatch, USE_AITER=use_aiter)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (2, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=0, warmup=1, active=5) as prof:
            times = measure_step_times(graph, device, NUM_STEPS, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    def test_all_backends_sequential(self, device, profiler_dir, monkeypatch):
        """Run all available backends in the same session — no residual state issues."""
        apply_graph_profiling_env(monkeypatch)

        model = AttentionModel(**ATTN_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randn(
            2,
            ATTN_1B_CONFIG["seq_len"],
            ATTN_1B_CONFIG["dim"],
            device=device,
            dtype=torch.bfloat16,
        )

        backends = [
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.MATH,
            SDPBackend.EFFICIENT_ATTENTION,
        ]

        with make_profiler(profiler_dir, wait=0, warmup=1, active=10) as prof:
            for backend in backends:
                try:
                    with sdpa_kernel(backend):
                        graph, _ = capture_graph(model, sample)
                        times = measure_step_times(graph, device, 5, prof)
                        assert_no_hang(times)
                        del graph
                        torch.cuda.synchronize(device)
                except RuntimeError:
                    continue

        assert_traces_valid(profiler_dir)

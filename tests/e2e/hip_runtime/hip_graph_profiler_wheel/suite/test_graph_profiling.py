# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# Lint relaxed to keep the suite code as written.
# ruff: noqa: B007, F401, I001

"""
Graph Replay Under Profiling / PyTorch Profiler + Graphs

Detects deadlocks caused by packet/signal reordering when profiling is active
during CUDA graph capture and replay.  Institutionalizes the exact field repro as
a Tier-1 blocker.

Primary tests use a ~1 B-parameter GPT model in bfloat16 to exercise realistic
workload scales matching the gpt-3-6.7B field scenario.
"""

import time

import pytest
import torch

from conftest import (
    GPTModel,
    apply_graph_profiling_env,
    assert_no_hang,
    assert_traces_valid,
    capture_graph,
    make_profiler,
    measure_step_times,
    _flush_gpu,
    NO_PROGRESS_THRESHOLD_SEC,
    GPT_1B_CONFIG,
)

NUM_STEPS = 15


# ── Graph Replay Under Profiling (Primary Repro) ────────────────────


class TestGraphReplayUnderProfiling:

    @pytest.mark.timeout(300)
    def test_graph_replay_completes_with_profiling(self, device, profiler_dir, monkeypatch, clean_extension_cache):
        """All 15 steps must complete with a ~1B-param model; profiler
        artifacts must be generated."""
        apply_graph_profiling_env(monkeypatch)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (2, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )

        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=1, warmup=1, active=5, repeat=2) as prof:
            times = measure_step_times(graph, device, NUM_STEPS, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    def test_profiler_artifacts_are_parsable(self, device, profiler_dir, monkeypatch):
        """Profiler output must be valid, parsable JSON traces."""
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
            measure_step_times(graph, device, 8, prof)

        del graph, model
        _flush_gpu()

        traces = assert_traces_valid(profiler_dir)
        assert len(traces) >= 1

    @pytest.mark.timeout(300)
    def test_no_watchdog_trigger_during_replay(self, device, profiler_dir, monkeypatch):
        """No individual step should exceed the no-progress threshold."""
        apply_graph_profiling_env(monkeypatch)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (2, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir) as prof:
            times = measure_step_times(graph, device, NUM_STEPS, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)

    @pytest.mark.timeout(300)
    def test_iteration_time_comparable_across_steps(self, device, profiler_dir, monkeypatch):
        """No single step should regress beyond tolerance vs the median."""
        apply_graph_profiling_env(monkeypatch)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (2, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize(device)

        with make_profiler(profiler_dir) as prof:
            times = measure_step_times(graph, device, NUM_STEPS, prof)

        del graph, model
        _flush_gpu()

        median = sorted(times)[len(times) // 2]
        threshold = max(median * 10, 1.0)
        for i, t in enumerate(times[2:], start=2):
            assert t < threshold, f"Step {i}: {t:.4f}s exceeds threshold {threshold:.4f}s " f"(median {median:.4f}s)"


# ── PyTorch Profiler + Graphs — Tier-1 Blocker ──────────────────────


class TestProfilerGraphBlocker:

    @pytest.mark.timeout(300)
    def test_exact_repro_config_bfloat16(self, device, profiler_dir, monkeypatch, clean_extension_cache):
        """Exact repro: ~1B-param model, bfloat16, batch_size=2, 15 steps,
        profiling+graphs."""
        apply_graph_profiling_env(monkeypatch)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (2, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=1, warmup=2, active=5, repeat=2) as prof:
            times = measure_step_times(graph, device, NUM_STEPS, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    @pytest.mark.timeout(300)
    def test_profiling_without_graph_baseline(self, device, profiler_dir, monkeypatch):
        """Profiling with USE_GRAPH=0 must always succeed (sanity baseline)."""
        apply_graph_profiling_env(monkeypatch, use_graph=0)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (2, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )

        with make_profiler(profiler_dir, wait=0, warmup=1, active=5) as prof:
            for step in range(NUM_STEPS):
                with torch.no_grad():
                    _ = model(sample)
                torch.cuda.synchronize(device)
                prof.step()

        del model
        _flush_gpu()

        assert_traces_valid(profiler_dir)

    @pytest.mark.timeout(300)
    def test_graph_without_profiling_baseline(self, device, monkeypatch):
        """Graph replay with PROFILING=0 must always succeed (sanity baseline)."""
        apply_graph_profiling_env(monkeypatch, profiling=0)

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (2, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        times = measure_step_times(graph, device, NUM_STEPS)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)

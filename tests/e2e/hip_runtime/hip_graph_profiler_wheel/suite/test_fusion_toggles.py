# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# Lint relaxed to keep the suite code as written.
# ruff: noqa: B007, F401, I001, PT006

"""
Variable Graph Partitioning via Fusion Toggles / Profile Markers Under Heavy Batch Fusion

Ensures fused-ops (BN+act, Conv+act, Linear+act) do not induce ordering issues
when profiling and graphs are both enabled.  Validates that batching
optimizations never merge profiling-critical packets in unsafe order.
"""

import itertools
import time

import pytest
import torch

from conftest import (
    FusableConvNet,
    AttentionModel,
    GPTModel,
    apply_graph_profiling_env,
    GPT_1B_CONFIG,
    ATTN_1B_CONFIG,
    assert_no_hang,
    assert_traces_valid,
    capture_graph,
    make_profiler,
    measure_step_times,
    _flush_gpu,
    NO_PROGRESS_THRESHOLD_SEC,
)

FUSION_COMBOS = list(itertools.product([False, True], repeat=3))


# ── Variable Graph Partitioning via Fusion Toggles ───────────────────


class TestFusionToggleGraph:

    @pytest.mark.parametrize(
        "use_bn,use_conv_act,use_linear_act",
        FUSION_COMBOS,
        ids=[f"bn={bn}_convact={ca}_linact={la}" for bn, ca, la in FUSION_COMBOS],
    )
    def test_fusion_combo_completes_with_profiling(
        self,
        device,
        profiler_dir,
        monkeypatch,
        use_bn,
        use_conv_act,
        use_linear_act,
    ):
        """Each BN/Conv/Linear fusion combination must complete 30 iterations."""
        apply_graph_profiling_env(
            monkeypatch,
            FUSED_BN_ACT=int(use_bn),
            FUSED_CONV_ACT=int(use_conv_act),
            FUSED_LINEAR_ACT=int(use_linear_act),
        )

        model = (
            FusableConvNet(
                ch=64,
                use_bn=use_bn,
                use_conv_act=use_conv_act,
                use_linear_act=use_linear_act,
            )
            .to(device)
            .eval()
        )

        sample = torch.randn(2, 3, 32, 32, device=device)
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=1, warmup=2, active=10, repeat=2) as prof:
            times = measure_step_times(graph, device, 30, prof)

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    def test_all_fusions_enabled(self, device, profiler_dir, monkeypatch):
        """Maximum fusion scenario — all fused paths active."""
        apply_graph_profiling_env(
            monkeypatch,
            FUSED_BN_ACT=1,
            FUSED_CONV_ACT=1,
            FUSED_LINEAR_ACT=1,
        )

        model = FusableConvNet(ch=128, use_bn=True, use_conv_act=True, use_linear_act=True).to(device).eval()
        sample = torch.randn(4, 3, 64, 64, device=device)
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=0, warmup=2, active=10, repeat=2) as prof:
            times = measure_step_times(graph, device, 30, prof)

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    def test_no_fusions_enabled(self, device, profiler_dir, monkeypatch):
        """Baseline with all fusions disabled."""
        apply_graph_profiling_env(
            monkeypatch,
            FUSED_BN_ACT=0,
            FUSED_CONV_ACT=0,
            FUSED_LINEAR_ACT=0,
        )

        model = FusableConvNet(ch=64, use_bn=False, use_conv_act=False, use_linear_act=False).to(device).eval()
        sample = torch.randn(2, 3, 32, 32, device=device)
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=0, warmup=1, active=10) as prof:
            times = measure_step_times(graph, device, 30, prof)

        assert_no_hang(times)


# ── Profile Markers Under Heavy Batch Fusion ─────────────────────────


class TestHeavyBatchFusion:

    @pytest.mark.timeout(300)
    def test_attention_fusion_50_iterations(self, device, profiler_dir, monkeypatch):
        """Heavy attention fusion (sdpa) for 50+ iterations with ~1B-param
        attention model in bfloat16."""
        apply_graph_profiling_env(monkeypatch)

        model = AttentionModel(**ATTN_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randn(
            2,
            ATTN_1B_CONFIG["seq_len"],
            ATTN_1B_CONFIG["dim"],
            device=device,
            dtype=torch.bfloat16,
        )
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=1, warmup=2, active=15, repeat=3) as prof:
            times = measure_step_times(graph, device, 55, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)
        assert_traces_valid(profiler_dir)

    @pytest.mark.timeout(300)
    def test_transformer_fusion_heavy_replay(self, device, profiler_dir, monkeypatch):
        """~1B-param GPT model with 50+ iterations stressing fusion + profiling."""
        apply_graph_profiling_env(
            monkeypatch,
            FUSED_BN_ACT=1,
            FUSED_CONV_ACT=1,
            FUSED_LINEAR_ACT=1,
        )

        model = GPTModel(**GPT_1B_CONFIG).to(device).to(torch.bfloat16).eval()
        sample = torch.randint(
            0,
            GPT_1B_CONFIG["vocab"],
            (2, GPT_1B_CONFIG["seq_len"]),
            device=device,
        )
        graph, _ = capture_graph(model, sample)

        with make_profiler(profiler_dir, wait=1, warmup=2, active=15, repeat=3) as prof:
            times = measure_step_times(graph, device, 55, prof)

        del graph, model
        _flush_gpu()

        assert_no_hang(times)
        traces = assert_traces_valid(profiler_dir)
        assert len(traces) >= 2, "Expected multiple trace files for 55-step run"

    def test_mixed_conv_attention_fusion(self, device, profiler_dir, monkeypatch):
        """Combine conv-based and attention-based models in the same session."""
        apply_graph_profiling_env(
            monkeypatch,
            FUSED_BN_ACT=1,
            FUSED_CONV_ACT=1,
            FUSED_LINEAR_ACT=1,
        )

        conv_model = FusableConvNet(ch=64).to(device).eval()
        attn_model = AttentionModel(**ATTN_1B_CONFIG).to(device).to(torch.bfloat16).eval()

        conv_sample = torch.randn(2, 3, 32, 32, device=device)
        attn_sample = torch.randn(
            2,
            ATTN_1B_CONFIG["seq_len"],
            ATTN_1B_CONFIG["dim"],
            device=device,
            dtype=torch.bfloat16,
        )

        conv_graph, _ = capture_graph(conv_model, conv_sample)
        attn_graph, _ = capture_graph(attn_model, attn_sample)

        with make_profiler(profiler_dir, wait=0, warmup=1, active=10) as prof:
            for step in range(20):
                conv_graph.replay()
                attn_graph.replay()
                torch.cuda.synchronize(device)
                prof.step()

        del conv_graph, attn_graph, conv_model, attn_model
        _flush_gpu()

        assert_traces_valid(profiler_dir)

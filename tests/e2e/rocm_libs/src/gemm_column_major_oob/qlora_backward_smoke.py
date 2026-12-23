# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch QLoRA-style forward + backward + optimizer smoke test for gfx1201 GEMM validation.

Runs one bf16 mixed-precision training step on a small transformer. Backward GEMMs have
different shapes than forward GEMMs, so this exercises both directions on the target GPU.

Final stdout line is one of ``PASSED: All cases passed``, ``FAILED: <reason>`` or
``SKIPPED: <reason>``. A missing PyTorch or GPU is reported as SKIPPED because it is an
environment gap, not a regression in the GEMM fix under test.
"""

import logging
import math
import sys
import traceback

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_VOCAB_SIZE = 50257
_HIDDEN_SIZE = 512
_INTERMEDIATE_SIZE = 2048
_NUM_LAYERS = 2
_NUM_HEADS = 8
_BATCH_SIZE = 4
_SEQ_LEN = 512


def check_gpu_availability() -> bool:
    """Return True when PyTorch is importable and a HIP GPU is visible to it."""
    try:
        import torch
    except ImportError:
        logger.warning("PyTorch not available; skipping test")
        return False

    if not torch.cuda.is_available():
        logger.warning("torch.cuda not available; skipping test")
        return False

    try:
        logger.info("GPU detected: %s", torch.cuda.get_device_name(0))
    except RuntimeError as exc:
        logger.warning("Could not query GPU name: %s", exc)
    return True


def build_minimal_transformer():
    """Build a small transformer (embedding, attention + MLP blocks, LM head)."""
    from torch import nn

    class Block(nn.Module):
        """Self-attention and feed-forward block with residual connections."""

        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(_HIDDEN_SIZE, _NUM_HEADS, batch_first=True)
            self.mlp = nn.Sequential(
                nn.Linear(_HIDDEN_SIZE, _INTERMEDIATE_SIZE),
                nn.GELU(),
                nn.Linear(_INTERMEDIATE_SIZE, _HIDDEN_SIZE),
            )
            self.norm1 = nn.LayerNorm(_HIDDEN_SIZE)
            self.norm2 = nn.LayerNorm(_HIDDEN_SIZE)

        def forward(self, x):
            attn_out, _ = self.attn(x, x, x)
            x = self.norm1(x + attn_out)
            return self.norm2(x + self.mlp(x))

    class Transformer(nn.Module):
        """Embedding -> stacked blocks -> LM head."""

        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(_VOCAB_SIZE, _HIDDEN_SIZE)
            self.layers = nn.ModuleList([Block() for _ in range(_NUM_LAYERS)])
            self.lm_head = nn.Linear(_HIDDEN_SIZE, _VOCAB_SIZE)

        def forward(self, input_ids):
            x = self.embed(input_ids)
            for layer in self.layers:
                x = layer(x)
            return self.lm_head(x)

    return Transformer()


def run_training_step() -> bool:
    """Run one forward + backward + optimizer step in bf16 autocast; raise on non-finite values."""
    import torch
    from torch import nn

    model = build_minimal_transformer().to("cuda")
    # fp32 master weights with bf16 autocast, matching QLoRA mixed precision. bf16 shares
    # fp32's exponent range, so no GradScaler is needed.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    input_ids = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, _SEQ_LEN), device="cuda")
    target_ids = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, _SEQ_LEN), device="cuda")

    logger.info("Forward pass...")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids)
        loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), target_ids.view(-1))

    loss_val = loss.detach().cpu().item()
    if not math.isfinite(loss_val):
        raise ValueError(f"Loss is non-finite after forward: {loss_val}")
    logger.info("Loss after forward: %.6f", loss_val)

    logger.info("Backward pass...")
    loss.backward()

    checked = 0
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        grad_max = param.grad.abs().max().item()
        if not math.isfinite(grad_max):
            raise ValueError(f"Gradient is non-finite for {name}: {grad_max}")
        checked += 1
    if checked == 0:
        raise ValueError("No gradients were produced by the backward pass")
    logger.info("All %d gradients are finite", checked)

    logger.info("Optimizer step...")
    optimizer.step()
    optimizer.zero_grad()
    return True


def main() -> int:
    """Entry point; returns the process exit code."""
    try:
        if not check_gpu_availability():
            print("SKIPPED: PyTorch or HIP GPU support not available")
            return 0

        if run_training_step():
            print("PASSED: All cases passed")
            return 0
        print("FAILED: Training step returned False")
        return 1
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("Exception occurred: %s", exc)
        logger.error(traceback.format_exc())
        print(f"FAILED: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

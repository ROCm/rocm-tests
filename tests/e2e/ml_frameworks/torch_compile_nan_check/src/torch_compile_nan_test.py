# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Check whether torch.compile produces NaN values on a small causal LM.

Inf is logged as a warning and does not fail the run. NaN fails the iteration.
A graph break fails the compile path. The process exit code follows the
logged result so the test can tell a product failure from a hang.
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

torch.backends.cuda.matmul.allow_tf32 = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.debug = False
torch.backends.cudnn.allow_tf32 = False
torch._inductor.config.max_autotune = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GRAPH_BREAK_KEYWORDS = [
    "graph break",
    "logger not supported",
    "ignore_logger_methods",
    "Unsupported",
]


def is_graph_break_error(error: BaseException) -> bool:
    """Return True when torch.compile refused the graph."""
    message = str(error).lower()
    return any(keyword.lower() in message for keyword in GRAPH_BREAK_KEYWORDS)


def check_for_nan(tensor: torch.Tensor | None, name: str) -> bool:
    """Return True when the tensor contains any NaN."""
    if tensor is None:
        return False
    nan_mask = torch.isnan(tensor)
    if not nan_mask.any():
        return False
    nan_count = int(nan_mask.sum().item())
    total_count = int(tensor.numel())
    logger.error(
        "%s: Found %d/%d NaN values (%.2f%%)",
        name,
        nan_count,
        total_count,
        (nan_count / total_count) * 100,
    )
    logger.error("   Shape: %s, Dtype: %s", tensor.shape, tensor.dtype)
    return True


def check_for_inf(tensor: torch.Tensor | None, name: str) -> bool:
    """Return True when the tensor contains any Inf. This is a warning only."""
    if tensor is None:
        return False
    inf_mask = torch.isinf(tensor)
    if not inf_mask.any():
        return False
    inf_count = int(inf_mask.sum().item())
    total_count = int(tensor.numel())
    logger.warning(
        "%s: Found %d/%d Inf values (%.2f%%)",
        name,
        inf_count,
        total_count,
        (inf_count / total_count) * 100,
    )
    logger.warning("   Shape: %s, Dtype: %s", tensor.shape, tensor.dtype)
    return True


def check_model_params_for_nan(model: torch.nn.Module) -> tuple[bool, bool]:
    """Scan parameters before the compiled run."""
    has_nan = False
    has_inf = False
    for name, param in model.named_parameters():
        if param is not None and param.data is not None:
            has_nan = check_for_nan(param.data, f"Parameter: {name}") or has_nan
            has_inf = check_for_inf(param.data, f"Parameter: {name}") or has_inf
    return has_nan, has_inf


def check_gradients_for_nan(model: torch.nn.Module) -> tuple[bool, bool]:
    """Scan gradients after the backward pass."""
    has_nan = False
    has_inf = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_nan = check_for_nan(param.grad, f"Gradient: {name}") or has_nan
            has_inf = check_for_inf(param.grad, f"Gradient: {name}") or has_inf
    return has_nan, has_inf


def download_and_test_model(  # noqa: C901
    model_name: str = "amd/ReasonLite-0.6B",
    use_compile: bool = True,
    batch_size: int = 2,
    seq_length: int = 128,
    num_iterations: int = 3,
) -> tuple[bool, str | None]:
    """Download the model, compile it, and check outputs and gradients."""
    logger.info("=" * 80)
    logger.info("Testing Model: %s", model_name)
    logger.info("Device: %s", "rocm" if device.type == "cuda" else "CPU")
    logger.info("Torch Compile: %s", "Enabled" if use_compile else "Disabled")
    logger.info("Batch Size: %d, Seq Length: %d", batch_size, seq_length)
    logger.info("=" * 80)

    failure_reason = None
    logger.info("Downloading model and tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
        ).to(device)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        num_params = sum(param.numel() for param in model.parameters())
        logger.info("Model loaded successfully")
        logger.info("Model size: %s parameters (%.2fB)", f"{num_params:,}", num_params / 1e9)
    except Exception as exc:  # any download failure is a product result
        logger.error("Failed to download model: %s", exc)
        return False, str(exc)

    logger.info("Checking initial model parameters...")
    param_nan, _param_inf = check_model_params_for_nan(model)
    if param_nan:
        logger.error("Model parameters contain NaN values before testing!")
        return False, "Model parameters contain NaN values before testing"
    logger.info("Initial model parameters OK (no NaN/Inf)")

    if use_compile:
        logger.info("Compiling model with torch.compile (fullgraph=True)...")
        try:
            model = torch.compile(model, mode="default", fullgraph=True, backend="inductor")
            logger.info("Model compiled successfully")
        except Exception as exc:  # compile failure is a product result
            print(f"[ERROR] Failed to compile model: {exc}")
            print(traceback.format_exc())
            return False, f"torch.compile failed: {exc}"

    logger.info("Running %d test iterations...", num_iterations)
    all_passed = True
    for iteration in range(num_iterations):
        logger.info("=" * 80)
        logger.info("Iteration %d/%d", iteration + 1, num_iterations)
        logger.info("=" * 80)
        torch.manual_seed(iteration)
        input_ids = torch.randint(0, tokenizer.vocab_size, (batch_size, seq_length), device=device)
        attention_mask = torch.ones_like(input_ids)
        try:
            logger.info("Running forward pass...")
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            logits = outputs.logits
            loss = outputs.loss
            logger.info("   Loss: %.6f", loss.item())
            logger.info("   Logits shape: %s", logits.shape)
            has_nan = check_for_nan(logits, "Forward: logits") or check_for_nan(loss, "Forward: loss")
            has_inf = check_for_inf(logits, "Forward: logits") or check_for_inf(loss, "Forward: loss")
            if not has_nan and not has_inf:
                logger.info("Forward pass: No NaN/Inf in outputs")
            logger.info("Running backward pass...")
            loss.backward()
            grad_nan, grad_inf = check_gradients_for_nan(model)
            if grad_nan:
                logger.error("Backward pass: NaN found in gradients!")
                has_nan = True
            elif grad_inf:
                logger.warning("Backward pass: Inf found in gradients!")
                has_inf = True
            else:
                logger.info("Backward pass: No NaN/Inf in gradients")
            model.zero_grad()
            if has_nan:
                logger.error("Iteration %d: FAILED (NaN detected)", iteration + 1)
                failure_reason = f"Iteration {iteration + 1}: NaN detected"
                all_passed = False
            elif has_inf:
                logger.warning("Iteration %d: WARNING (Inf detected)", iteration + 1)
            else:
                logger.info("Iteration %d: PASSED", iteration + 1)
        except Exception as exc:  # iteration errors are product results
            if is_graph_break_error(exc):
                logger.error("Model cannot run with torch.compile (fullgraph=True).")
                logger.error("Skipping remaining iterations.")
                return False, f"Graph break: {exc}"
            logger.error("Error during iteration %d: %s", iteration + 1, exc)
            logger.debug(traceback.format_exc())
            failure_reason = f"Iteration {iteration + 1}: {exc}"
            all_passed = False

    logger.info("=" * 80)
    logger.info("FINAL REPORT")
    logger.info("=" * 80)
    logger.info("Model: %s", model_name)
    logger.info("Torch Compile: %s", "Enabled" if use_compile else "Disabled")
    logger.info("Iterations: %d", num_iterations)
    if all_passed:
        logger.info("ALL TESTS PASSED - No NaN values detected!")
    else:
        logger.error("TESTS FAILED - NaN values detected!")
    logger.info("=" * 80)
    return all_passed, failure_reason


def main() -> int:
    parser = argparse.ArgumentParser(description="Test LLM models for NaN values with torch.compile")
    parser.add_argument("--model", type=str, default="amd/ReasonLite-0.6B")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-length", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    passed, reason = download_and_test_model(
        model_name=args.model,
        use_compile=not args.no_compile,
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        num_iterations=args.iterations,
    )
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info("Model Name: %s", args.model)
    logger.info("Execution Status: %s", "PASSED" if passed else "FAILED")
    if reason:
        logger.info("Failure Reason: %s", reason)
    logger.info("=" * 80)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

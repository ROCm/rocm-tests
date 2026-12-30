# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# Lint relaxed to keep the script code as written.
# ruff: noqa: C901, RUF059
"""
Test script to check if torch.compile generates NaN values with real LLM models.
Downloads a small model and runs inference + backward pass to check for NaN values.
"""

import argparse
import logging

from sensitive_filter import SensitiveDataFilter, log_exc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
# Runs as its own process, so its root handlers need the redaction filter.
SensitiveDataFilter.attach_to_handlers(*logging.getLogger().handlers)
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


def is_graph_break_error(error):
    """Check if the exception is a torch.compile graph break error."""
    msg = str(error).lower()
    return any(kw.lower() in msg for kw in GRAPH_BREAK_KEYWORDS)


def check_for_nan(tensor, name):
    """Check if tensor contains NaN values and log diagnostics."""
    if tensor is None:
        return False

    nan_mask = torch.isnan(tensor)
    if nan_mask.any():
        nan_count = nan_mask.sum().item()
        total_count = tensor.numel()
        nan_percentage = (nan_count / total_count) * 100
        logger.error(
            "%s: Found %d/%d NaN values (%.2f%%)",
            name,
            nan_count,
            total_count,
            nan_percentage,
        )
        logger.error("   Shape: %s, Dtype: %s", tensor.shape, tensor.dtype)
        valid_mask = ~nan_mask
        if valid_mask.any():
            valid_vals = tensor[valid_mask]
            logger.error("   Min (non-NaN): %s", valid_vals.min().item())
            logger.error("   Max (non-NaN): %s", valid_vals.max().item())
        else:
            logger.error("   All values are NaN!")
        return True
    return False


def check_for_inf(tensor, name):
    """Check if tensor contains Inf values and log diagnostics."""
    if tensor is None:
        return False

    inf_mask = torch.isinf(tensor)
    if inf_mask.any():
        inf_count = inf_mask.sum().item()
        total_count = tensor.numel()
        inf_percentage = (inf_count / total_count) * 100
        logger.warning(
            "%s: Found %d/%d Inf values (%.2f%%)",
            name,
            inf_count,
            total_count,
            inf_percentage,
        )
        logger.warning("   Shape: %s, Dtype: %s", tensor.shape, tensor.dtype)
        return True
    return False


def check_model_params_for_nan(model):
    """Check if model parameters contain NaN values."""
    has_nan = False
    has_inf = False

    for name, param in model.named_parameters():
        if param is not None and param.data is not None:
            has_nan |= check_for_nan(param.data, f"Parameter: {name}")
            has_inf |= check_for_inf(param.data, f"Parameter: {name}")

    return has_nan, has_inf


def check_gradients_for_nan(model):
    """Check if gradients contain NaN values."""
    has_nan = False
    has_inf = False

    for name, param in model.named_parameters():
        if param.grad is not None:
            has_nan |= check_for_nan(param.grad, f"Gradient: {name}")
            has_inf |= check_for_inf(param.grad, f"Gradient: {name}")

    return has_nan, has_inf


def download_and_test_model(
    model_name="amd/ReasonLite-0.6B", use_compile=True, batch_size=2, seq_length=128, num_iterations=3
):
    """
    Download a model and test for NaN values with torch.compile.

    Args:
        model_name: HuggingFace model name (default: amd/ReasonLite-0.6B).
                    Other options: "gpt2-medium" (355M), "facebook/opt-125m" (125M)
        use_compile: Whether to use torch.compile
        batch_size: Batch size for testing
        seq_length: Sequence length
        num_iterations: Number of test iterations
    """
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

        logger.info("Model loaded successfully")

        num_params = sum(p.numel() for p in model.parameters())
        logger.info("Model size: %s parameters (%.2fB)", f"{num_params:,}", num_params / 1e9)

    except Exception as e:
        logger.error("Failed to download model: %s", e)
        return False, str(e)

    logger.info("Checking initial model parameters...")
    param_nan, param_inf = check_model_params_for_nan(model)
    if param_nan:
        logger.error("Model parameters contain NaN values before testing!")
        return False, "Model parameters contain NaN values before testing"
    logger.info("Initial model parameters OK (no NaN/Inf)")

    if use_compile:
        logger.info("Compiling model with torch.compile (fullgraph=True)...")
        try:
            model = torch.compile(model, mode="default", fullgraph=True, backend="inductor")
            logger.info("Model compiled successfully")
        except Exception as e:
            logger.error("Failed to compile model: %s", e)
            log_exc(logger)
            return False, f"torch.compile failed: {e}"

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

            has_nan = False
            has_inf = False

            has_nan |= check_for_nan(logits, "Forward: logits")
            has_inf |= check_for_inf(logits, "Forward: logits")

            has_nan |= check_for_nan(loss, "Forward: loss")
            has_inf |= check_for_inf(loss, "Forward: loss")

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

        except Exception as e:
            if is_graph_break_error(e):
                logger.error("Model cannot run with torch.compile (fullgraph=True).")
                logger.error("Skipping remaining iterations.")
                return False, f"Graph break: {e}"

            logger.error("Error during iteration %d: %s", iteration + 1, e)
            log_exc(logger, level=logging.DEBUG)
            failure_reason = f"Iteration {iteration + 1}: {e}"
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


def main():
    parser = argparse.ArgumentParser(description="Test LLM models for NaN values with torch.compile")
    parser.add_argument(
        "--model",
        type=str,
        default="amd/ReasonLite-0.6B",
        help="HuggingFace model name (default: amd/ReasonLite-0.6B). " "Examples: facebook/opt-125m, etc.",
    )
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile (default: enabled)")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size (default: 2)")
    parser.add_argument("--seq-length", type=int, default=128, help="Sequence length (default: 128)")
    parser.add_argument("--iterations", type=int, default=3, help="Number of test iterations (default: 3)")

    args = parser.parse_args()

    models_to_test = [args.model]

    all_results = []
    for model_name in models_to_test:
        passed, reason = download_and_test_model(
            model_name=model_name,
            use_compile=not args.no_compile,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            num_iterations=args.iterations,
        )
        all_results.append((model_name, passed, reason))

    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    for model_name, passed, reason in all_results:
        status = "PASSED" if passed else "FAILED"
        logger.info("Model Name: %s", model_name)
        logger.info("Execution Status: %s", status)
        if reason:
            logger.info("Failure Reason: %s", reason)
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

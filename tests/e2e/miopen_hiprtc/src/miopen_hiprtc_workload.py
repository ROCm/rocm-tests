# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run one MIOpen-backed PyTorch workload against an empty kernel cache.

Runs on the node under test with the Python that has ROCm PyTorch installed. The MIOpen
kernel and user-database caches point at a fresh temporary directory, so every kernel
is compiled at runtime. MIOpen's own log goes to stderr; the last stdout line is
``MIOPEN_HIPRTC_RESULT=<json>``.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import shutil
import sys
import tempfile
import traceback

RESULT_PREFIX = "MIOPEN_HIPRTC_RESULT="

OPS = ("batchnorm2d", "gru", "lstm", "training_loop")
DTYPES = ("float32", "float16")

EXIT_WORKLOAD_ERROR = 1
EXIT_NO_GPU = 3

_SEED = 1234

# Largest difference from a CPU float32 reference that still counts as correct, relative to
# the largest reference value (or to 1.0 when the reference is smaller than that).
_TOLERANCE = {"float32": 1e-4, "float16": 1e-2}
_LOSS_TOLERANCE = 1e-3

_ENV_KEYS = ("HIP_PATH", "ROCM_PATH", "INCLUDE", "LIB", "VCINSTALLDIR", "WindowsSdkDir")
_PATH_HINTS = ("rocm", "hip", "visual studio", "windows kits")

_MSVC_STL_PATTERN = ("Microsoft Visual Studio", "*", "*", "VC", "Tools", "MSVC", "*", "include", "type_traits")
_WINDOWS_SDK_PATTERN = ("Windows Kits", "10", "Include", "*", "ucrt", "stdlib.h")


def _toolchain() -> dict:
    """Report whether the MSVC standard library and the Windows SDK are installed."""
    roots = [os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)")]
    roots = [root for root in roots if root]
    msvc_stl = [hit for root in roots for hit in glob.glob(os.path.join(root, *_MSVC_STL_PATTERN))]
    windows_sdk = [hit for root in roots for hit in glob.glob(os.path.join(root, *_WINDOWS_SDK_PATTERN))]
    if msvc_stl and windows_sdk:
        label = "dev_tools"
    elif not msvc_stl and not windows_sdk:
        label = "clean"
    else:
        label = "partial"
    return {"label": label, "msvc_stl": bool(msvc_stl), "windows_sdk": bool(windows_sdk)}


def _environment_snapshot() -> dict:
    """Capture the variables that decide where the runtime compiler looks for headers."""
    snapshot = {key: os.environ[key] for key in _ENV_KEYS if key in os.environ}
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    snapshot["PATH_HINTS"] = [entry for entry in path_entries if any(hint in entry.lower() for hint in _PATH_HINTS)]
    return snapshot


def _configure_miopen(root: str) -> str:
    """Point MIOpen at empty caches, turn on the logging the checks read, return the kernel cache."""
    kernels = os.path.join(root, "kernels")
    user_db = os.path.join(root, "userdb")
    os.makedirs(kernels)
    os.makedirs(user_db)
    os.environ.update(
        {
            "MIOPEN_CUSTOM_CACHE_DIR": kernels,
            "MIOPEN_USER_DB_PATH": user_db,
            "MIOPEN_DISABLE_CACHE": "0",
            "MIOPEN_ENABLE_LOGGING": "1",
            "MIOPEN_LOG_LEVEL": "6",
            "MIOPEN_DEBUG_COMGR_LOG_OPTIONS": "1",
            # The compiler library keeps its own cache, which would survive between runs.
            "AMD_COMGR_CACHE": "0",
        }
    )
    return kernels


def _count_files(root: str) -> int:
    return sum(len(files) for _, _, files in os.walk(root))


def _build(torch, op: str):
    """Return ``(module, input_shape)`` for a single-operator workload."""
    nn = torch.nn
    if op == "batchnorm2d":
        return nn.BatchNorm2d(100), (20, 100, 35, 45)
    if op == "gru":
        return nn.GRU(64, 128, num_layers=2, batch_first=True), (8, 32, 64)
    return nn.LSTM(64, 128, num_layers=2, batch_first=True), (8, 32, 64)


def _first_output(out):
    return out[0] if isinstance(out, tuple) else out


def _max_diff(gpu_tensor, cpu_tensor) -> float:
    """Return the largest difference, relative to the reference magnitude when that exceeds 1."""
    reference = cpu_tensor.detach().float()
    difference = (gpu_tensor.detach().cpu().float() - reference).abs().max()
    return float(difference) / max(1.0, float(reference.abs().max()))


def _run_operator(torch, op: str, dtype_name: str) -> dict:
    """Run forward and backward once on the GPU and compare both with a CPU float32 reference."""
    module, shape = _build(torch, op)
    reference = copy.deepcopy(module).float()
    dtype = getattr(torch, dtype_name)
    module = module.cuda()
    if op != "batchnorm2d":
        # PyTorch routes batch norm to MIOpen only when its weights are float32, whatever the input type.
        module = module.to(dtype)
    tolerance = _TOLERANCE[dtype_name]

    x = torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
    out = _first_output(module(x))
    weights = torch.randn(out.shape, device="cuda", dtype=torch.float32)
    (out.float() * weights).sum().backward()
    torch.cuda.synchronize()

    x_ref = x.detach().cpu().float().requires_grad_(True)
    out_ref = _first_output(reference(x_ref))
    (out_ref * weights.detach().cpu().float()).sum().backward()

    forward_max_diff = _max_diff(out, out_ref)
    input_grad_max_diff = _max_diff(x.grad, x_ref.grad)
    param_grad_diffs = [
        _max_diff(gpu_param.grad, cpu_param.grad)
        for gpu_param, cpu_param in zip(module.parameters(), reference.parameters(), strict=True)
    ]
    grads = [x.grad] + [param.grad for param in module.parameters()]
    return {
        "forward_max_diff": forward_max_diff,
        "forward_ok": forward_max_diff <= tolerance,
        "grads_finite": all(g is not None and bool(torch.isfinite(g).all()) for g in grads),
        "input_grad_nonzero": bool(x.grad.abs().max() > 0),
        "grads_ok": input_grad_max_diff <= tolerance and all(diff <= tolerance for diff in param_grad_diffs),
        "input_grad_max_diff": input_grad_max_diff,
        "param_grad_max_diff": max(param_grad_diffs) if param_grad_diffs else 0.0,
    }


def _train(torch, model, data, target, iterations: int) -> list[float]:
    """Run *iterations* SGD steps and return the loss of each."""
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    losses = []
    for _ in range(iterations):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(data), target)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def _run_training_loop(torch, iterations: int) -> dict:
    """Train BatchNorm2d -> GRU -> LSTM -> Linear on the GPU and compare the losses with the CPU."""
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.BatchNorm2d(3)
            self.gru = nn.GRU(48, 32, batch_first=True)
            self.lstm = nn.LSTM(32, 32, batch_first=True)
            self.head = nn.Linear(32, 1)

        def forward(self, x):
            x = self.norm(x)
            batch, channels, height, width = x.shape
            x = x.permute(0, 2, 1, 3).reshape(batch, height, channels * width)
            x, _ = self.gru(x)
            x, _ = self.lstm(x)
            return self.head(x.mean(dim=1))

    model = Net()
    reference = copy.deepcopy(model)
    data = torch.randn(8, 3, 16, 16)
    target = torch.randn(8, 1)
    losses = _train(torch, model.cuda(), data.cuda(), target.cuda(), iterations)
    reference_losses = _train(torch, reference, data, target, iterations)
    return {
        "losses": losses,
        "reference_losses": reference_losses,
        "losses_match": all(
            abs(loss - expected) <= _LOSS_TOLERANCE for loss, expected in zip(losses, reference_losses, strict=True)
        ),
        "losses_finite": all(math.isfinite(value) for value in losses),
        "loss_decreased": len(losses) >= 2 and losses[-1] < losses[0],
    }


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=OPS, required=True)
    parser.add_argument("--dtype", choices=DTYPES, default="float32")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--disable-cudnn", action="store_true", help="route PyTorch away from MIOpen")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    root = tempfile.mkdtemp(prefix="miopen_cold_cache_")
    result: dict = {
        "op": args.op,
        "dtype": args.dtype,
        "cudnn_enabled": not args.disable_cudnn,
        "toolchain": _toolchain(),
        "environment": _environment_snapshot(),
    }
    exit_code = 0
    kernel_cache = _configure_miopen(root)
    try:
        import torch

        result["torch"] = torch.__version__
        result["hip"] = torch.version.hip
        if not torch.version.hip or not torch.cuda.is_available():
            result["error"] = "ROCm PyTorch with a visible GPU is required"
            exit_code = EXIT_NO_GPU
        else:
            properties = torch.cuda.get_device_properties(0)
            result["device"] = properties.name
            result["gpu_arch"] = getattr(properties, "gcnArchName", "").split(":")[0]
            result["miopen_version"] = torch.backends.cudnn.version()
            torch.backends.cudnn.enabled = not args.disable_cudnn
            torch.manual_seed(_SEED)
            if args.op == "training_loop":
                result.update(_run_training_loop(torch, args.iterations))
            else:
                result.update(_run_operator(torch, args.op, args.dtype))
    except Exception:
        result["error"] = traceback.format_exc()
        exit_code = EXIT_WORKLOAD_ERROR
    finally:
        result["cache_files_after"] = _count_files(kernel_cache)
        shutil.rmtree(root, ignore_errors=True)
    print(RESULT_PREFIX + json.dumps(result), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

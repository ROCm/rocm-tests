# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Triton Proton started after PyTorch used the GPU: the process aborts at exit (std::out_of_range).

  proton_exit_abort.py OUT_DIR VARIANT

VARIANT
  torch_after      (failing) Proton session with 20 @triton.jit launches, proton.finalize(), then one PyTorch kernel
  triton_only      control: the same session, no PyTorch kernel after triton.profiler is imported
  torch_in_session one PyTorch kernel inside the session, nothing after proton.finalize()
  import_only      triton.profiler imported after the GPU was used, no session, then one PyTorch kernel
  new_triton       the same session, then a second @triton.jit kernel launched for the first time (no PyTorch kernel)
Environment: PROTON_IMPORT=late (default), early (triton.profiler imported before torch), after_torch_import
(imported right after `import torch`, before any GPU use) or none (no Proton at all: the same work as the reference);
PROTON_BACKEND=roctracer selects Proton's roctracer backend; GATE=<file> waits for that file before exiting (to attach
a debugger). PRELOAD=1 runs w.add_(0.0) once before the import, so the code object of the PyTorch add kernel used after
the import is already loaded; OTHER_OP=1 adds w.mul_(1.0) after the import, a PyTorch kernel not run before (its code
object loads then).

Prints "DONE variant=.. import=.. backend=.. preload=0|1 other_op=0|1 pcs_env_before=.. pcs_env_after=.. kernels_ok=1"
when all work is complete and checked; anything after that line is process teardown. pcs_env_* is
ROCPROFILER_PC_SAMPLING_BETA_ENABLED in the C environment (Proton's import sets it with setenv, which os.environ does
not show) before and after the import ("unset" when not set).
"""

import ctypes
import os
import sys
import time

IMPORT = os.environ.get("PROTON_IMPORT", "late")
BACKEND = os.environ.get("PROTON_BACKEND") or None
PRELOAD = os.environ.get("PRELOAD") == "1"
OTHER_OP = os.environ.get("OTHER_OP") == "1"
_libc = ctypes.CDLL(None)
_libc.getenv.restype = ctypes.c_char_p


def pcs_env():
    v = _libc.getenv(b"ROCPROFILER_PC_SAMPLING_BETA_ENABLED")
    return v.decode() if v is not None else "unset"


pcs = {"before": pcs_env(), "after": "-"}
if IMPORT == "early":
    import triton.profiler as proton
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

if IMPORT == "after_torch_import":
    import triton.profiler as proton


@triton.jit
def add_kernel(x, y, z, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(z + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)


@triton.jit
def set_kernel(w, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(w + i, tl.zeros([BLOCK], dtype=tl.float32) + 3.0, mask=i < n)


out, variant = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
x = torch.ones(1 << 20, device="cuda")
y = torch.ones_like(x)
z = torch.zeros_like(x)
w = torch.zeros_like(x)
add_kernel[(1024,)](x, y, z, x.numel(), BLOCK=1024)  # PyTorch and Triton have used the GPU
torch.cuda.synchronize()
ok = bool((z == 2).all())  # checked before Proton is imported
z.zero_()
torch.cuda.synchronize()
if PRELOAD:
    w.add_(0.0)  # loads the add kernel's code object now, before the import
    torch.cuda.synchronize()

if IMPORT == "late":
    import triton.profiler as proton
if IMPORT != "none":
    pcs["after"] = pcs_env()
if variant != "import_only":
    if IMPORT != "none":
        proton.start(os.path.join(out, "proton"), hook="triton", backend=BACKEND)
    for _ in range(20):
        add_kernel[(1024,)](x, y, z, x.numel(), BLOCK=1024)
    if variant == "torch_in_session":
        w.add_(3.0)
    torch.cuda.synchronize()
    if IMPORT != "none":
        proton.finalize()
if variant in ("torch_after", "import_only"):
    w.add_(3.0)  # one PyTorch (HIP C++) kernel
    if OTHER_OP:
        w.mul_(1.0)  # a PyTorch kernel not run before: its code object loads here
    torch.cuda.synchronize()
if variant == "new_triton":
    set_kernel[(1024,)](w, w.numel(), BLOCK=1024)  # first launch: its code object is loaded now
    torch.cuda.synchronize()
# Triton results are read back with a host copy (no kernel); the PyTorch result likewise.
zh = z.cpu()
wh = w.cpu()
ok = ok and (variant == "import_only" or bool((zh == 2).all()))
ok = ok and bool((wh == (3.0 if variant != "triton_only" else 0.0)).all())
print(
    f"DONE variant={variant} import={IMPORT} backend={BACKEND or 'default'} preload={int(PRELOAD)} "
    f"other_op={int(OTHER_OP)} pcs_env_before={pcs['before']} pcs_env_after={pcs['after']} kernels_ok={int(ok)}",
    flush=True,
)
gate = os.environ.get("GATE")
if gate:
    print(f"GATE pid={os.getpid()}", flush=True)
    while not os.path.exists(gate):
        time.sleep(0.2)

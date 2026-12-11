# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Triton Proton (default rocprofiler-sdk backend on AMD) next to PyTorch, in four phases with known kernel counts.

  proton_phases.py OUT_DIR

Each phase launches its own @triton.jit kernel N times (default 20), so every tool's records can be counted by name:
  k_before    before triton.profiler is imported (only when PROTON_IMPORT=late)
  k_imported  after the import, before proton.start()
  k_session   inside the Proton session (plus N torch.mm GEMMs, hipBLASLt)
  k_after     after proton.finalize()

Environment:
  PROTON_IMPORT   late (default): torch uses the GPU, then triton.profiler is imported
                  after_torch_import: torch imported, triton.profiler imported before any GPU use
                  early: triton.profiler imported before torch
                  none: no Proton
  PROTON_BACKEND  empty (default backend: rocprofiler-sdk on AMD) or roctracer
  TPROF=1         torch.profiler (CPU + CUDA) around the session phase as well
  N               launches per phase

Prints one line:
  PHASES import=.. backend=.. tprof=.. expected=N pcs_env_before=.. pcs_env_after=.. proton: k_imported=.. k_session=..
         gemm=.. kernel_nodes=.. | torch.profiler: k_session=.. gemm=.. | ok=1|0
pcs_env_* is ROCPROFILER_PC_SAMPLING_BETA_ENABLED in the C environment (Proton's import sets it with setenv when it is
unset; os.environ does not show that) before and after `import triton.profiler` ("unset" when not set, "-" without an
import).
The results of every phase are checked before proton.finalize().
"""

import ctypes
import json
import os
import sys

IMPORT = os.environ.get("PROTON_IMPORT", "late")
BACKEND = os.environ.get("PROTON_BACKEND") or None
TPROF = os.environ.get("TPROF") == "1"
N = int(os.environ.get("N", "20"))
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
_libc = ctypes.CDLL(None)
_libc.getenv.restype = ctypes.c_char_p


def pcs_env():
    v = _libc.getenv(b"ROCPROFILER_PC_SAMPLING_BETA_ENABLED")
    return v.decode() if v is not None else "unset"


pcs = {"before": pcs_env(), "after": "-"}
if IMPORT == "early":
    import triton.profiler as proton
import torch  # noqa: E402

if IMPORT == "after_torch_import":
    import triton.profiler as proton


src = """
@triton.jit
def {name}(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(y + i, tl.load(y + i, mask=m) + tl.load(x + i, mask=m), mask=m)
"""
import importlib.util  # noqa: E402  (Triton needs the kernels' source in a real file)

kfile = os.path.join(OUT, "phase_kernels.py")
with open(kfile, "w") as f:
    f.write("import triton\nimport triton.language as tl\n")
    for nm in ("k_before", "k_imported", "k_session", "k_after"):
        f.write(src.format(name=nm))
spec = importlib.util.spec_from_file_location("phase_kernels", kfile)
pk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pk)

x = torch.ones(1 << 20, device="cuda")
ys = {nm: torch.zeros_like(x) for nm in ("k_before", "k_imported", "k_session", "k_after")}
a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")
torch.mm(a, b)  # loads hipBLASLt before any Proton session
torch.cuda.synchronize()


def launch(nm, count=N):
    k = getattr(pk, nm)
    for _ in range(count):
        k[(x.numel() // 1024,)](x, ys[nm], x.numel(), BLOCK=1024)
    torch.cuda.synchronize()


if IMPORT == "late":
    launch("k_before")
    import triton.profiler as proton
if IMPORT != "none":
    pcs["after"] = pcs_env()
launch("k_imported")

tp = None
if IMPORT != "none":
    proton.start(os.path.join(OUT, "proton"), hook="triton", backend=BACKEND)
if TPROF:
    tp = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
    tp.__enter__()
launch("k_session")
for _ in range(N):
    torch.mm(a, b)
torch.cuda.synchronize()
if tp is not None:
    tp.__exit__(None, None, None)
    tp.export_chrome_trace(os.path.join(OUT, "tprof.json"))
expected = {"k_before": N if IMPORT == "late" else 0, "k_imported": N, "k_session": N}
ok = all(bool((ys[nm] == c).all()) for nm, c in expected.items())  # checked before finalize, on purpose
if IMPORT != "none":
    proton.finalize()
launch("k_after")  # Triton kernel after finalize: no torch kernel here


def strip_kd(s):
    for suf in (" [clone .kd]", ".kd"):
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


res = []
if IMPORT != "none":
    counts, nodes = {}, 0
    path = os.path.join(OUT, "proton.hatchet")
    if os.path.exists(path):

        def walk(nd):
            global nodes
            nm = nd.get("frame", {}).get("name", "")
            if nm and nm != "ROOT":
                nodes += 1
                c = nd.get("metrics", {}).get("count")
                key = "gemm" if nm.startswith("Cijk") else nm
                if c:
                    counts[key] = counts.get(key, 0) + int(c)
            for ch in nd.get("children", []):
                walk(ch)

        with open(path) as fh:
            walk(json.load(fh)[0])
    else:
        nodes = -1
    res.append(
        "proton: "
        + " ".join(f"{k}={counts.get(k, 0)}" for k in ("k_before", "k_imported", "k_session", "k_after", "gemm"))
        + f" kernel_nodes={nodes}"
    )
if TPROF:
    with open(os.path.join(OUT, "tprof.json")) as fh:
        ev = json.load(fh)["traceEvents"]
    ks = [strip_kd(e["name"]) for e in ev if e.get("cat") == "kernel"]
    res.append(
        f"torch.profiler: k_session={ks.count('k_session')} gemm={sum(1 for k in ks if k.startswith('Cijk'))} "
        f"all_kernels={len(ks)}"
    )
print(
    f"PHASES import={IMPORT} backend={BACKEND or 'default'} tprof={int(TPROF)} expected={N} "
    f"pcs_env_before={pcs['before']} pcs_env_after={pcs['after']} " + " | ".join(res) + f" | ok={int(ok)}",
    flush=True,
)

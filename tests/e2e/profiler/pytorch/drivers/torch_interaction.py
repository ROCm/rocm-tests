# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch interaction probe: PyTorch runtime machinery the profiler can change, one self-checking case per process.

  torch_interaction.py <case> <outdir>
  torch_interaction.py list

Cases (every wait bounded by a watchdog that prints "hang_at=<stage>" and exits 3):
  loader_worker_death  DataLoader worker killed: the SIGCHLD handler must turn it into a RuntimeError quickly
  torchrun_child       worker for the harness's torchrun SIGTERM case: GPU work until SIGTERM, then a clean exit
  autotune_subproc     max-autotune with TORCHINDUCTOR_AUTOTUNE_IN_SUBPROC=1 (GPU benchmarking in child processes)
  alloc_stream_reuse   producer/consumer streams with record_stream: freed blocks must not be reused early
  expandable_segments  PYTORCH_HIP_ALLOC_CONF=expandable_segments:True: growing, freeing, copying, exact results
  graph_capture        torch.cuda.CUDAGraph capture and replays, and torch.compile(mode="reduce-overhead")
  recompile_running    a new torch.compile shape (new code object) while another stream runs a long kernel
  event_timing         torch.cuda.Event.elapsed_time of a calibrated kernel
  device_fault         a GPU memory fault: a 256 MiB device buffer is freed (caching_allocator_delete + empty_cache)
                       and a tensor still viewing it is summed (amdgpu page fault, hipErrorIllegalAddress); the error
                       reaches Python and the process ends
  device_trap          an out-of-bounds index_select: the kernel's bounds check calls abort() (a GPU trap; PyTorch on
                       ROCm builds kernel asserts as abort(), no kernel-log line), hipErrorLaunchFailure
  memory_headroom      free device memory after start-up; allocating almost all of it succeeds
  stream_overlap       two streams with partial-GPU kernels: do they run at the same time?
  copy_overlap         a pinned H2D copy on a side stream during compute: does it overlap?
  stream_pool          8 pool streams with short kernels while a long kernel runs on another stream
Not listed (run by the harness on its own, without a profiler mode):
  cpu_profiler_left_running  torch.profiler with CPU activity only is started and never stopped; the process must exit 0

TORCH_INTERACTION_TPROF=1 runs the case body under torch.profiler (CPU + GPU activity); the profiler's stop is caught
and reported
(tprof_stop_raised=<type or ->), and for the fault cases the trace is exported to <outdir>/tprof.json
(tprof_trace=written|none|unreadable, tprof_trace_kernels=N). PROFILER_TEST_ATTACH_GATE=<file>: wait after GPU
start-up until
<file> exists (a profiler attaches meanwhile; attach_session.py).
Prints "CASE <case> ok=<1|0> key=value ..." (ok=1: the case's own result is right).
"""

import os
import signal
import sys
import tempfile
import threading
import time

CASE = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(tempfile.gettempdir(), "torch_interaction")
res = {}
_stage = {"s": "start"}


def stage(s):
    _stage["s"] = s


def report():
    res.setdefault("attach_thread", rpo_gate.attach_threads())
    print(f"CASE {CASE} " + " ".join(f"{k}={v}" for k, v in res.items()), flush=True)


def watchdog(seconds):
    def fire():
        try:
            res["hang_at"] = _stage["s"]
            res["ok"] = 0
            report()
        finally:
            os._exit(3)

    t = threading.Timer(seconds, fire)
    t.daemon = True
    t.start()
    return t


if CASE == "list":
    print(
        "loader_worker_death autotune_subproc alloc_stream_reuse expandable_segments graph_capture recompile_running "
        "event_timing device_fault device_trap memory_headroom stream_overlap copy_overlap stream_pool"
    )
    sys.exit(0)

os.makedirs(OUT, exist_ok=True)
import attach_gate as rpo_gate  # noqa: E402
import torch  # noqa: E402
from torch_common import spin_iters_for, spin_launch  # noqa: E402

DEV = "cuda"


# --- cases ---------------------------------------------------------------------------------------------------------


class KillAt(torch.utils.data.Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, i):
        if i == 20:
            os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(0.01)
        return torch.full((4,), float(i))


def case_loader_worker_death():
    torch.ones(1, device=DEV).sum().item()  # the parent uses the GPU first, as in training
    method = os.environ.get("TORCH_INTERACTION_LOADER_METHOD", "fork")
    dl = torch.utils.data.DataLoader(KillAt(), batch_size=1, num_workers=2, multiprocessing_context=method)
    stage("iterate")
    t0 = time.time()
    raised = ""
    try:
        for _ in dl:
            pass
    except RuntimeError as e:
        raised = "worker_exited" if "worker" in str(e).lower() else type(e).__name__
    res.update(
        method=method, raised=raised or "-", detect_s=f"{time.time() - t0:.1f}", ok=int(raised == "worker_exited")
    )


def case_torchrun_child():
    stop = {"sig": 0}

    def on_term(signum, frame):
        stop["sig"] = signum

    signal.signal(signal.SIGTERM, on_term)
    x = torch.randn(1024, 1024, device=DEV)
    open(os.path.join(OUT, f"ready_{os.environ.get('RANK', '0')}"), "w").close()
    t0 = time.time()
    while not stop["sig"] and time.time() - t0 < 120:
        x = (x @ x).tanh()
        torch.cuda.synchronize()
    res.update(got_signal=stop["sig"], ok=int(stop["sig"] == signal.SIGTERM))


def case_autotune_subproc():
    import torch._inductor.config as ic

    ic.max_autotune_gemm_backends = "TRITON,ATEN"
    a = torch.randn(512, 512, device=DEV)
    b = torch.randn(512, 512, device=DEV)
    f = torch.compile(lambda p, q: torch.relu(p @ q), mode="max-autotune-no-cudagraphs")
    stage("compile")
    t0 = time.time()
    y = f(a, b)
    torch.cuda.synchronize()
    ok = torch.allclose(y, torch.relu(a @ b), rtol=1e-2, atol=1e-2)
    import multiprocessing

    res.update(
        compile_s=f"{time.time() - t0:.1f}", children_alive=len(multiprocessing.active_children()), ok=int(bool(ok))
    )


def case_alloc_stream_reuse():
    n_iter = 200
    prod = torch.cuda.Stream()
    cons = torch.cuda.Stream()
    n = spin_iters_for(2, grid=1)
    wrong = 0
    outs = []
    for i in range(n_iter):
        with torch.cuda.stream(prod):
            x = torch.full((1 << 18,), float(i), device=DEV)
        cons.wait_stream(prod)
        with torch.cuda.stream(cons):
            spin_launch(n, grid=1, stream=cons)  # keeps the consumer busy so an early reuse would be visible
            outs.append(x.sum())
        x.record_stream(cons)
        del x
        with torch.cuda.stream(prod):
            torch.full((1 << 18,), -1.0, device=DEV)  # may take x's block only after the consumer is done with it
    torch.cuda.synchronize()
    for i, s in enumerate(outs):
        if float(s) != float(i) * (1 << 18):
            wrong += 1
    res.update(iterations=n_iter, wrong=wrong, ok=int(wrong == 0))


def case_expandable_segments():
    conf = os.environ.get("PYTORCH_HIP_ALLOC_CONF", "") + os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    keep, wrong = [], 0
    for i in range(1, 25):
        t = torch.full((i << 20,), float(i), device=DEV)  # i M floats, growing
        keep.append(t)
        if i % 4 == 0:
            keep.pop(0)
    h = torch.empty(24 << 20).pin_memory()
    for t in keep:
        h[: t.numel()].copy_(t, non_blocking=True)
        torch.cuda.synchronize()
        if not bool((h[: t.numel()] == float(t[0])).all()):
            wrong += 1
    res.update(conf=conf.replace(" ", "") or "-", wrong=wrong, ok=int(wrong == 0))


def case_graph_capture():
    a = torch.randn(256, 256, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            y = (a @ a).relu() + 1
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    stage("capture")
    with torch.cuda.graph(g):
        y = (a @ a).relu() + 1
    stage("replay")
    ref = (a @ a).relu() + 1
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    ok_graph = torch.allclose(y, ref)
    f = torch.compile(lambda p: (p @ p).relu() + 1, mode="reduce-overhead")
    stage("reduce_overhead")
    for _ in range(10):
        z = f(a)
    torch.cuda.synchronize()
    ok_compile = torch.allclose(z, ref, rtol=1e-3, atol=1e-3)
    res.update(graph=int(bool(ok_graph)), reduce_overhead=int(bool(ok_compile)), ok=int(bool(ok_graph and ok_compile)))


def case_recompile_running():
    side = torch.cuda.Stream()
    n = spin_iters_for(2000, grid=1)  # ~2 s on one workgroup
    f = torch.compile(lambda p: (p.sin() * 3).sum(dim=-1), dynamic=False)
    f(torch.randn(64, 64, device=DEV))
    torch.cuda.synchronize()

    def first_call(shape):
        x = torch.randn(*shape, device=DEV)
        torch.cuda.synchronize()
        t = time.perf_counter()
        f(x)
        torch.cuda.current_stream().synchronize()
        return time.perf_counter() - t

    stage("compile_idle")
    idle = first_call((96, 96))
    stage("compile_busy")
    spin_launch(n, grid=1, stream=side)
    t_busy0 = time.perf_counter()
    busy = first_call((128, 128))
    side_done_after = 0.0
    side.synchronize()
    side_done_after = time.perf_counter() - t_busy0
    res.update(
        compile_idle_ms=f"{idle * 1e3:.0f}",
        compile_busy_ms=f"{busy * 1e3:.0f}",
        side_kernel_ms=f"{side_done_after * 1e3:.0f}",
        ok=1,
    )


def case_event_timing():
    n = spin_iters_for(200, grid=8)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for _ in range(5):
        ev[0].record()
        spin_launch(n, grid=8)
        ev[1].record()
        t = time.perf_counter()
        torch.cuda.synchronize()
        times.append((ev[0].elapsed_time(ev[1]), (time.perf_counter() - t) * 1e3))
    ev_ms = sorted(x[0] for x in times)[2]
    res.update(event_ms=f"{ev_ms:.1f}", ok=int(ev_ms > 0))


FAULT_CASES = ("device_fault", "device_trap")
_mf = {}


def prepare_memory_fault():
    """A tensor viewing a 256 MiB device block it does not own (allocated before the profiler starts)."""
    n = 64 << 20
    ptr = torch.cuda.caching_allocator_alloc(n * 4)

    class _DeviceBuffer:
        pass

    buf = _DeviceBuffer()
    buf.__cuda_array_interface__ = {"shape": (n,), "typestr": "<f4", "data": (ptr, False), "version": 2}
    _mf.update(ptr=ptr, view=torch.as_tensor(buf, device=DEV).zero_())
    torch.cuda.synchronize()


def _fault(trigger):
    stage("fault")
    raised = ""
    try:
        if trigger == "memfault":
            torch.cuda.caching_allocator_delete(_mf["ptr"])
            torch.cuda.empty_cache()  # HIP unmaps the block; the view still points at it
            _mf["view"].sum().item()
        else:
            x = torch.randn(1000, device=DEV)
            torch.index_select(x, 0, torch.tensor([5, 10, 1 << 30], device=DEV)).sum().item()
        torch.cuda.synchronize()
    except Exception as e:
        raised = type(e).__name__
    res.update(trigger=trigger, raised=raised or "-", ok=int(bool(raised)))


def case_device_fault():
    _fault("memfault")


def case_device_trap():
    _fault("kernel_assert")


def case_cpu_profiler_left_running():
    torch.ones(4, device=DEV).sum().item()
    p = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
    p.__enter__()
    _mf["left_running"] = p  # never stopped: the process exits with the profiler running
    res.update(profiler_left_running=1, ok=1)


def case_memory_headroom():
    free, total = torch.cuda.mem_get_info()
    res.update(free_gib=f"{free / 2**30:.2f}", total_gib=f"{total / 2**30:.2f}")
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "is_integrated", 0):  # APU: device memory is system memory; do not fill it
        res.update(alloc="skipped_apu", ok=1)
        return
    stage("allocate")
    want = free - (4 << 30)
    try:
        t = torch.empty(want // 4, dtype=torch.float32, device=DEV)
        t[-1] = 1.0
        torch.cuda.synchronize()
        del t
        res.update(alloc="ok", ok=1)
    except torch.OutOfMemoryError:
        res.update(alloc="oom", ok=0)


def case_stream_overlap():
    n = spin_iters_for(100, grid=8)
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    spin_launch(1, grid=8, stream=a)  # first launch on each stream pays one-time setup
    spin_launch(1, grid=8, stream=b)
    torch.cuda.synchronize()
    t = time.perf_counter()
    spin_launch(n, grid=8, stream=a)
    torch.cuda.synchronize()
    one = time.perf_counter() - t
    t = time.perf_counter()
    spin_launch(n, grid=8, stream=a)
    spin_launch(n, grid=8, stream=b)
    torch.cuda.synchronize()
    two = time.perf_counter() - t
    res.update(one_ms=f"{one * 1e3:.0f}", two_ms=f"{two * 1e3:.0f}", concurrent=int(two < 1.5 * one), ok=1)


def case_copy_overlap():
    n = spin_iters_for(150, grid=64)
    h = torch.empty(256 << 20, dtype=torch.uint8).pin_memory()
    d = torch.empty(256 << 20, dtype=torch.uint8, device=DEV)
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(4):
        d.copy_(h, non_blocking=True)
    torch.cuda.synchronize()
    copy = time.perf_counter() - t
    t = time.perf_counter()
    spin_launch(n, grid=64)
    torch.cuda.synchronize()
    comp = time.perf_counter() - t
    t = time.perf_counter()
    spin_launch(n, grid=64)
    with torch.cuda.stream(side):
        for _ in range(4):
            d.copy_(h, non_blocking=True)
    torch.cuda.synchronize()
    both = time.perf_counter() - t
    overlap = (copy + comp - both) / min(copy, comp)
    res.update(
        copy_ms=f"{copy * 1e3:.0f}",
        compute_ms=f"{comp * 1e3:.0f}",
        both_ms=f"{both * 1e3:.0f}",
        overlap=f"{overlap:.2f}",
        ok=1,
    )


def case_stream_pool():
    n_long = spin_iters_for(1500, grid=1)
    n_short = spin_iters_for(5, grid=1)
    long_s = torch.cuda.Stream()
    pool = [torch.cuda.Stream() for _ in range(8)]
    for s in [long_s, *pool]:
        spin_launch(1, grid=1, stream=s)
    torch.cuda.synchronize()
    spin_launch(n_long, grid=1, stream=long_s)
    evs = []
    for s in pool:
        spin_launch(n_short, grid=1, stream=s)
        e = torch.cuda.Event()
        e.record(s)
        evs.append(e)
    end = torch.cuda.Event()
    end.record(long_s)
    early = 0
    t0 = time.time()
    while not end.query() and time.time() - t0 < 30:
        early = sum(1 for e in evs if e.query())
        time.sleep(0.005)
    torch.cuda.synchronize()
    res.update(short_streams_done_early=early, ok=1)


CASES = {
    "loader_worker_death": (case_loader_worker_death, 120),
    "torchrun_child": (case_torchrun_child, 150),
    "autotune_subproc": (case_autotune_subproc, 600),
    "alloc_stream_reuse": (case_alloc_stream_reuse, 120),
    "expandable_segments": (case_expandable_segments, 120),
    "graph_capture": (case_graph_capture, 300),
    "recompile_running": (case_recompile_running, 300),
    "event_timing": (case_event_timing, 120),
    "device_fault": (case_device_fault, 120),
    "device_trap": (case_device_trap, 120),
    "memory_headroom": (case_memory_headroom, 120),
    "stream_overlap": (case_stream_overlap, 120),
    "copy_overlap": (case_copy_overlap, 120),
    "stream_pool": (case_stream_pool, 120),
    "cpu_profiler_left_running": (case_cpu_profiler_left_running, 120),
}


def stop_profiler(prof):
    """Stop torch.profiler and report what a caller sees: whether the stop raised, GPU events, and for the fault cases
    whether a trace can still be written."""
    try:
        prof.__exit__(None, None, None)
        res["tprof_stop_raised"] = "-"
    except Exception as e:
        res["tprof_stop_raised"] = type(e).__name__
    try:
        res["tprof_gpu_events"] = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    except Exception as e:
        res["tprof_gpu_events"] = f"error:{type(e).__name__}"
    if CASE not in FAULT_CASES:
        return
    import json

    path = os.path.join(OUT, "tprof.json")
    try:
        prof.export_chrome_trace(path)
    except Exception as e:
        res["tprof_export_raised"] = type(e).__name__
    if not os.path.exists(path):  # export_chrome_trace without a result writes nothing
        res["tprof_trace"] = "none"
        return
    try:
        with open(path) as fh:
            ev = json.load(fh).get("traceEvents", [])
        res.update(tprof_trace="written", tprof_trace_kernels=sum(1 for e in ev if e.get("cat") == "kernel"))
    except ValueError:
        res["tprof_trace"] = "unreadable"


if __name__ == "__main__":
    fn, limit = CASES[CASE]
    if CASE != "torchrun_child":
        rpo_gate.attach_gate(lambda: torch.ones(1, device="cuda").sum().item())
    wd = watchdog(limit)
    if CASE == "device_fault":
        prepare_memory_fault()
    prof = None
    if os.environ.get("TORCH_INTERACTION_TPROF") == "1" and CASE not in ("torchrun_child", "cpu_profiler_left_running"):
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        )
        prof.__enter__()
    try:
        fn()
    finally:
        if prof is not None:
            stage("profiler_stop")
            stop_profiler(prof)
    stage("exit")
    report()
    if CASE != "torchrun_child":
        wd.cancel()
        rpo_gate.detach_gate()
    sys.exit(0 if res.get("ok") else 1)

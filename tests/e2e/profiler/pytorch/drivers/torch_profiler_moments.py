# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler started and stopped at chosen moments of a PyTorch workload (or a live attach at the same moment).

  torch_profiler_moments.py <case> <outdir>
  torch_profiler_moments.py list

Each case calls moment_begin() and moment_end() at a defined point of its work. TORCH_MOMENTS_MODE selects what they do:
  none    nothing (reference)
  tprof   torch.profiler (CPU + GPU) starts at moment_begin and stops at moment_end; trace <outdir>/tprof_<n>.json
  attach  moment_begin waits on PROFILER_TEST_ATTACH_GATE while the harness attaches rocprofv3, moment_end while it
  detaches
          (attach_session.py)

Cases:
  compile_running     the profiler starts while another thread runs a first torch.compile call (Inductor compiling)
  graph_capture       the profiler starts while a torch.cuda.graph capture is open; capture ends, graph replayed 10x
  collective          rank 0 starts the profiler with a 256 MiB all_reduce in flight (torchrun, 2 ranks)
  dataloader          the profiler starts and stops while 2 fork DataLoader workers feed a GPU loop
  kernel_in_flight    the profiler stops while a ~2 s kernel is still running (no synchronize before stop)
  other_thread        the main thread starts and stops the profiler 20 times while another thread launches kernels
                      (c.add_(1))
  other_thread_atomic the same with c.index_add_(0, idx, one) (an atomicAdd kernel)
  toggle_replay       GPU collection switched off and on (toggle_collection_dynamic) during graph replays

Prints "CASE <case> ok=<1|0> key=value ..." (rank 0 only for collective).
"""

import faulthandler
import os
import sys
import tempfile
import threading
import time

CASE = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(tempfile.gettempdir(), "torch_moments")
MODE = os.environ.get("TORCH_MOMENTS_MODE", "none")
RANK = int(os.environ.get("RANK", "0"))
res = {"mode": MODE}
_state = {"prof": None, "n": 0, "stop_s": []}

if CASE == "list":
    print(
        "compile_running graph_capture collective dataloader kernel_in_flight other_thread other_thread_atomic "
        "toggle_replay"
    )
    sys.exit(0)

os.makedirs(OUT, exist_ok=True)
import attach_gate as rpo_gate  # noqa: E402
import torch  # noqa: E402
from torch_common import spin_ms  # noqa: E402

DEV = "cuda"


def moment_begin():
    if RANK != 0:
        return
    if MODE == "tprof":
        p = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        )
        p.start()
        _state["prof"] = p
    elif MODE == "attach":
        rpo_gate.attach_gate()


def moment_end():
    if RANK == 0 and MODE == "attach" and os.environ.get("PROFILER_TEST_ATTACH_GATE"):
        _state["stop_s"].append(rpo_gate.detach_gate())
        return
    if RANK != 0 or MODE != "tprof" or _state["prof"] is None:
        return
    t = time.perf_counter()
    _state["prof"].stop()
    _state["stop_s"].append(round(time.perf_counter() - t, 3))
    _state["prof"].export_chrome_trace(os.path.join(OUT, f"tprof_{_state['n']}.json"))
    _state["n"] += 1
    _state["prof"] = None


def f_fused(a, b):
    return torch.nn.functional.gelu(a @ b).sum(dim=-1) * 2.0 + a.cos().sum(dim=-1)


def case_compile_running():
    a = torch.randn(512, 512, device=DEV)
    b = torch.randn(512, 512, device=DEV)
    cf = torch.compile(f_fused)
    out = {}
    errors = []

    def compile_first():
        try:
            out["y"] = cf(a, b)
            torch.cuda.synchronize()
        except Exception as e:
            errors.append(f"compile_thread:{type(e).__name__}")

    th = threading.Thread(target=compile_first)
    th.start()
    time.sleep(0.5)
    res["compiling_at_moment"] = int(th.is_alive())
    moment_begin()
    th.join()
    for _ in range(20):
        out["y"] = cf(a, b)
    torch.cuda.synchronize()
    moment_end()
    res["ok"] = int(bool(torch.allclose(out["y"], f_fused(a, b), rtol=1e-2, atol=1e-1)) and not errors)
    res.update(expect_calls=20, errors=len(errors), first_error=errors[0] if errors else "none")


def case_graph_capture():
    a = torch.randn(256, 256, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            (a @ a).relu()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    captured = 0
    try:
        with torch.cuda.graph(g):
            y = (a @ a).relu() + 1
            moment_begin()  # inside the open capture
            y = y * 2
        captured = 1
    except Exception as e:
        res["capture_error"] = type(e).__name__
        if MODE == "tprof" and _state["prof"] is None:
            moment_begin()  # so the window still closes and the trace is written
    ref = ((a @ a).relu() + 1) * 2
    ok = False
    if captured:
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        ok = torch.allclose(y, ref, rtol=1e-3, atol=1e-3)
    moment_end()
    res.update(captured=captured, ok=int(bool(ok)), expect_replays=10)


def case_collective():
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl")
    ws = dist.get_world_size()
    big = torch.ones(64 << 20, device=DEV)
    small = torch.ones(1 << 20, device=DEV)
    dist.all_reduce(small)
    torch.cuda.synchronize()
    work = dist.all_reduce(big, async_op=True)
    moment_begin()  # with the large all_reduce in flight
    work.wait()
    for _ in range(10):
        small.fill_(1.0)
        dist.all_reduce(small)
    torch.cuda.synchronize()
    moment_end()
    ok = bool((big == ws).all()) and bool((small == ws).all())
    dist.destroy_process_group()
    res.update(world_size=ws, ok=int(ok), expect_collectives=11)


class Data(torch.utils.data.Dataset):
    def __len__(self):
        return 50

    def __getitem__(self, i):
        time.sleep(0.01)
        return torch.full((1024,), float(i))


def case_dataloader():
    torch.ones(1, device=DEV).sum().item()
    dl = torch.utils.data.DataLoader(Data(), batch_size=1, num_workers=2, multiprocessing_context="fork")
    total, seen = 0.0, 0
    for i, x in enumerate(dl):
        if i == 10:
            moment_begin()
        if i == 40:
            moment_end()
        total += float((x.to(DEV) * 2).sum())
        seen += 1
    res.update(batches=seen, ok=int(seen == 50 and total == 2 * 1024 * sum(range(50))))


def case_kernel_in_flight():
    spin_ms(1)
    torch.cuda.synchronize()
    moment_begin()
    t = time.perf_counter()
    buf = spin_ms(2000)
    moment_end()  # the ~2 s kernel is still running
    res["stop_returned_ms"] = round((time.perf_counter() - t) * 1e3)
    torch.cuda.synchronize()
    res.update(kernel_ms=round((time.perf_counter() - t) * 1e3), ok=int(bool((buf[:1] == 2.0).all())))


def case_other_thread(op="add"):
    # a launch counts only when the op returned (PyTorch raises on a failed launch); any exception is an error,
    # not a loss
    c = torch.zeros(1, device=DEV)
    idx = torch.zeros(1, dtype=torch.long, device=DEV)
    one = torch.ones(1, device=DEV)
    stop = {"v": False}
    launched = {"n": 0}
    errors = []
    res["op"] = op

    def launcher():
        try:
            while not stop["v"]:
                if op == "atomic":
                    c.index_add_(0, idx, one)
                else:
                    c.add_(1)
                launched["n"] += 1
                if launched["n"] % 100 == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
        except Exception as e:
            errors.append(f"launcher:{type(e).__name__}")

    th = threading.Thread(target=launcher)
    th.start()
    for _ in range(20):
        try:
            moment_begin()
            time.sleep(0.1)
            moment_end()
        except Exception as e:
            errors.append(f"profiler:{type(e).__name__}")
        time.sleep(0.05)
    stop["v"] = True
    th.join()
    counted = int(c.item())
    res.update(
        launches=launched["n"],
        counted=counted,
        ok=int(counted == launched["n"] and not errors),
        expect_traces=20,
        errors=len(errors),
        first_error=errors[0] if errors else "none",
    )


def case_toggle_replay():
    a = torch.randn(256, 256, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        (a @ a).relu()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = (a @ a).relu() + 1
    moment_begin()
    p = _state["prof"]
    for i in range(100):
        if p is not None and i == 30:
            p.toggle_collection_dynamic(False, [torch.profiler.ProfilerActivity.CUDA])
        if p is not None and i == 60:
            p.toggle_collection_dynamic(True, [torch.profiler.ProfilerActivity.CUDA])
        g.replay()
        torch.cuda.synchronize()
    moment_end()
    ok = torch.allclose(y, (a @ a).relu() + 1, rtol=1e-3, atol=1e-3)
    res.update(ok=int(bool(ok)), replays=100, collected_replays=70)


CASES = {
    "compile_running": case_compile_running,
    "graph_capture": case_graph_capture,
    "collective": case_collective,
    "dataloader": case_dataloader,
    "kernel_in_flight": case_kernel_in_flight,
    "other_thread": case_other_thread,
    "other_thread_atomic": lambda: case_other_thread("atomic"),
    "toggle_replay": case_toggle_replay,
}

if __name__ == "__main__":

    def watchdog():
        time.sleep(300)
        faulthandler.dump_traceback(all_threads=True)  # where each thread waits
        print(f"CASE {CASE} ok=0 hang=1", flush=True)
        os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()
    t0 = time.time()
    CASES[CASE]()
    res["wall_s"] = round(time.time() - t0, 2)
    res["traces"] = _state["n"]
    if _state["stop_s"]:
        res["max_stop_s"] = max(_state["stop_s"])
    res["attach_thread"] = rpo_gate.attach_threads()
    if RANK == 0:
        print(f"CASE {CASE} " + " ".join(f"{k}={v}" for k, v in res.items()), flush=True)
    sys.exit(0 if res.get("ok") else 1)

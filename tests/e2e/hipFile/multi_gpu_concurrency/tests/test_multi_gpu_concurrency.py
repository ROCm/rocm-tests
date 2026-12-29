# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipFile Multi-GPU, Multi-Process, and Concurrency (HF-MC-01 .. HF-MC-08).

With --hf-allow-destructive and --hf-nvme-devices, every claimed NVMe namespace gets one XFS
filesystem with one pattern file and is paired with its own GPU, the closest one by PCIe
topology (same switch, then same root complex, then same NUMA node). Without them, files on the
scratch filesystem stand in for the drives and those runs are marked emulated. With them, a
missing passwordless sudo or a safety gate that refuses every namespace fails the drive tests.

HF-MC-01 reads every drive into its GPU, one pair at a time and then 2, 4 and all pairs at once,
and compares the aggregate, measured while every process was reading, with the sum of the
single-pair rates. HF-MC-02 moves data between a
buffer on one GPU and a file while another GPU is the active device, through the sync, batch and
async APIs, and checks the per-GPU (Level 3) statistics. HF-MC-03 reads one drive into GPUs at
different PCIe distances. HF-MC-04 and HF-MC-05 use the native load generator (hftest.bench) for
IOPS, latency and memory per process; HF-MC-04 also compares XFS on the raw namespace with XFS
on an LVM linear volume. HF-MC-06 lowers RLIMIT_NOFILE, HF-MC-07 runs 16 threads on one
registered file and HF-MC-08 opens and closes the driver from many threads at once.

GPU reads are verified on the GPU and writes by reading the file back on the host, except in the
IOPS, memory and reference-count runs (HF-MC-04, HF-MC-05, HF-MC-08), which count failed requests
only.

Regressions (test fails):

- wrong data, a transfer that should succeed failing, a crash or a hang;
- HF-MC-01: parallel pairs reaching less than 75 % of the sum of their single-pair rates;
- HF-MC-02: I/O failing because the active device is not the buffer's GPU, the caller's active
  device not restored, or Level 3 statistics not attributed to the GPU (UUID) holding the buffer;
- HF-MC-04: fewer than 80 % of the IOPS of O_DIRECT pread on the same file with 16 or more
  threads, at 64 KiB and above, or below 64 KiB on LVM where the same load on XFS on the raw
  namespace stays within 80 %;
- HF-MC-05: threads of one process not sharing the runtime (an extra reader thread adding more
  than a quarter of what a whole reader process adds), or hipFile adding more than 100 MiB to a
  process on top of the HIP runtime;
- HF-MC-06: an error other than hipFileGetNewFDFailed when descriptors run out, more than one
  hipFile descriptor per registered file, a leaked descriptor, or no recovery once descriptors
  are free again;
- HF-MC-07: a failed request, or requests not taking the path that the mode selects;
- HF-MC-08: hipFileUseCount disagreeing with the successful opens and closes (more or fewer
  concurrent hipFileDriverClose calls succeeding than references existed), state torn down while
  a reference remains, or a step that contradicts hipfile.h.

Below 64 KiB with 16 or more threads, fewer IOPS than pread is the documented known issue (lock
contention); on LVM only when the raw namespace shows it too, and without a raw-namespace run the
gap is reported as not judged. Topology effects, the HIP runtime's footprint and gaps between
the Multi-GPU, Multi-Process and Concurrency spec and the documentation are findings.

Ported from:   private source withheld
Upstream ref:  private source withheld; approval recorded
Ported on:     2026-12-21
OSS license:   not applicable (no third-party code is included or fetched)

Validates:
    1. Data stays correct when several GPUs, processes and threads use hipFile at once, and
       parallel GPU/drive pairs scale with their count.
    2. A buffer on another GPU than the active device works through the sync, batch and async
       APIs, the caller's device is restored, and the Level 3 statistics count the I/O against
       the buffer's GPU.
    3. Small-request IOPS stay in line with O_DIRECT pread where the documentation promises it,
       and a process's memory use and its threads' share stay within the documented figures.
    4. Running out of file descriptors fails with hipFileGetNewFDFailed and recovers, and the
       driver reference count stays consistent under concurrent opens and closes.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hipFile/:
    hw.gpu, layer.runtime, ci.weekly, e2e.stack, os.linux

Explicit markers:
    runtime.fast on every test
    gpu_state.mutating on HF-MC-03, which always wipes a claimed NVMe namespace; HF-MC-01, 04 and
    07 wipe namespaces only with --hf-allow-destructive and --hf-nvme-devices, and otherwise run
    on files in the scratch directory
"""

import contextlib
import json
import os
import statistics
import time

import pytest

try:
    from hftest import bench, envprobe, hipfile as hf, pattern, runner, storage
    from hftest.plugin import sudo_ok
except (ImportError, OSError, RuntimeError, AttributeError) as exc:
    _HARNESS_ERROR = f"hipFile harness unavailable on this host: {exc}"
else:
    _HARNESS_ERROR = ""

pytestmark = [pytest.mark.skipif(bool(_HARNESS_ERROR), reason=_HARNESS_ERROR)]

KiB, MiB, GiB = 1 << 10, 1 << 20, 1 << 30
CHUNK = 16 * MiB
EMU_BYTES = 1 * GiB
LVM_FILE = 4 * GiB
RELATIONS = ("same-switch", "same-root-complex", "same-numa", "cross-numa", "unknown")
SCALING_MIN = 0.75
IOPS_MIN = 0.8
HIPFILE_RSS_MAX = 100 * MiB
DOC_RSS = 200 * MiB
SIZES = (4 * KiB, 16 * KiB, 64 * KiB, 1 * MiB)
THREADS = (1, 16, 64)
EMULATED = (
    "no NVMe namespace was claimed (--hf-allow-destructive with --hf-nvme-devices): files on the "
    "scratch filesystem stand in for the drives"
)
SMALL_IO_DOC = (
    "the hipFile known-issues page limits the lock contention to 'I/O sizes < 64KiB and "
    "process/thread counts >= 16' and says that with I/O sizes >= 64KiB the IOPS 'are in line "
    "with expectations'"
)
LVM_DOC = (
    "the hipFile limitations page: 'LVM (Logical Volume Manager) volumes are supported for the "
    "fastpath when their underlying physical volumes are all local NVMe devices'"
)
STATS_DOC = (
    "the ais-stats reference: 'Data is provided per GPU and per backend' and 'Only GPUs that "
    "performed I/O operations appear in the report'"
)
FD_DOC = (
    "the hipFile limitations page: hipFileHandleRegister() 'opens a second file descriptor for "
    "each registered file', and calls that need a new descriptor 'return hipFileGetNewFDFailed'"
)
MEMORY_DOC = (
    "the hipFile known-issues page shows each fio job process of the hipFile engine at ~200 MiB "
    "resident (psync engine: ~18 MiB) and says threads share the HIP runtime"
)
CLOSE_DOC = (
    "hipfile.h: 'Each call to hipFileDriverClose() decrements the library's reference count', "
    "and with no reference the call returns hipFileDriverNotInitialized"
)
ASYNC_FIX = (
    "hipFile 0.5.0 changed only the synchronous fallback path to 'set the active HIP device to "
    "the buffer's GPU before hipMemcpy', fixing 'copies that could run against the wrong device "
    "context'"
)


# --------------------------------------------------------------------------- helpers


def _note(name, data):
    path = os.path.join(runner.log_dir(), f"{name}-{time.monotonic_ns()}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1, default=str)
    return path


def _run(worker, params, mode="auto", timeout=900, gpu=None):
    """Run a worker; it must finish cleanly (per-request errors are in the results)."""
    res = runner.run(worker, params, mode=mode, gpu=gpu, timeout=timeout, expect_ok=False)
    if not res.get("ok") or res.get("returncode"):
        raise runner.WorkerError(
            f"{worker} {params.get('op', '')} [{mode}] did not finish cleanly (exit "
            f"{res.get('returncode')}): {res.get('error')}\n{res.get('traceback', '')}\n" + runner.tail(res["log"])
        )
    return res


def _ret(ret):
    if ret is None or ret >= 0:
        return str(ret)
    return "-1 (errno)" if ret == -1 else f"{ret} ({hf.err_name(-ret)})"


def _err(e):
    if not e:
        return "no error"
    if e.get("name"):
        return f"{e['name']} at offset {e.get('offset')}"
    return f"ret {e.get('ret')} errno {e.get('errno')} at offset {e.get('offset')}"


def _uuid(h):
    """HIP device UUIDs are 16 ASCII characters; Level 3 and hipDeviceGetUuid give them as hex."""
    with contextlib.suppress(TypeError, ValueError, UnicodeDecodeError):
        s = bytes.fromhex(h).decode("ascii")
        if s.isprintable():
            return s
    return h


def _mib(nbytes):
    return nbytes / MiB


def _size(n):
    return f"{n >> 20} MiB" if n >= MiB else f"{n >> 10} KiB"


def _rm(*paths):
    for p in paths:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(p)


def _fill(vols):
    """Write each volume's pattern file through hipFile (one process per volume, in parallel)."""
    jobs = [
        dict(
            worker="hfio",
            params={
                "device": 0,
                "ops": [
                    {
                        "op": "write",
                        "path": v["path"],
                        "size": v["size"],
                        "chunk": 64 * MiB,
                        "seed": v["seed"],
                        "create": True,
                    }
                ],
            },
            mode="auto",
            gpu=v["gpu"],
        )
        for v in vols
    ]
    results, errors = runner.run_parallel(jobs, timeout=3600)
    for v, r in zip(vols, results, strict=True):
        op = (r.get("ops") or [{}])[0]
        if errors or op.get("error") or op.get("bytes") != v["size"]:
            raise runner.WorkerError(f"writing {v['path']} failed: {op.get('error') or r.get('error') or errors[:1]}")


# --------------------------------------------------------------------------- topology / drives


@pytest.fixture(scope="module")
def topo():
    """HIP ordinal -> PCI address, UUID, NUMA node and PCI path of every visible GPU."""
    res = _run("mc_api", {"op": "topology"}, timeout=300)
    sysfs = {g["bdf"]: g for g in envprobe.gpus()}
    out = {}
    for g in res["gpus"]:
        s = sysfs.get(g["bdf"], {})
        out[g["ordinal"]] = dict(g, numa=s.get("numa"), pci_path=s.get("pci_path") or [])
    _note("topology", out)
    return out


def _controller(name):
    """The NVMe controller that owns namespace `name`."""
    return next((c for c in envprobe.nvme_controllers() if name in c["namespaces"]), {})


def _relation(topo, gpu, drive):
    return envprobe.topology_relation(topo[gpu], _controller(drive))


def _pair(topo, drives, gpus):
    """One distinct GPU per drive, the closest first; drives left without a GPU are omitted."""
    free, out = list(gpus), {}
    for rank in RELATIONS:
        for d in drives:
            if d in out:
                continue
            g = next((g for g in free if _relation(topo, g, d) == rank), None)
            if g is not None:
                out[d] = (g, rank)
                free.remove(g)
    return out


def _scratch_kind(path):
    """'lvm' when the filesystem holding `path` sits on an LVM volume, else 'raw'."""
    for name in storage.backing(path):
        with contextlib.suppress(OSError), open(f"/sys/block/{name}/dm/uuid") as f:
            if f.read().startswith("LVM-"):
                return "lvm"
    return "raw"


class Drives:
    """The claimed namespaces, each paired with its own GPU; holds one layout at a time."""

    def __init__(self, pool, pairs, file_bytes):
        self.pairs, self.file_bytes = pairs, file_bytes
        self.names = [d for d in pool.devices if d in pairs]
        self.layout, self.stack, self.volumes, self.errors = None, None, [], []

    def build(self, layout, n=None, file_bytes=None):
        """One filesystem and one pattern file per namespace: XFS on the namespace ('xfs') or
        XFS on an LVM linear volume on it ('lvm')."""
        if (
            self.layout == layout
            and len(self.volumes) >= (n or len(self.names))
            and self.volumes[0]["size"] == (file_bytes or self.file_bytes)
        ):
            return self.volumes[:n] if n else list(self.volumes)
        self.close()
        names = self.names[:n] if n else self.names
        self.stack = storage.Stack(tag=f"mc{layout}")
        self.layout = layout
        vols = []
        for i, name in enumerate(names):
            dev = f"/dev/{name}"
            storage.sudo(["wipefs", "--all", "--force", dev], check=False)
            if layout == "lvm":
                dev = self.stack.lv(self.stack.vg([dev]), size="64G")
            self.stack.mkfs(dev, "xfs")
            root = self.stack.mount(dev, fstype="xfs")
            gpu, rel = self.pairs[name]
            vols.append(
                {
                    "id": f"{name}_gpu{gpu}",
                    "drive": name,
                    "serial": storage.serial_of(name),
                    "gpu": gpu,
                    "relation": rel,
                    "layout": f"XFS on {'an LVM linear volume on ' if layout == 'lvm' else ''}" f"{name}",
                    "lvm": layout == "lvm",
                    "path": os.path.join(root, "data.bin"),
                    "size": file_bytes or self.file_bytes,
                    "seed": 600 + i,
                }
            )
        _fill(vols)
        self.volumes = vols
        return list(vols)

    def close(self):
        if self.stack is not None:
            errors = self.stack.teardown()
            _note(f"stack-{self.layout}", {"commands": self.stack.log, "teardown_errors": errors})
            self.errors += errors
        self.layout, self.stack, self.volumes = None, None, []


@pytest.fixture(scope="module")
def drives(cfg, request, topo, env_info):
    """The claimed namespaces paired with GPUs, or None (emulation) without destructive mode.

    Destructive mode that cannot claim anything fails instead of quietly emulating: the run
    was asked to test real drives."""
    if not request.config.getoption("--hf-allow-destructive") or not cfg.nvme_devices:
        yield None
        return
    if not sudo_ok():
        pytest.fail("--hf-allow-destructive needs passwordless sudo; no drive was touched")
    pool = storage.Pool(cfg.nvme_devices)
    d = None
    try:
        claimed = pool.claim(want=cfg.opt("--hf-mc-drives"))
        pairs = _pair(topo, claimed, list(range(env_info["gpus_used"])))
        _note(
            "pool-claim",
            {
                "claimed": claimed,
                "identities": {n: storage.ns_identity(n) for n in claimed},
                "refused": pool.refused,
                "pairs": {d: {"gpu": g, "relation": r} for d, (g, r) in pairs.items()},
            },
        )
        d = Drives(pool, pairs, cfg.opt("--hf-mc-file-gib") * GiB)
        if not d.names:
            pytest.fail(
                f"--hf-allow-destructive: no NVMe namespace was claimed and paired with a GPU "
                f"(claimed {claimed or 'none'}; refused: "
                f"{str(pool.refused)[:500] if pool.refused else 'none'})"
            )
        yield d
    finally:
        try:
            if d is not None:
                d.close()
        finally:
            _note("pool-release", pool.release())
    if d.errors:
        pytest.fail(f"block stack teardown failed: {d.errors}")


@pytest.fixture
def volumes(drives, scratch, gpus, rec):
    """volumes(layout, n=None, file_bytes=None): one dict per GPU/drive pair (path, size, seed,
    gpu, relation, layout); files on the scratch filesystem when no namespace was claimed."""

    def get(layout="xfs", n=None, file_bytes=None):
        if drives is not None:
            vols = drives.build(layout, n, file_bytes)
        else:
            vols = _scratch_volumes(scratch, gpus, layout, n, file_bytes)
            rec.emulated(EMULATED)
        rec.info(
            "volumes",
            [{k: v[k] for k in ("id", "drive", "serial", "gpu", "relation", "layout")} for v in vols],
        )
        return vols

    return get


def _scratch_volumes(scratch, gpus, layout, n, file_bytes):
    kind = _scratch_kind(scratch)
    if layout == "lvm" and kind != "lvm":
        pytest.skip("no claimed NVMe namespace for an LVM volume, and scratch is not on LVM")
    fs = (envprobe.mount_of(scratch) or {}).get("fstype")
    vols = []
    for i in range(n or min(4, len(gpus))):
        g = gpus[i % len(gpus)]
        vols.append(
            {
                "id": f"scratch{i}_gpu{g}",
                "drive": "scratch",
                "serial": None,
                "gpu": g,
                "relation": "n/a",
                "layout": f"{fs} on the scratch filesystem ({kind})",
                "lvm": kind == "lvm",
                "path": os.path.join(scratch, f"vol{i}.bin"),
                "size": min(file_bytes or EMU_BYTES, EMU_BYTES),
                "seed": 600 + i,
            }
        )
    _fill(vols)
    return vols


# --------------------------------------------------------------------------- streaming readers


def _streams(rec, vols, scratch, mode="fastpath_strict", rounds=2, barrier=False):
    """Read every volume's file into its GPU (mc_stream: 4 threads x 16 MiB), one process per
    volume; round 0 is verified on the GPU, the timed rounds are not. Returns the results of
    the processes that finished, each with its median timed GB/s."""
    prefix = os.path.join(scratch, f"barrier-{time.monotonic_ns()}") if barrier else None
    jobs = [
        dict(
            worker="mc_stream",
            params={
                "device": 0,
                "path": v["path"],
                "size": v["size"],
                "chunk": CHUNK,
                "threads": 4,
                "rounds": rounds,
                "seed": v["seed"],
                "barrier": prefix,
                "parties": len(vols),
            },
            mode=mode,
            gpu=v["gpu"],
        )
        for v in vols
    ]
    results, _errors = runner.run_parallel(jobs, timeout=1800)
    out = []
    for v, r in zip(vols, results, strict=True):
        label = f"{v['drive']} into GPU {v['gpu']} ({v['relation']}, {mode})"
        if not r.get("ok") or r.get("returncode"):
            rec.regression(f"{label}: the reader did not finish: {r.get('error')}")
            continue
        r0 = r["rounds"][0]
        if r0["failed"] or r0["mismatches"]:
            rec.regression(
                f"{label}: {r0['failed']} of {r['requests']} requests failed "
                f"({_err(r0['first_error'])}) and {r0['mismatches']} bytes were wrong "
                f"(first at {r0['first_bad']})"
            )
        failed = [x["failed"] for x in r["rounds"][1:] if x["failed"]]
        if failed:
            rec.regression(f"{label}: failed requests in the timed rounds: {failed}")
        r["gbps"] = statistics.median(x["gbps"] for x in r["rounds"][1:])
        r["volume"] = v
        out.append(r)
    return out


def _together(results):
    """Aggregate GB/s while every process was reading: per timed round, the bytes all processes
    completed between the last start and the first end, over that interval; the median over the
    rounds, or None when the processes never read at the same time. (The total over the whole
    span would count drives of different speeds as poor scaling: the fast ones finish early.)"""
    rates = []
    for k in range(1, len(results[0]["rounds"])):
        rs = [r["rounds"][k] for r in results]
        t0, t1 = max(x["start"] for x in rs), min(x["end"] for x in rs)
        if t1 > t0:
            moved = sum(n for x in rs for t, n in x["done"] if t0 < t <= t1)
            rates.append(moved / (t1 - t0) / 1e9)
    return statistics.median(rates) if rates else None


# --------------------------------------------------------------------------- HF-MC-01


@pytest.mark.scenario("HF-MC-01")
@pytest.mark.runtime.fast
@pytest.mark.p1
@pytest.mark.needs_fastpath
def test_one_drive_per_gpu(rec, volumes, drives, scratch):
    vols = volumes("xfs")
    if len(vols) < 2:
        pytest.skip(f"needs two GPU/drive pairs, have {len(vols)}")
    single = {}
    for v in vols:
        for r in _streams(rec, [v], scratch):
            single[v["id"]] = r["gbps"]
            rec.kpi(f"mc01_single_{v['id']}_gbps", round(r["gbps"], 3), "GB/s", better="higher")
    rows = [{"pairs": 1, "gbps": {k: round(x, 3) for k, x in single.items()}}]
    for n in sorted({n for n in (2, 4, len(vols)) if 2 <= n <= len(vols)}):
        group = vols[:n]
        rs = _streams(rec, group, scratch, barrier=True)
        if len(rs) != n or any(v["id"] not in single for v in group):
            continue
        agg = _together(rs)
        label = f"{n} GPU/drive pairs reading in parallel"
        if agg is None:
            rec.finding(f"{label}: the processes never read at the same time, so not judged")
            continue
        expect = sum(single[v["id"]] for v in group)
        eff = agg / expect
        rows.append(
            {
                "pairs": n,
                "volumes": [v["id"] for v in group],
                "gbps": round(agg, 3),
                "sum_of_singles": round(expect, 3),
                "efficiency": round(eff, 3),
                "per_process_gbps": [round(r["gbps"], 3) for r in rs],
            }
        )
        rec.kpi(f"mc01_{n}_pairs_gbps", round(agg, 3), "GB/s", better="higher")
        rec.kpi(f"mc01_{n}_pairs_efficiency", round(eff, 3), better="higher")
        if eff < SCALING_MIN:
            text = (
                f"{label}: {agg:.2f} GB/s in total, {eff:.0%} of the sum of their single-pair "
                f"rates ({expect:.2f} GB/s); the Multi-GPU, Multi-Process and Concurrency spec "
                "expects the aggregate to scale with the GPU/drive count"
            )
            if drives is None:
                rec.finding(text + " (emulated: every file is on the one scratch filesystem)")
            else:
                rec.regression(text)
    rec.info("scaling", rows)
    if single and len(rows) > 1:
        rec.finding(
            "Aggregate read bandwidth (4 threads x 16 MiB per GPU): "
            + "; ".join(
                f"{r['pairs']} pairs {r['gbps']:.2f} GB/s ({r['efficiency']:.0%} of the singles)" for r in rows[1:]
            )
            + f"; single pairs {min(single.values()):.2f}-{max(single.values()):.2f} GB/s"
        )


# --------------------------------------------------------------------------- HF-MC-02


@pytest.mark.scenario("HF-MC-02")
@pytest.mark.runtime.fast
@pytest.mark.p2
@pytest.mark.multi_gpu(2)
@pytest.mark.parametrize("mode", ["fastpath_strict", "compat"])
def test_buffer_on_other_gpu(rec, scratch, topo, gpus, fastpath, mode):  # noqa: C901
    if mode == "fastpath_strict" and not fastpath:
        pytest.skip("strict mode needs a fastpath-capable scratch directory")
    size = 4 * MiB
    cases = [
        ("active device 0, buffer on GPU 1", None, 0),
        ("active device 1, buffer on GPU 1", None, 1),
    ]
    if len(gpus) > 2:
        remap = f"{gpus[-1]},1"
        cases.append(
            (
                f"HIP_VISIBLE_DEVICES={remap}: active device 0 (GPU {gpus[-1]}), buffer on " "device 1 (GPU 1)",
                remap,
                0,
            )
        )
    rows, data_bad, misattributed, unrestored, uncounted = [], [], [], [], []
    for label, visible, active in cases:
        r = _run(
            "mc_api",
            {
                "op": "attribution",
                "path": os.path.join(scratch, "attr.bin"),
                "size": size,
                "buffer_gpu": 1,
                "active": active,
                "seed": 31,
            },
            mode=mode,
            gpu=visible,
        )
        want = topo[1]["uuid"]
        if r["uuids"].get("1") != want:
            rec.regression(
                f"{label}: HIP reports UUID {_uuid(r['uuids'].get('1'))} for device 1, not GPU " f"1's {_uuid(want)}"
            )
        for a in r["apis"]:
            tag = f"{label}, {a['api']}"
            slots = {int(k): x for k, x in a["delta"].items()}
            rows.append(
                {
                    "case": tag,
                    "wrote": a["wrote"],
                    "read": a["read"],
                    "read_syscalls": a["read_syscalls"],
                    "gpu_mismatches": a["gpu_mismatches"],
                    "file_mismatches": a["file_mismatches"],
                    "active_after_write": a["active_after_write"],
                    "active_after_read": a["active_after_read"],
                    "stats": {
                        k: {
                            "reads": x["n_total_reads"],
                            "writes": x["n_total_writes"],
                            "uuid": _uuid(x["uuid"]),
                        }
                        for k, x in slots.items()
                    },
                }
            )
            if a["wrote"] != size or a["read"] != size or a["gpu_mismatches"] or a["file_mismatches"]:
                text = (
                    f"{tag}: write returned {_ret(a['wrote'])}, read {_ret(a['read'])}; "
                    f"{a['gpu_mismatches']} wrong bytes in GPU memory, {a['file_mismatches']} in "
                    "the file"
                )
                if a["gpu_mismatches"] or a["file_mismatches"]:
                    text += (
                        f" (first at offset {a['gpu_first_bad']} in GPU memory, " f"{a['file_first_bad']} in the file)"
                    )
                n = a["read_syscalls"]
                if a["read"] < 0 and n:
                    text += (
                        f"; the failed read still read from the file ({n} read system "
                        f"call{'s' if n != 1 else ''} during the request, as many as a successful "
                        "fallback read makes)"
                    )
                data_bad.append(text)
            for call in ("write", "read"):
                got = a[f"active_after_{call}"]
                if got != active:
                    unrestored.append(f"{tag}: device {got} instead of {active} after the {call}")
            if a["api"] == "async" and not slots:
                uncounted.append(tag)
                continue
            ok = (
                list(slots) == [1]
                and slots[1]["uuid"] == want
                and slots[1]["n_total_reads"] >= 1
                and slots[1]["n_total_writes"] >= 1
            )
            if not ok:
                where = "; ".join(
                    f"device {k} (UUID {_uuid(x['uuid'])}) {x['n_total_reads']} reads / "
                    f"{x['n_total_writes']} writes"
                    for k, x in sorted(slots.items())
                )
                misattributed.append(f"{tag}: {where or 'not counted'}")
    rec.info("cases", rows)
    if data_bad:
        text = f"I/O with the buffer on GPU 1 [{mode}]: " + " | ".join(data_bad)
        if mode == "compat" and all(", async:" in t for t in data_bad):
            text += (
                f". {ASYNC_FIX}; the asynchronous fallback launches its copy kernel on the "
                "buffer's stream without switching the active device"
            )
        rec.regression(text)
    if unrestored:
        rec.regression("hipFile left another active device behind: " + "; ".join(unrestored))
    if misattributed:
        rec.regression(
            f"Level 3 statistics not attributed to GPU 1 (UUID {_uuid(want)}), which holds the "
            f"buffer [{mode}]: " + " | ".join(misattributed) + f"; {STATS_DOC}"
        )
    if uncounted:
        rec.finding(f"Async requests are not counted in the Level 3 statistics [{mode}]: " + "; ".join(uncounted))


# --------------------------------------------------------------------------- HF-MC-03


@pytest.mark.scenario("HF-MC-03")
@pytest.mark.runtime.fast
@pytest.mark.p2
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.needs_fastpath
@pytest.mark.multi_gpu(2)
def test_numa_placement(rec, drives, volumes, topo, gpus, scratch):
    if drives is None:
        pytest.skip(
            "needs a claimed NVMe namespace (--hf-allow-destructive --hf-nvme-devices): a file on "
            "the scratch filesystem has no single PCIe distance to a GPU"
        )
    near_relations = RELATIONS[:3]
    best = None
    for v in volumes("xfs"):
        places = {}
        for g in gpus:
            places.setdefault(_relation(topo, g, v["drive"]), g)
        usable = "cross-numa" in places and any(r in places for r in near_relations)
        if usable and (best is None or len(places) > len(best[1])):
            best = (v, places)
    if best is None:
        pytest.skip("no claimed drive has GPUs both on its own NUMA node and on another one")
    v, places = best
    drive_numa = _controller(v["drive"]).get("numa")
    rows = []
    for rel in RELATIONS:
        if rel not in places:
            continue
        g = places[rel]
        for r in _streams(rec, [dict(v, gpu=g, relation=rel)], scratch, mode="auto"):
            d = r["path_delta"]
            rows.append(
                {
                    "relation": rel,
                    "gpu": g,
                    "gpu_numa": topo[g]["numa"],
                    "gbps": round(r["gbps"], 3),
                    "fastpath_reads": d.get("n_nvfs_reads", 0),
                    "fallback_reads": d.get("n_posix_reads", 0),
                    "cpus": r["cpus"],
                }
            )
            rec.kpi(f"mc03_{rel.replace('-', '_')}_gbps", round(r["gbps"], 3), "GB/s", "higher")
    rec.info("placements", rows)
    near = next((r for r in rows if r["relation"] in near_relations), None)
    far = next((r for r in rows if r["relation"] == "cross-numa"), None)
    if near is None or far is None:
        return  # _streams recorded the reader that did not finish as a regression
    ratio = far["gbps"] / near["gbps"]
    rec.kpi("mc03_cross_numa_ratio", round(ratio, 3), better="higher")
    fallback = [r for r in rows if r["fallback_reads"]]
    rec.finding(
        f"{v['drive']} (NUMA node {drive_numa}) read with 4 threads x 16 MiB into: "
        + "; ".join(f"{r['relation']} GPU {r['gpu']} (NUMA {r['gpu_numa']}) {r['gbps']:.2f} GB/s" for r in rows)
        + f". Cross-NUMA reached {ratio:.0%} of the {near['relation']} placement"
        + (" (no topology effect at this load: the drive is the limit)" if ratio >= 0.95 else "")
    )
    if fallback:
        rec.finding(
            "Placements that used the POSIX fallback in default mode: "
            + ", ".join(f"GPU {r['gpu']} ({r['fallback_reads']} reads)" for r in fallback)
        )


# --------------------------------------------------------------------------- HF-MC-04


def _point(v, size, threads, secs, scratch, procs=1):
    """hipFile (strict mode) and O_DIRECT pread at one request size and concurrency."""
    row = {"size": size, "threads": threads, "processes": procs}
    for engine in ("hipfile", "pread"):
        opts = dict(engine=engine, path=v["path"], size=size, threads=threads, seconds=secs)
        if procs == 1:
            r = bench.run("io", opts, gpu=v["gpu"], name=f"hf_bench-{engine}")
            row[engine] = {
                "iops": r["iops"],
                "gbps": r["gbps"],
                "errors": r["errors"],
                "p50_us": r["lat_us"]["p50"],
                "p99_us": r["lat_us"]["p99"],
                "fallback_reads": (r.get("stats") or {}).get("fallback_reads", 0),
                "log": r["log"],
            }
            continue
        b = os.path.join(scratch, f"barrier-{engine}-{time.monotonic_ns()}")
        jobs = [dict(mode="io", opts=dict(opts, barrier=b, parties=procs), gpu=v["gpu"]) for _ in range(procs)]
        rs, errors = bench.run_parallel(jobs)
        agg = bench.aggregate(rs) or {"iops": 0, "gbps": 0, "errors": 0, "overlap": 0}
        agg["failed_processes"] = len(errors)
        agg["first_failure"] = errors[0][:300] if errors else None
        row[engine] = agg
    h, p = row["hipfile"], row["pread"]
    row["ratio"] = h["iops"] / p["iops"] if p["iops"] else 0.0
    return row


def _label(v, row):
    who = f"{row['processes']} processes" if row["processes"] > 1 else f"{row['threads']} threads"
    return f"{_size(row['size'])} random reads, {who}, {v['layout']}"


def _check_errors(rec, v, row):
    h, p, label = row["hipfile"], row["pread"], _label(v, row)
    engines = (("hipFile", h), ("pread", p))
    problems = [f"{x['errors']} {name} requests failed" for name, x in engines if x["errors"]]
    problems += [
        f"{x['failed_processes']} {name} processes failed (first: {x['first_failure']})"
        for name, x in engines
        if x.get("failed_processes")
    ]
    if problems:
        rec.regression(f"{label}: " + "; ".join(problems))
    if h.get("fallback_reads"):
        rec.regression(f"{label}: {h['fallback_reads']} reads took the fallback in strict mode")


def _behind(rows):
    """Points with 16 or more threads/processes where hipFile is below 80 % of pread."""
    return [r for r in rows if r["threads"] * r["processes"] >= 16 and r["ratio"] < IOPS_MIN]


def _key(row):
    return (row["size"], row["threads"], row["processes"])


def _known_issue(rec, v, rows):
    if rows:
        rec.finding(
            "Known issue (lock contention below 64 KiB at 16+ threads/processes): "
            + "; ".join(f"{_label(v, r)} at {r['ratio']:.0%} of pread" for r in rows)
        )


@pytest.fixture(scope="module")
def raw_points():
    """hipFile/pread IOPS ratios measured on XFS on a raw namespace (HF-MC-04), keyed by (size,
    threads, processes), for the LVM comparison."""
    return {}


@pytest.mark.scenario("HF-MC-04")
@pytest.mark.runtime.fast
@pytest.mark.p2
@pytest.mark.needs_fastpath
def test_small_io_many_threads(rec, volumes, drives, scratch, cfg, raw_points):
    v = volumes("xfs", n=1)[0]
    secs = cfg.opt("--hf-mc-seconds")
    rows = [_point(v, size, threads, secs, scratch) for size in SIZES for threads in THREADS]
    rows += [_point(v, size, 1, secs, scratch, procs=16) for size in (4 * KiB, 64 * KiB)]
    for row in rows:
        _check_errors(rec, v, row)
        if drives is not None:
            raw_points[_key(row)] = row["ratio"]
        tag = f"{row['size'] >> 10}k_{row['threads']}t" + (f"_{row['processes']}p" if row["processes"] > 1 else "")
        rec.kpi(f"mc04_{tag}_hipfile_iops", round(row["hipfile"]["iops"]), "IOPS", "higher")
        rec.kpi(f"mc04_{tag}_vs_pread", round(row["ratio"], 3), better="higher")
    rec.info("points", rows)
    if v["lvm"]:
        rec.finding(
            f"Not judged: {v['layout']} is an LVM volume, so these points include the LVM limit "
            "that test_small_io_on_lvm judges; the documented small-I/O contention is judged on a "
            "raw namespace (--hf-allow-destructive --hf-nvme-devices)"
        )
        return
    behind = _behind(rows)
    for r in behind:
        if r["size"] >= 64 * KiB:
            rec.regression(
                f"{_label(v, r)}: hipFile {r['hipfile']['iops']:,.0f} IOPS, {r['ratio']:.0%} of "
                f"O_DIRECT pread ({r['pread']['iops']:,.0f} IOPS) on the same file; {SMALL_IO_DOC}"
            )
    _known_issue(rec, v, [r for r in behind if r["size"] < 64 * KiB])
    small = [r for r in rows if r["size"] < 64 * KiB and r["threads"] * r["processes"] >= 16]
    if small and not any(r["size"] < 64 * KiB for r in behind):
        rec.finding(
            f"The documented small-I/O lock contention stayed within {1 - IOPS_MIN:.0%} of pread "
            f"on {v['layout']}: " + "; ".join(f"{_label(v, r)} {r['ratio']:.0%}" for r in small)
        )


# --------------------------------------------------------------------------- HF-MC-05


def _rss(r):
    return r["memory"]["VmRSS"] * KiB


def _pss(r):
    return r["memory"]["Pss"] * KiB


@pytest.mark.scenario("HF-MC-05")
@pytest.mark.runtime.fast
@pytest.mark.p3
@pytest.mark.needs_fastpath
@pytest.mark.emulated(
    "fio is not installed: hftest.bench runs fio's numjobs=4 job (8 MiB sequential O_DIRECT "
    "reads) as 4 processes and as 4 threads of one process"
)
def test_processes_vs_threads(rec, scratch, cfg, gpus):
    path = os.path.join(scratch, "seq.bin")
    pattern.write_pattern_file(path, 512 * MiB, 51)
    g, secs = gpus[0], cfg.opt("--hf-mc-seconds")
    io = dict(path=path, size=8 * MiB, pattern="seq", seconds=secs)
    idle = {d: bench.run("idle", dict(size=8 * MiB, threads=1, driver=d), gpu=g) for d in (0, 1)}
    psync = bench.run("io", dict(io, engine="pread", threads=1), gpu=g, name="hf_bench-pread")
    one = bench.run("io", dict(io, threads=1), gpu=g)
    four = bench.run("io", dict(io, threads=4), gpu=g)
    b = os.path.join(scratch, "barrier")
    procs, errors = bench.run_parallel(
        [dict(mode="io", opts=dict(io, threads=1, barrier=b, parties=4), gpu=g) for _ in range(4)]
    )
    for e in errors:
        rec.regression(f"a 4-process run failed: {e[:300]}")
    procs = [p for p in procs if p]
    runs = {"idle_hip": idle[0], "idle_hipfile": idle[1], "pread": psync, "1x1": one, "1x4": four}
    runs.update({f"4x1_{i}": p for i, p in enumerate(procs)})
    rec.info("memory", {k: dict(r["memory"], gbps=r.get("gbps")) for k, r in runs.items()})
    for k, r in runs.items():
        if r.get("errors"):
            rec.regression(f"{k}: {r['errors']} reads failed ({r['ops']} succeeded in the measured window)")
    runtime, per_process = _rss(idle[0]), _rss(one) - _rss(psync)
    added, driver = _rss(one) - runtime, _rss(idle[1]) - runtime
    per_thread = (_rss(four) - _rss(one)) / 3
    rec.kpi("mc05_process_rss_mib", round(_mib(_rss(one)), 1), "MiB", better="lower")
    rec.kpi("mc05_hip_runtime_rss_mib", round(_mib(runtime), 1), "MiB", better="lower")
    rec.kpi("mc05_hipfile_added_rss_mib", round(_mib(added), 1), "MiB", better="lower")
    rec.kpi("mc05_extra_thread_rss_mib", round(_mib(per_thread), 1), "MiB", better="lower")
    rec.kpi("mc05_vram_mib", round(_mib(one["memory"]["vram_bytes"]), 1), "MiB", better="lower")
    if added > HIPFILE_RSS_MAX:
        rec.regression(
            f"a hipFile reader holds {_mib(_rss(one)):.0f} MiB resident, {_mib(added):.0f} MiB "
            f"more than the same process without hipFile I/O ({_mib(runtime):.0f} MiB: HIP "
            "initialised, the buffer allocated and cleared)"
        )
    if per_thread > 0.25 * per_process:
        rec.regression(
            f"each extra reader thread adds {_mib(per_thread):.0f} MiB resident, more than a "
            f"quarter of a whole reader process ({_mib(per_process):.0f} MiB over a pread "
            f"process); {MEMORY_DOC}"
        )
    if len(procs) == 4:
        rec.kpi("mc05_4_processes_rss_mib", round(_mib(sum(map(_rss, procs))), 1), "MiB", "lower")
        rec.finding(
            f"Resident memory, 8 MiB sequential reads: 4 processes x 1 thread "
            f"{_mib(statistics.mean(map(_rss, procs))):.0f} MiB each "
            f"({_mib(sum(map(_rss, procs))):.0f} MiB in total, PSS "
            f"{_mib(sum(map(_pss, procs))):.0f} MiB); 1 process x 4 threads "
            f"{_mib(_rss(four)):.0f} MiB; a pread process {_mib(_rss(psync)):.0f} MiB. The HIP "
            f"runtime alone (after the first kernel launch) holds {_mib(runtime):.0f} MiB; "
            f"hipFileDriverOpen adds {_mib(driver):.0f} MiB and the hipFile I/O "
            f"{_mib(added):.0f} MiB; each process also holds "
            f"{_mib(one['memory']['vram_bytes']):.0f} MiB of VRAM"
        )
    if _rss(one) > 1.5 * DOC_RSS:
        rec.finding(
            f"{MEMORY_DOC}; here a hipFile reader process holds {_mib(_rss(one)):.0f} MiB "
            f"({_rss(one) / DOC_RSS:.1f}x the documented figure), of which the HIP runtime "
            f"accounts for {_mib(runtime):.0f} MiB"
        )


# --------------------------------------------------------------------------- HF-MC-06


@pytest.mark.scenario("HF-MC-06")
@pytest.mark.runtime.fast
@pytest.mark.p2
@pytest.mark.parametrize("mode", ["auto", "compat"])
def test_fd_limit(rec, scratch, mode):  # noqa: C901
    limit, seed = 256, 41
    d = os.path.join(scratch, "files")
    os.makedirs(d)
    for i in range(limit + 44):
        pattern.write_pattern_file(os.path.join(d, f"f{i:03d}.bin"), 4 * KiB, seed, sync=False, drop_cache=False)
    r = _run("mc_api", {"op": "fd_limit", "limit": limit, "dir": d, "seed": seed}, mode=mode)
    rec.info("fd_limit", r)
    init = _run(
        "mc_api",
        {"op": "fd_init", "limit": limit, "path": os.path.join(d, "f000.bin"), "seed": seed},
        mode=mode,
    )
    rec.info("fd_init", init)
    f = r["failure"] or {}
    if f.get("call") != "hipFileHandleRegister" or f.get("name") != "GetNewFDFailed":
        rec.regression(
            f"registering {r['files']} files under RLIMIT_NOFILE {limit}: expected "
            f"hipFileHandleRegister to return hipFileGetNewFDFailed, got {f or 'no failure'}; " + FD_DOC
        )
    per = r.get("hipfile_fds_per_file")
    if per is not None and per > 1:
        rec.regression(f"hipFile holds {per:.2f} descriptors per registered file; {FD_DOC}")
    for key, what in (
        ("read_after_failure", "a read through an already registered file after the failure"),
        ("retry_after_freeing", "registering the file again after two were deregistered"),
        ("register_after_hog", "registering after the descriptors were released"),
    ):
        x = r.get(key)
        ok = x == "Success" or (isinstance(x, dict) and x.get("ret") == 4096 and not x.get("mismatches"))
        if not ok:
            rec.regression(f"{what}: {x}")
    for call, x in r["exhausted"].items():
        result = x
        if not isinstance(x, str):
            result = "Success" if x.get("ret") == 4096 and not x.get("mismatches") else str(x)
        if call == "hipFileHandleRegister" and result != "GetNewFDFailed":
            rec.regression(f"with no descriptor left, hipFileHandleRegister returned {result}")
        elif result not in ("Success", "GetNewFDFailed"):
            rec.regression(f"with no descriptor left, {call} returned {result}")
        elif call != "hipFileHandleRegister" and result == "GetNewFDFailed":
            rec.finding(f"{call} needs a new file descriptor (GetNewFDFailed with none left)")
    if r["fds_after"] != r["fds_before"] - r["spacer"]:
        rec.regression(
            f"descriptors leaked: {r['fds_before'] - r['spacer']} open before, {r['fds_after']} "
            "after every file was deregistered"
        )
    first = init["first_open"]
    if first["err"] not in ("Success", "GetNewFDFailed"):
        rec.regression(
            f"the first hipFileDriverOpen of a process with no descriptor left returned "
            f"{first['err']} (hip error {first['hip_err']}), not hipFileGetNewFDFailed"
        )
    after = {
        "hipFileDriverOpen": init["second_open"],
        "hipFileBufRegister": init["buf_register"],
        "hipFileHandleRegister": init["register"],
    }
    if any(x != "Success" for x in after.values()):
        rec.regression("after descriptors were freed: " + ", ".join(f"{k} {x}" for k, x in after.items()))
    read = init.get("read") or {}
    if read.get("ret") != 4096 or read.get("mismatches"):
        what = "a failed" if first["err"] != "Success" else "the"
        rec.regression(f"reading after {what} first initialisation: {read}")
    if first["err"] != "Success" and first["count"] == -1:
        rec.finding(
            "While initialisation keeps failing, hipFileUseCount returns -1; hipfile.h documents "
            "only 'The library's reference count'"
        )
    rec.finding(
        f"RLIMIT_NOFILE {limit} with {r['fds_before'] - r['spacer']} descriptors already open"
        + (" (and one spare to make the count odd)" if r["spacer"] else "")
        + f": {r['registered']} files registered, the next hipFileHandleRegister returned "
        f"{f.get('name')}; hipFile holds {per} descriptor(s) per registered file"
    )


# --------------------------------------------------------------------------- HF-MC-07


SHARED = [
    ("read", "interleaved", "fastpath_strict"),
    ("read", "blocks", "fastpath_strict"),
    ("read", "interleaved", "compat"),
    ("mixed", "interleaved", "auto"),
    ("write", "interleaved", "fastpath_strict"),
]


@pytest.mark.scenario("HF-MC-07")
@pytest.mark.runtime.fast
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.parametrize(("io", "layout", "mode"), SHARED, ids=["-".join(c) for c in SHARED])
def test_one_file_many_threads(rec, volumes, io, layout, mode):
    v = volumes("xfs", n=1)[0]
    size, chunk, threads = min(v["size"], 2 * GiB), 4 * MiB, 16
    path, seed = v["path"], v["seed"]
    if io == "write":
        path, seed = os.path.join(os.path.dirname(v["path"]), "shared-write.bin"), 77
        _rm(path)
    try:
        r = _run(
            "mc_api",
            {
                "op": "shared_file",
                "path": path,
                "size": size,
                "chunk": chunk,
                "threads": threads,
                "io": io,
                "layout": layout,
                "seed": seed,
            },
            mode=mode,
            gpu=v["gpu"],
        )
    finally:
        if io == "write":
            _rm(path)
    rec.info("result", r)
    label = f"{threads} threads, {io} of {_size(size)} in {_size(chunk)} requests, {layout} [{mode}]"
    want = size // chunk
    if r["failed_count"] or r["requests"] != want:
        rec.regression(
            f"{label}: {r['failed_count']} of {r['requests']} requests failed (expected {want} "
            f"requests): {r['failed'][:3]}"
        )
    if r["gpu_mismatches"] or r.get("file_mismatches"):
        rec.regression(
            f"{label}: {r['gpu_mismatches']} wrong bytes in GPU memory, "
            f"{r.get('file_mismatches') or 0} in the file (first at {r.get('file_first_bad')})"
        )
    d, kind = r["path_delta"], "writes" if io == "write" else "reads"
    fast, posix = d.get(f"n_nvfs_{kind}", 0), d.get(f"n_posix_{kind}", 0)
    expect = {
        "fastpath_strict": (want, 0),
        "compat": (0, want),
        "auto": (want // 2, want - want // 2),
    }[mode]
    if (fast, posix) != expect:
        rec.regression(
            f"{label}: {fast} fastpath and {posix} fallback {kind}, expected {expect[0]} and "
            f"{expect[1]}" + (" (aligned threads fastpath, unaligned threads fallback)" if io == "mixed" else "")
        )
    rec.kpi(f"mc07_{io}_{layout}_{mode}_gbps", round(r["gbps"], 3), "GB/s", better="higher")


# --------------------------------------------------------------------------- HF-MC-08


STEPS = [
    ("start", 0, None),
    ("hipFileBufRegister without hipFileDriverOpen", 1, "Success"),
    ("hipFileHandleRegister", 1, "Success"),
    ("hipFileDriverOpen", 2, "Success"),
    ("hipFileDriverClose", 1, "Success"),
    ("hipFileRead", 1, 4096),
    ("hipFileDriverClose (last reference)", 0, "Success"),
    ("hipFileRead after the last close", 0, "error"),
    ("hipFileBufDeregister after the last close", 0, "error"),
    ("hipFileDriverClose with no reference", 0, "DriverNotInitialized"),
    ("hipFileDriverOpen again", 1, "Success"),
    ("hipFileRead with the old handle", 1, "error"),
    ("hipFileBufDeregister of the old buffer", 1, "error"),
    ("hipFileHandleDeregister of the old handle", 1, None),
    ("hipFileBatchIOSetUp", 1, "Success"),
    ("hipFileDriverClose (last reference)", 0, "Success"),
    ("hipFileBatchIODestroy after the last close", 0, None),
]


@pytest.mark.scenario("HF-MC-08")
@pytest.mark.runtime.fast
@pytest.mark.p3
def test_refcount_steps(rec, scratch):
    path = os.path.join(scratch, "rc.bin")
    pattern.write_pattern_file(path, 1 * MiB, 61)
    steps = _run("mc_api", {"op": "driver", "path": path})["steps"]
    rec.info("steps", steps)
    if [s["step"] for s in steps] != [s[0] for s in STEPS]:
        rec.regression(f"the worker's steps do not match the expected sequence: {[s['step'] for s in steps]}")
        return
    bad = []
    for s, (name, count, want) in zip(steps, STEPS, strict=True):
        got = s.get("err") if "err" in s else s.get("ret")
        ok = s["count"] == count and (
            want is None
            or (want == "error" and (got not in ("Success", None) and not (isinstance(got, int) and got >= 0)))
            or got == want
        )
        if not ok:
            bad.append(f"{name}: count {s['count']} (expected {count}), result {got} (expected {want})")
    if bad:
        rec.regression("reference counting or teardown contradicts hipfile.h: " + "; ".join(bad) + f"; {CLOSE_DOC}")
    after = {s["step"]: s for s in steps}
    r = after["hipFileRead after the last close"]
    if r.get("ret") == -1:
        rec.finding(
            f"hipFileRead after the last hipFileDriverClose returns -1 with errno {r.get('errno')} "
            "(the source maps hipFileDriverNotInitialized to EINVAL to match cuFile); hipfile.h "
            "documents -1 as a system error"
        )
    b = after["hipFileBufDeregister after the last close"]
    if b.get("err") == "DriverClosing":
        rec.finding(
            "hipFileBufDeregister after the last hipFileDriverClose returns hipFileDriverClosing "
            "('GPU IO driver is closing and not accepting new requests'), not "
            "hipFileDriverNotInitialized, although the library is fully closed"
        )


@pytest.mark.scenario("HF-MC-08")
@pytest.mark.runtime.fast
@pytest.mark.p3
def test_refcount_across_threads(rec, scratch, gpus):
    path = os.path.join(scratch, "rc.bin")
    pattern.write_pattern_file(path, 16 * MiB, 61)
    opts = dict(path=path, size=64 * KiB, threads=8, iterations=2000, trials=300, closers=8, refs=1)
    r = bench.run("refcount", opts, data_mode="auto", gpu=gpus[0], timeout=1200)
    rec.info("refcount", r)
    c, cl, cr, orc = r["churn"], r["close"], r["close_race"], r["open_race"]
    rec.kpi(
        "mc08_open_close_per_s",
        round(c["threads"] * c["iterations"] / c["seconds"]),
        "pairs/s",
        better="higher",
    )
    if c["open_errors"] or c["close_errors"]:
        rec.regression(
            f"{c['threads']} threads x {c['iterations']} hipFileDriverOpen/Close: "
            f"{c['open_errors']} opens and {c['close_errors']} closes failed"
        )
    if c["below_two"]:
        rec.regression(
            f"hipFileUseCount fell below 2 (the main thread's reference plus the caller's own) "
            f"{c['below_two']} times while threads opened and closed (lowest {c['min_seen']})"
        )
    if c["read_errors"]:
        rec.regression(
            f"{c['read_errors']} of {c['reads']} reads through the main thread's reference failed "
            f"while other threads opened and closed the driver (first returned "
            f"{_ret(c['first_read_ret'])})"
        )
    if c["after"] != r["start_count"] + 1:
        rec.regression(
            f"after the churn hipFileUseCount is {c['after']}, expected {r['start_count'] + 1} "
            "(the main thread's reference)"
        )
    want_close = {
        "buf_deregister": 0,
        "last_close": 0,
        "after_last": 0,
        "extra_close": 5001,
        "after_extra": 0,
    }
    wrong = {k: (cl[k], v) for k, v in want_close.items() if cl[k] != v}
    if wrong:
        rec.regression(
            "closing the last reference: " + ", ".join(f"{k} {a} (expected {b})" for k, (a, b) in wrong.items())
        )
    hist = {int(k): n for k, n in cr["success_hist"].items()}
    refs = cr["refs"]
    if hist != {refs: cr["trials"]}:
        over = sum(n for k, n in hist.items() if k > refs)
        under = sum(n for k, n in hist.items() if k < refs)
        text = (
            f"{cr['closers']} threads calling hipFileDriverClose at the same moment with {refs} "
            f"reference{'s' if refs != 1 else ''}: successes per trial {hist}"
        )
        if over:
            text += (
                f"; up to {cr['max_success']} calls returned hipFileSuccess, more than {refs} in "
                f"{over} of {cr['trials']} trials. hipFileDriverClose checks the count and "
                "decrements it in two separately locked steps, so the calls that lose the race "
                "still report success"
            )
        if under:
            text += f"; fewer than {refs} succeeded in {under} of {cr['trials']} trials"
        if not cr["bad_after"]:
            text += "; the count itself always ended at 0"
        rec.regression(f"{text}. {CLOSE_DOC}")
    if cr["bad_after"]:
        rec.regression(f"hipFileUseCount was not 0 after {cr['bad_after']} close races")
    ohist = {int(k): n for k, n in orc["success_hist"].items()}
    if orc["bad_after"] or ohist != {orc["openers"]: orc["trials"]}:
        rec.regression(
            f"{orc['openers']} threads calling hipFileDriverOpen at once: successes per trial "
            f"{ohist}, wrong count afterwards in {orc['bad_after']} of {orc['trials']} trials"
        )


# --------------------------------------------------------------------------- HF-MC-04 (LVM)


LVM_POINTS = ((4 * KiB, 1), (4 * KiB, 16), (64 * KiB, 16), (1 * MiB, 16))


def _two_volumes(rec, vols, secs, scratch):
    """4 KiB x 16 threads on each of two volumes at once (one process per volume)."""
    out = {}
    for engine in ("hipfile", "pread"):
        b = os.path.join(scratch, f"barrier-lvm2-{engine}")
        opts = dict(engine=engine, size=4 * KiB, threads=16, seconds=secs, barrier=b, parties=2)
        jobs = [dict(mode="io", opts=dict(opts, path=v["path"]), gpu=v["gpu"]) for v in vols]
        rs, errors = bench.run_parallel(jobs)
        for e in errors:
            rec.regression(f"two LVM volumes in parallel ({engine}): {e[:300]}")
        out[engine] = bench.aggregate(rs) or {"iops": 0, "errors": 0, "overlap": 0}
        if out[engine]["errors"]:
            rec.regression(f"two LVM volumes in parallel ({engine}): {out[engine]['errors']} requests failed")
    return out


@pytest.mark.scenario("HF-MC-04")
@pytest.mark.runtime.fast
@pytest.mark.p2
@pytest.mark.needs_fastpath
def test_small_io_on_lvm(rec, volumes, drives, scratch, cfg, raw_points):
    """The same comparison with pread on XFS on an LVM linear volume (hipFile documents LVM on
    local NVMe as fastpath-capable); runs last so the XFS volumes above are built only once."""
    vols = volumes("lvm", n=2, file_bytes=LVM_FILE)
    a, secs = vols[0], cfg.opt("--hf-mc-seconds")
    rows = [_point(a, size, threads, secs, scratch) for size, threads in LVM_POINTS]
    for row in rows:
        _check_errors(rec, a, row)
        tag = f"{row['size'] >> 10}k_{row['threads']}t"
        rec.kpi(f"mc04_lvm_{tag}_hipfile_iops", round(row["hipfile"]["iops"]), "IOPS", "higher")
        rec.kpi(f"mc04_lvm_{tag}_vs_pread", round(row["ratio"], 3), better="higher")
    two = _two_volumes(rec, vols, secs, scratch) if len(vols) == 2 and drives else None
    if two:
        rec.kpi("mc04_lvm_two_volumes_hipfile_iops", round(two["hipfile"]["iops"]), "IOPS", "higher")
    rec.info("points", rows + ([{"two_volumes": two}] if two else []))
    # Below 64 KiB the documented contention could explain a gap, unless the same load on the
    # raw namespace stayed in line with pread.
    behind = _behind(rows)
    slow = [r for r in behind if r["size"] >= 64 * KiB or raw_points.get(_key(r), 0) >= IOPS_MIN]
    rest = [r for r in behind if r not in slow]
    _known_issue(rec, a, [r for r in rest if _key(r) in raw_points])
    unjudged = [r for r in rest if _key(r) not in raw_points]
    if unjudged:
        rec.finding(
            "Not judged without the same load on a raw namespace (--hf-allow-destructive "
            "--hf-nvme-devices), since below 64 KiB the documented lock contention could also "
            "explain the gap: " + "; ".join(f"{_label(a, r)} at {r['ratio']:.0%} of pread" for r in unjudged)
        )
    if not slow:
        return
    one = rows[0]
    serialized = all(r["hipfile"]["iops"] < one["hipfile"]["iops"] for r in slow)
    single = f"{one['hipfile']['iops']:,.0f} IOPS at {_size(one['size'])}, {one['ratio']:.0%} of pread"
    text = (
        f"Fastpath reads on {a['layout']} "
        + ("are serialized" if serialized else "fall behind O_DIRECT pread")
        + ": with 16 threads hipFile completes "
        + ", ".join(
            f"{r['hipfile']['iops']:,.0f} IOPS at {_size(r['size'])} ({r['ratio']:.0%} of "
            f"O_DIRECT pread; median latency {r['hipfile']['p50_us'] / 1000:.1f} ms vs "
            f"{r['pread']['p50_us'] / 1000:.2f} ms)"
            for r in slow
        )
        + (f", fewer than one thread does ({single})" if serialized else f"; one thread: {single}")
    )
    raw = [f"{_size(r['size'])} {raw_points[_key(r)]:.0%}" for r in slow if _key(r) in raw_points]
    if raw:
        text += "; on XFS on the raw namespace the same loads reached " + ", ".join(raw)
        text += " of pread"
    if two:
        one16 = next(r for r in rows if r["size"] == 4 * KiB and r["threads"] == 16)
        scale = {e: two[e]["iops"] / one16[e]["iops"] if one16[e]["iops"] else 0 for e in two}
        where = "shared by the whole system" if scale["hipfile"] < 1.5 else "per volume"
        text += (
            f"; the limit is {where}: LVM volumes on two drives, 16 threads "
            f"each at 4 KiB, reach {two['hipfile']['iops']:,.0f} IOPS together "
            f"({scale['hipfile']:.1f}x one volume; pread {two['pread']['iops']:,.0f}, "
            f"{scale['pread']:.1f}x)"
        )
    rec.regression(f"{text}; {LVM_DOC}; {SMALL_IO_DOC}")

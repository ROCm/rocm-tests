# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipFile Storage Topology and Filesystem (HF-STO-01 .. 09, 12, 13).

Each scenario builds its block stack on NVMe namespaces cleared by the storage safety gate
(``--hf-allow-destructive --hf-nvme-devices``) and mounts a filesystem on it. HF-STO-13 is skipped
on a host with no RDMA port, before any drive is touched.

On the mounted volume, every filesystem scenario runs a user journey, as the invoking (non-root)
user, together with a synthetic battery that stays in the same test as the independent
cross-check of the I/O path. The journey creates a dataset of mixed file sizes, then the battery
runs, then the dataset is copied with ``aiscp`` in default, strict and forced-POSIX mode, the
copies are hashed from disk, ``roundtrip-verify`` runs in strict mode, and the volume is
unmounted, checked with ``e2fsck -fn`` / ``xfs_repair -n``, remounted and hashed again.

The battery:

- ``ais-check -v`` as root (and as the user where the scenario asks for it), plus a newer
  ``ais-check`` only when ``--hf-next-ais-check`` (or ``HFTEST_NEXT_AIS_CHECK``) names one;
  ``summary.md`` says which one was used, or that none was;
- hipFile write + read in strict mode (``HIPFILE_ALLOW_COMPAT_MODE=false``) and in default
  mode, verified on the GPU and attributed to the fastpath or the POSIX fallback by hipFile's
  statistics, the fault shim's call counter and the member devices' block counters;
- the same transfer forced onto hipFile's POSIX path (``HIPFILE_FORCE_COMPAT_MODE``) as a
  throughput baseline;
- on RAID stacks, a scrub (MD ``check`` / LVM ``--syncaction check``) after the writes.

Regressions (test fails):

- wrong data, a failed default-mode transfer, or RAID copies/parity left inconsistent;
- ``ais-check`` reporting a volume capable while strict-mode I/O fails on it;
- hipFile running strict-mode I/O on the fastpath on a volume that ``ais-check`` reports not
  capable, unless the newer ``ais-check`` (which documents a newer rule) agrees with it;
- a stack that does not behave as the Storage Topology and Filesystem spec expects, unless the
  installed release documents a different rule for it (MD RAID and LVM parity RAID in hipFile
  0.6.0 / ROCm 10.2);
- default mode sending I/O to a fastpath at least ``SLOW_FASTPATH`` times slower than
  hipFile's own POSIX path on the same volume.

The journey adds to these:

- a strict ``aiscp`` that exits 0 with a copy that differs from the source, or any ``aiscp`` that
  exits 0 but could not truncate the copy to the source size;
- a default-mode copy that never called the fastpath on a volume that ``ais-check`` reports
  capable and on which strict I/O ran on the fastpath, or a forced-POSIX copy that did;
- a member of a striped or mirrored stack that the dataset copy never wrote to;
- a filesystem check that fails after the copies, or copies that differ after unmount and remount.

Gaps that the installed release documents, and disagreements with the newer ``ais-check``,
are findings. So are a strict copy that stops at the unaligned final read (``-5030``) of a file
whose size is not a multiple of 4 KiB when the block-aligned files were copied on the fastpath,
a strict copy of such a file that fails in any other way, other output from ``aiscp`` on a
successful copy, and an ``ais-check`` verdict that differs between root and the invoking user.

Ported from:   private source withheld
Upstream ref:  private source withheld; approval recorded
Ported on:     2026-12-04
OSS license:   not applicable (no third-party code is included or fetched)

Validates:
    1. ais-check reports each stack's hipFile capability correctly, as root and as the user.
    2. Strict mode fails on stacks that are not capable; default mode does not pick a fastpath
       much slower than hipFile's own POSIX path.
    3. Data copied and read back through hipFile, aiscp and roundtrip-verify is intact, the
       filesystem checks clean, and RAID scrubs find no new mismatches.
    4. The I/O path agrees with the verdict, by hipFile statistics, an LD_PRELOAD call counter and
       the member devices' sector counters.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hipFile/:
    hw.gpu, layer.runtime, ci.weekly, e2e.stack, os.linux

Explicit markers:
    gpu_state.mutating, runtime.medium (every test wipes the NVMe namespaces it is given)
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time

import pytest

try:
    from hftest import aistools, examples, fault, pattern, runner, storage
    from hftest.plugin import sudo_ok
except (ImportError, OSError, RuntimeError, AttributeError) as exc:
    _HARNESS_ERROR = f"hipFile harness unavailable on this host: {exc}"
else:
    _HARNESS_ERROR = ""

pytestmark = [pytest.mark.skipif(bool(_HARNESS_ERROR), reason=_HARNESS_ERROR)]

MiB = 1 << 20
GiB = 1 << 30
SLOW_FASTPATH = 5
# The slow-copy rule needs the default-mode copy to take this many seconds longer than the
# forced-POSIX copy as well, so that a copy of a fraction of a second never fails it
# (the README's "at least 5x (and 2 s) longer").
SLOW_COPY_MIN_S = 2.0
MD_NOTE = (
    "The ROCm 10.2 docs list MD software RAID as a limitation and the hipFile 0.6.0 ais-check "
    "reports every md volume (and LVM on md) as not capable; the newer ais-check accepts MD "
    "linear / RAID0 / RAID1 / RAID10"
)
LVM_PARITY_NOTE = (
    "rejecting parity RAID LVs is newer than hipFile 0.6.0: the ROCm 10.2 docs and ais-check "
    "accept every LVM RAID LV whose physical volumes are local NVMe"
)


# --------------------------------------------------------------------------- helpers


def _note(name, data):
    path = os.path.join(runner.log_dir(), f"{name}-{time.monotonic_ns()}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1, default=str)
    return path


def _sha(path):
    return pattern.file_sha256(path) if os.path.exists(path) else None


def _md5(path):
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 * MiB), b""):
            h.update(blk)
    return h.hexdigest()


def _lsblk(dev):
    r = subprocess.run(
        ["lsblk", "-s", "-n", "-o", "NAME,TYPE,SIZE,FSTYPE", dev], capture_output=True, text=True, timeout=60
    )
    return r.stdout.rstrip().splitlines()


def _leaves(dev):
    """Kernel names of the leaf block devices (no slaves) under a possibly stacked device."""
    todo, out = [os.path.basename(os.path.realpath(dev))], set()
    while todo:
        name = todo.pop()
        sdir = f"/sys/class/block/{name}/slaves"
        slaves = os.listdir(sdir) if os.path.isdir(sdir) else []
        if slaves:
            todo += slaves
        else:
            out.add(name)
    return sorted(out)


def _counters(names):
    out = {}
    for n in names:
        with open(f"/sys/class/block/{n}/stat") as f:
            fields = f.read().split()
        out[n] = (int(fields[2]) * 512, int(fields[6]) * 512)
    return out


def _delta(before, after):
    return {
        n: {
            "read_mib": round((after[n][0] - before[n][0]) / MiB, 1),
            "write_mib": round((after[n][1] - before[n][1]) / MiB, 1),
        }
        for n in after
    }


def _hfio(ops, mode, env=None, as_root=False, timeout=600):
    return runner.run(
        "hfio",
        {"device": 0, "ops": ops},
        mode=mode,
        env=env,
        expect_ok=False,
        timeout=timeout,
        as_root=as_root,
    )


def _rw_ops(path, size, seed, odirect=True, create=True, file_offset=0):
    common = {
        "path": path,
        "size": size,
        "chunk": min(size, 8 * MiB),
        "seed": seed,
        "odirect": odirect,
        "file_offset": file_offset,
    }
    return [dict(common, op="write", create=create, truncate=create), dict(common, op="read")]


def _summ(res, n_ops=2):
    """Totals for one hfio run; a failed worker, a missing op or a short transfer is an error."""
    ops = res.get("ops", [])
    errors = [o["error"] for o in ops if o.get("error")]
    if not res.get("ok", True) and not errors:
        errors.append({"worker": res.get("error")})
    if len(ops) < n_ops and not errors:
        errors.append({"missing_ops": n_ops - len(ops)})
    deltas = [o.get("path_delta") or {} for o in ops]
    return {
        "errors": errors,
        "mismatches": sum(o.get("mismatches", 0) or 0 for o in ops),
        "nvfs": sum(d.get("n_nvfs_reads", 0) + d.get("n_nvfs_writes", 0) for d in deltas),
        "posix": sum(d.get("n_posix_reads", 0) + d.get("n_posix_writes", 0) for d in deltas),
        "write_gbps": next((o.get("gbps") for o in ops if o.get("op") == "write"), None),
        "read_gbps": next((o.get("gbps") for o in ops if o.get("op") == "read"), None),
    }


def _fastpath(s):
    return not s["errors"] and s["mismatches"] == 0 and s["nvfs"] > 0 and s["posix"] == 0


def _err(errors):
    e = errors[0]
    if not isinstance(e, dict):
        return str(e)[:200]
    if "exception" in e:
        return f"{e.get('where')}: {e['exception']}"[:200]
    if "name" in e:
        return f"{e.get('where')}: {e.get('name')} ({e.get('err')}, errno {e.get('errno')})"
    return json.dumps(e)[:200]


def _why(s):
    if s["errors"]:
        return f"error {_err(s['errors'])}"
    if s["mismatches"]:
        return f"{s['mismatches']} mismatched bytes"
    return f"{s['nvfs']} fastpath / {s['posix']} POSIX operations"


def _ais(tool, as_root):
    if tool is None:
        r = aistools.ais_check(("-v",), as_root=as_root)
        return r["rc"], r["parsed"], r["stdout"] + r["stderr"]
    cmd = (["sudo", "-n"] if as_root else []) + ["python3", tool, "-v"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    text = out.stdout + "\n" + out.stderr
    return out.returncode, aistools.parse_ais_check(text), text


def _verdicts(mp, next_ais, as_user=False):
    """ais-check rows for `mp`: installed as root (and user), and the newer tool if present."""
    want = [("installed_root", None, True)]
    if as_user:
        want.append(("installed_user", None, False))
    if next_ais:
        want.append(("next_root", next_ais, True))
        if as_user:
            want.append(("next_user", next_ais, False))
    real = os.path.realpath(mp)
    out = {}
    for key, tool, root in want:
        rc, parsed, text = _ais(tool, root)
        row = next((v for v in parsed["volumes"] if v["mountpoint"] == real), None)
        out[key] = {"rc": rc, "row": row}
        if row is None:
            out[key]["output_tail"] = text[-1200:]
    return out


def _battery(mp, cfg, members, env=None, odirect=True):
    """Strict, default and forced-POSIX hipFile I/O on `mp`, verified on the GPU."""
    size = cfg.scale(64 * MiB, 1 * GiB)
    d = os.path.join(mp, "hftest-io")
    os.makedirs(d, exist_ok=True)
    out = {"size": size, "members": members}
    before = _counters(members)
    strict = _hfio(_rw_ops(os.path.join(d, "strict.bin"), size, 3301, odirect), "fastpath_strict", env)
    out["member_io"] = _delta(before, _counters(members))
    out["strict"] = _summ(strict)
    log = os.path.join(d, "default.calls.jsonl")
    auto = _hfio(
        _rw_ops(os.path.join(d, "default.bin"), size, 3302, odirect),
        "auto",
        {**(env or {}), **fault.env("off", log=log)},
    )
    out["default"] = dict(_summ(auto), fastpath_calls=fault.totals(log))
    compat = _hfio(_rw_ops(os.path.join(d, "compat.bin"), size, 3304, odirect), "compat", env)
    out["compat"] = _summ(compat)
    return out


# --------------------------------------------------------------------------- user journey

ALIGN = 4096
# What strict aiscp prints when its final read of an unaligned file is rejected
# ("Could not read from <file> (-5030) (Internal GPU IO library error)").
UNALIGNED_READ_ERROR = "-5030"
# The unaligned-size finding is the same on every volume; report it once per run.
_REPORTED = {"unaligned": False}


def _aligned(size):
    return size % ALIGN == 0


def _dataset_spec(cfg, capped=False):
    """The files a user would copy onto the volume, as (name, size).

    One large file (at full scale larger than aiscp's ~2 GiB chunk, so its copy loops), files
    whose size is not a multiple of 4 KiB (an odd tail, just under 1 MiB, 4095, 4097 and 100
    bytes) and one file exactly one block long. ``capped`` keeps the smoke sizes at any scale,
    for stacks on which the fastpath is known to be slow.
    """

    def pick(smoke, full):
        return smoke if capped else cfg.scale(smoke, full)

    return [
        ("large.bin", pick(64 * MiB, 2304 * MiB)),
        ("odd-tail.bin", pick(24 * MiB, 256 * MiB) + 1234),
        ("mid.bin", pick(8 * MiB, 64 * MiB)),
        ("under-1MiB.bin", 1 * MiB - 1),
        ("4095.bin", 4095),
        ("4096.bin", 4096),
        ("4097.bin", 4097),
        ("100B.bin", 100),
    ]


def _dataset_fits(mp, spec, cfg):
    """Room for the source, the default and strict copies, the baseline copy of the large file
    and the three synthetic battery files, with 10% to spare."""
    need = 4 * sum(size for _name, size in spec) + 3 * cfg.scale(64 * MiB, 1 * GiB)
    st = os.statvfs(mp)
    return need * 1.1 <= st.f_bavail * st.f_frsize


def _make_dataset(d, spec):
    """Create the source files with the host pattern (buffered write, fsync, cache dropped)."""
    os.makedirs(d, exist_ok=True)
    files = []
    for i, (name, size) in enumerate(spec):
        path = os.path.join(d, name)
        pattern.write_pattern_file(path, size, 4000 + i)
        files.append({"name": name, "path": path, "size": size, "sha256": _sha(path)})
    return files


def _copy_dataset(files, dst_dir, mode, env=None):
    """``aiscp`` every file in one hipFile mode, with the fault shim counting fastpath calls."""
    os.makedirs(dst_dir, exist_ok=True)
    out = []
    for f in files:
        dst = os.path.join(dst_dir, f["name"])
        log = dst + ".calls.jsonl"
        r = examples.run(
            "aiscp",
            [f["path"], dst],
            mode=mode,
            env={**(env or {}), **fault.env("off", log=log)},
            timeout=1800,
        )
        out.append(
            {
                "name": f["name"],
                "size": f["size"],
                "dst": dst,
                "rc": r["rc"] if r["rc"] is not None else -1,
                "stderr": r["stderr"].strip()[-300:],
                "wall_s": round(r["wall_s"], 3),
                "fastpath_calls": fault.totals(log),
            }
        )
    return out


def _verify_copies(files, copies):
    """Hash each copy from disk: the page cache of the source and the copy is dropped first."""
    for f, c in zip(files, copies, strict=False):
        if not os.path.exists(c["dst"]):
            c.update(dst_size=None, identical=False)
            continue
        pattern.drop_file_cache(f["path"])
        pattern.drop_file_cache(c["dst"])
        c["dst_size"] = os.path.getsize(c["dst"])
        c["identical"] = c["rc"] == 0 and c["dst_size"] == f["size"] and _sha(c["dst"]) == f["sha256"]


def _aggregate(copies, only_aligned=False):
    """One aiscp-style result for a set of copies (rc of the first failure, all identical)."""
    sel = [c for c in copies if not only_aligned or _aligned(c["size"])]
    failed = next((c for c in sel if c["rc"]), None)
    bad = failed or next((c for c in sel if not c["identical"]), None)
    return {
        "rc": failed["rc"] if failed else 0,
        "identical": all(c["identical"] for c in sel),
        "stderr": f"{bad['name']}: {bad['stderr']}" if bad else "",
    }


def _fs_check(stack, mp, dev, fstype, options):
    """Unmount, check the filesystem read-only, and mount it again at the same mountpoint.

    The remount keeps the mount that Stack.teardown() expects to undo."""
    out = {"tool": "xfs_repair -n" if fstype == "xfs" else "e2fsck -fn"}
    r = stack.sh(["umount", mp], check=False)
    if r.returncode:
        out["skipped"] = f"umount failed: {r.stderr.strip()[-200:]}"
        return out
    try:
        cmd = ["xfs_repair", "-n", dev] if fstype == "xfs" else ["e2fsck", "-fn", dev]
        c = stack.sh(cmd, check=False, timeout=1800)
        out.update(rc=c.returncode, tail=(c.stdout + c.stderr).strip()[-400:])
    finally:
        stack.sh(["mount", "-t", fstype] + (["-o", options] if options else []) + [dev, mp])
    return out


def _journey(mp, cfg, members, dev, jcfg, env=None):
    """What a user does on a mounted volume, plus the synthetic battery as a cross-check.

    jcfg: stack (the Stack that mounted it), fstype, options (mount options, if any) and capped
    (smoke-size dataset at any scale). Returns the battery's summaries, with the dataset copies
    in the keys _judge() reads for aiscp (``aiscp_auto``, ``aiscp_fastpath_strict``,
    ``roundtrip_strict``) and the per-file detail under ``journey``.
    """
    spec = _dataset_spec(cfg, jcfg.get("capped", False))
    reduced = not _dataset_fits(mp, spec, cfg)
    if reduced:
        spec = _dataset_spec(cfg, True)
    d = os.path.join(mp, "hftest-journey")
    files = _make_dataset(os.path.join(d, "src"), spec)
    big = max(files, key=lambda f: f["size"])
    out = _battery(mp, cfg, members, env=env)

    before = _counters(members)
    default = _copy_dataset(files, os.path.join(d, "default"), "auto", env)
    out["journey_member_io"] = _delta(before, _counters(members))
    strict = _copy_dataset(files, os.path.join(d, "strict"), "fastpath_strict", env)
    compat = _copy_dataset([big], os.path.join(d, "compat"), "compat", env)
    for src, copies in ((files, default), (files, strict), ([big], compat)):
        _verify_copies(src, copies)

    out["aiscp_auto"] = _aggregate(default)
    # Sizes that are not a multiple of 4 KiB are judged separately (see _judge_journey).
    out["aiscp_fastpath_strict"] = _aggregate(strict, only_aligned=True)
    big_strict = next(c for c in strict if c["name"] == big["name"])
    if big_strict["rc"] == 0 and os.path.exists(big_strict["dst"]):
        out["aiscp_fastpath_strict"]["md5"] = {
            "src": _md5(big["path"]),
            "dst": _md5(big_strict["dst"]),
        }
    rv = examples.run(
        "roundtrip-verify",
        [os.path.join(d, "rv-created.bin"), os.path.join(d, "rv-copied.bin")],
        mode="fastpath_strict",
        env=env,
    )
    out["roundtrip_strict"] = {
        "rc": rv["rc"],
        "ok": rv["ok"],
        "tail": (rv["stdout"] + rv["stderr"])[-300:],
    }

    out["fs_check"] = _fs_check(jcfg["stack"], mp, dev, jcfg["fstype"], jcfg.get("options"))
    if not out["fs_check"].get("skipped"):
        for f, c in zip(files, default, strict=False):
            if c["identical"]:
                c["after_remount_identical"] = os.path.getsize(c["dst"]) == f["size"] and _sha(c["dst"]) == f["sha256"]
    out["journey"] = {
        "reduced": reduced,
        "dataset": [{k: f[k] for k in ("name", "size", "sha256")} for f in files],
        "default": default,
        "strict": strict,
        "compat": compat,
    }
    return out


def _calls(c):
    return c["fastpath_calls"]["read_calls"] + c["fastpath_calls"]["write_calls"]


def _judge_journey(rec, io, verdicts, measured, jcfg, expect):  # noqa: C901
    """Rules for the user journey, on top of _judge() (which sees the dataset copies as its
    aiscp results): corrupt or untidy copies, a fastpath that was never tried, members that were
    never written, a filesystem that fails its check, and copies that change after a remount."""
    j = io["journey"]
    if j["reduced"]:
        rec.finding("not enough free space for full-scale copies: the dataset used smoke sizes")

    strict_ok = io["aiscp_fastpath_strict"]["identical"]
    odd, other = [], []
    for c in j["strict"]:
        if c["rc"] == 0 and not c["identical"]:
            rec.regression(
                f"strict aiscp of {c['name']} ({c['size']} bytes) exited 0 but the copy "
                f"differs from the source (copy is {c['dst_size']} bytes)"
            )
        elif c["rc"] and not _aligned(c["size"]) and strict_ok:
            (odd if UNALIGNED_READ_ERROR in c["stderr"] else other).append(c)
    if odd and not _REPORTED["unaligned"]:
        _REPORTED["unaligned"] = True
        rec.finding(
            "(reported once per run, not repeated for the other volumes) "
            f"strict aiscp stops with hipFile error {UNALIGNED_READ_ERROR} for files whose size "
            f"is not a multiple of {ALIGN} bytes ({[c['name'] for c in odd]}) although it copied "
            "the block-aligned files on the fastpath: its final read starts at the unaligned "
            "offset equal to the file size, and hipFile documents that the fastpath does not "
            "take unaligned requests (strict mode fails, default mode falls back), so this is "
            "the expected behaviour"
        )
    if other:
        rec.finding(
            f"strict aiscp of {[c['name'] for c in other]} failed, but not with the unaligned-read "
            f"error {UNALIGNED_READ_ERROR}, although it copied the block-aligned files on the "
            f"fastpath: {other[0]['stderr'][-200:]}"
        )

    for mode in ("default", "strict"):
        noisy = [c for c in j[mode] if c["rc"] == 0 and c["stderr"]]
        cut = [c["name"] for c in noisy if "truncate" in c["stderr"].lower()]
        if cut:
            rec.regression(
                f"{mode}-mode aiscp exited 0 but could not truncate the copy to the source size " f"for {cut}"
            )
        rest = [c["name"] for c in noisy if c["name"] not in cut]
        if rest:
            rec.finding(f"{mode}-mode aiscp exited 0 with output on stderr for {rest}")

    inst = verdicts["installed_root"]["row"] if verdicts else None
    if inst and inst["hipfile_bool"] is True and measured:
        idle = [c["name"] for c in j["default"] if c["size"] and c["rc"] == 0 and not _calls(c)]
        if idle:
            rec.regression(
                "ais-check reports the volume capable and strict-mode I/O ran on the fastpath, "
                f"but default-mode aiscp never called the fastpath for {idle}"
            )
    forced = [c["name"] for c in j["compat"] if _calls(c)]
    if forced:
        rec.regression(f"forced-POSIX aiscp still called the fastpath for {forced}")

    if jcfg.get("members_reached") and len(io["members"]) > 1:
        idle = [n for n, d in io["journey_member_io"].items() if d["write_mib"] <= 0]
        if idle:
            rec.regression(f"the default-mode dataset copy never wrote to member(s) {idle}")

    fc = io["fs_check"]
    if fc.get("skipped"):
        rec.finding(f"filesystem check and remount skipped: {fc['skipped']}")
    else:
        if fc.get("rc"):
            rec.regression(f"{fc['tool']} found problems after the copies (rc {fc['rc']}): {fc['tail'][-200:]}")
        changed = [c["name"] for c in j["default"] if c.get("after_remount_identical") is False]
        if changed:
            rec.regression(f"after unmount and remount, the default-mode copies differ: {changed}")

    big = max(j["default"], key=lambda c: c["size"])
    base = next((c for c in j["compat"] if c["name"] == big["name"]), None)
    if base and big["rc"] == 0 and base["rc"] == 0:
        slow, fast = big["wall_s"], base["wall_s"]
        if _calls(big) and slow >= SLOW_FASTPATH * fast and slow - fast >= SLOW_COPY_MIN_S:
            rec.regression(
                f"default-mode aiscp of {big['name']} took {slow:.1f} s through the fastpath, "
                f"{slow / fast:.0f}x the {fast:.1f} s of the forced-POSIX copy"
            )
        if big["size"] >= 512 * MiB:
            label = expect["label"]
            for name, c in (("default", big), ("posix", base)):
                rec.kpi(
                    f"{label}_aiscp_{name}_gbps",
                    c["size"] / c["wall_s"] / 1e9,
                    "GB/s",
                    better="higher",
                )


def _user_vs_root(rec, verdicts):
    """Record, without failing, where ais-check run without root differs from the root run."""
    for user, root, tool in (
        ("installed_user", "installed_root", "installed"),
        ("next_user", "next_root", "newer"),
    ):
        u = verdicts.get(user, {}).get("row")
        r = verdicts.get(root, {}).get("row")
        if u and r and u["hipfile"] != r["hipfile"]:
            rec.finding(
                f"the {tool} ais-check reports HIPFILE {u['hipfile']!r} for this volume without "
                f"root and {r['hipfile']!r} as root"
            )


def _jcfg(stack, fstype="ext4", options=None, capped=False, members_reached=False, user_cmp=True):
    return {
        "stack": stack,
        "fstype": fstype,
        "options": options,
        "capped": capped,
        "members_reached": members_reached,
        "user_cmp": user_cmp,
    }


def _judge(rec, verdicts, io, expect):  # noqa: C901
    """Apply the suite rules to one stack; returns whether strict I/O ran on the fastpath.

    expect: label (KPI prefix), backing (ais-check BACKING), capable (the spec: True,
    False, or None when the scenario has no expectation here) and release_note (set when the
    installed release documents a different rule than the Storage Topology and Filesystem spec).
    """
    strict, default = io["strict"], io["default"]
    measured = _fastpath(strict)
    for mode in ("strict", "default"):
        if io[mode]["mismatches"]:
            rec.regression(f"{mode}-mode hipFile read returned wrong data " f"({io[mode]['mismatches']} bytes differ)")
    if default["errors"]:
        rec.regression(f"default-mode hipFile I/O failed: {_err(default['errors'])}")
    cp = io.get("aiscp_auto")
    if cp and not cp["identical"]:
        rec.regression(f"default-mode aiscp copy is not identical (rc {cp['rc']}): {cp['stderr'][-200:]}")
    scp, rv = io.get("aiscp_fastpath_strict"), io.get("roundtrip_strict")
    # A strict copy that exited 0 but differs from the source is reported by _judge_journey().
    if scp and scp["identical"] != measured and not (scp["rc"] == 0 and not scp["identical"]):
        rec.regression(
            f"strict aiscp {'succeeded' if scp['identical'] else 'failed'} (rc {scp['rc']}) "
            f"while strict hipFile I/O {'ran' if measured else 'did not run'} on the fastpath"
        )
    if rv and rv["ok"] != measured:
        rec.regression(
            f"strict roundtrip-verify {'passed' if rv['ok'] else 'failed'} (rc {rv['rc']}) "
            f"while strict hipFile I/O {'ran' if measured else 'did not run'} on the fastpath"
        )
    want, note = expect.get("capable"), expect.get("release_note")
    inst = nxt = None
    if verdicts is not None:
        inst = verdicts["installed_root"]["row"]
        nxt = verdicts.get("next_root", {}).get("row")
        if inst is None:
            rec.regression("ais-check -v does not list the test volume")
        elif expect.get("backing") and inst["backing"] != expect["backing"]:
            rec.regression(f"ais-check BACKING is {inst['backing']!r}, expected {expect['backing']!r}")
    iv = inst["hipfile_bool"] if inst else None
    nv = nxt["hipfile_bool"] if nxt else None
    same = f"; the newer ais-check reports HIPFILE {nxt['hipfile']!r} too" if nxt and nv == iv else ""
    covered = False
    if iv is True and not measured:
        rec.regression(
            "ais-check reports the volume hipFile-capable, but strict-mode I/O did not run on "
            f"the fastpath ({_why(strict)}){same}"
        )
        covered = True
    elif iv is False and measured:
        if nv is True and note:
            rec.finding(
                "the installed ais-check reports the volume not hipFile-capable, but strict-mode "
                f"I/O ran on the fastpath with correct data, as the newer ais-check predicts. {note}"
            )
        else:
            rec.regression(
                "hipFile ran strict-mode I/O on the fastpath (data verified) on a volume that "
                f"ais-check reports not hipFile-capable{same}"
                + (
                    "; the Storage Topology and Filesystem spec expects strict mode to fail here"
                    if want is False
                    else ""
                )
            )
        covered = True
    elif inst is not None and iv is None:
        rec.finding(f"ais-check (root) reports HIPFILE {inst['hipfile']!r} for the volume")
    if nv is not None and nv != measured and not (covered and nv == iv):
        rec.finding(
            f"the newer ais-check reports HIPFILE {nxt['hipfile']!r} (BACKING "
            f"{nxt['backing']}), but strict-mode I/O "
            f"{'ran' if measured else 'did not run'} on the fastpath on this host"
        )
    if want is not None and want != measured and not covered:
        text = (
            "The Storage Topology and Filesystem spec expects this stack to be "
            + ("hipFile-capable (fastpath)" if want else "not capable (strict mode fails)")
            + ", but strict-mode I/O "
            + ("ran on the fastpath" if measured else f"did not run on the fastpath ({_why(strict)})")
        )
        if note and iv == measured:
            rec.finding(f"{text}. {note}")
        else:
            rec.regression(text)
    comp = io.get("compat")
    if comp and not comp["errors"] and not default["errors"] and default["nvfs"] and not default["posix"]:
        for op in ("write", "read"):
            dv, cv = default[f"{op}_gbps"], comp[f"{op}_gbps"]
            if dv and cv and cv >= SLOW_FASTPATH * dv:
                rec.regression(
                    f"default mode sends {op}s to the fastpath at {dv:.2f} GB/s, {cv / dv:.0f}x "
                    f"slower than hipFile's POSIX path on the same volume ({cv:.2f} GB/s)"
                )
    calls = default.get("fastpath_calls") or {}
    attempts = calls.get("read_calls", 0) + calls.get("write_calls", 0)
    if comp and not comp["errors"] and not default["errors"] and default["posix"] and attempts:
        slow = [
            f"{op}s {default[f'{op}_gbps']:.2f} vs {comp[f'{op}_gbps']:.2f} GB/s"
            for op in ("write", "read")
            if default[f"{op}_gbps"] and (comp[f"{op}_gbps"] or 0) >= 2 * default[f"{op}_gbps"]
        ]
        rec.finding(
            f"default mode called the fastpath {attempts} times for {default['posix']} I/O calls "
            "and fell back to POSIX after each rejection"
            + (f"; slower than forced POSIX on the same volume: {', '.join(slow)}" if slow else "")
        )
    label = expect["label"]
    for op in ("read", "write"):
        if measured and strict[f"{op}_gbps"]:
            rec.kpi(f"{label}_strict_{op}_gbps", strict[f"{op}_gbps"], "GB/s", better="higher")
        if not default["errors"] and default[f"{op}_gbps"]:
            rec.kpi(f"{label}_default_{op}_gbps", default[f"{op}_gbps"], "GB/s", better="higher")
    return measured


def _run_case(rec, cfg, mp, dev, next_ais, expect, *, journey, as_user=False, env=None):
    """The user journey (``journey`` from _jcfg()) and the battery on one volume, then the rules."""
    members = _leaves(dev)
    rec.info("stack", {"device": dev, "mountpoint": mp, "members": members, "lsblk": _lsblk(dev)})
    verdicts = _verdicts(mp, next_ais, as_user=as_user)
    rec.info("ais_check", verdicts)
    io = _journey(mp, cfg, members, dev, journey, env=env)
    rec.info("io", io)
    measured = _judge(rec, verdicts, io, expect)
    _judge_journey(rec, io, verdicts, measured, journey, expect)
    if as_user and journey["user_cmp"]:
        _user_vs_root(rec, verdicts)
    return verdicts, io, measured


def _members_reached(rec, io, what, need_read=True):
    """Every member must have seen writes (and reads for striped layouts) during strict I/O."""
    idle = [n for n, d in io["member_io"].items() if d["write_mib"] <= 0 or (need_read and d["read_mib"] <= 0)]
    if idle:
        rec.regression(f"{what}: strict-mode fastpath I/O never reached member(s) {idle}")


def _sysfs(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def _wait(probe, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if probe():
            return True
        time.sleep(1)
    return False


def _md_scrub(md, timeout=1800):
    """MD 'check' over the whole array; mismatch_cnt in sectors, or None if it did not finish."""
    base = f"/sys/block/{os.path.basename(os.path.realpath(md))}/md"
    os.sync()
    # sync_speed_max is per array; the system-wide default (200 MB/s) would make this slow.
    storage.sudo(["sh", "-c", f"echo 5000000 > {base}/sync_speed_max; echo check > {base}/sync_action"])
    time.sleep(1)
    if not _wait(lambda: _sysfs(f"{base}/sync_action") == "idle", timeout):
        storage.sudo(["sh", "-c", f"echo idle > {base}/sync_action"], check=False)
        return None
    return int(_sysfs(f"{base}/mismatch_cnt", "0"))


def _lvm_scrub(lv, timeout=1800):
    """LVM RAID --syncaction check; raid_mismatch_count in sectors, or None if it failed."""
    os.sync()
    storage.sudo(["lvchange", "-y", "--maxrecoveryrate", "4G", lv], check=False)
    if storage.sudo(["lvchange", "--syncaction", "check", lv], check=False).returncode:
        return None

    def field(name):
        return storage.sudo(["lvs", "--noheadings", "-o", name, lv], check=False).stdout.strip()

    time.sleep(1)
    if not _wait(lambda: field("raid_sync_action") == "idle", timeout):
        return None
    return int(field("raid_mismatch_count") or 0)


def _redundancy(rec, what, scrub, dev, before):
    """Scrub after the I/O; copies or parity that disagree more than at creation are a regression."""
    after = scrub(dev)
    rec.info(
        "redundancy_check",
        {"mismatch_sectors_after_create": before, "mismatch_sectors_after_io": after},
    )
    if before is None or after is None:
        rec.finding(f"{what}: the RAID scrub did not complete, so redundancy was not verified")
        return
    if before:
        rec.finding(f"{what}: {before} sectors mismatched right after creation, before any I/O")
    if after > before:
        rec.regression(
            f"{what}: the RAID scrub after the I/O found {after} mismatched sectors ({before} "
            "right after creation): copies or parity disagree"
        )


def _boundary_io(rec, cfg, lv, boundary):
    """Strict hipFile I/O on the raw LV, straddling the end of its first segment."""
    size = cfg.scale(64 * MiB, 1 * GiB)
    off = boundary - size // 2
    members = _leaves(lv)
    before = _counters(members)
    s = _summ(_hfio(_rw_ops(lv, size, 3311, create=False, file_offset=off), "fastpath_strict", as_root=True))
    delta = _delta(before, _counters(members))
    rec.info("segment_boundary_io", {"offset": off, "size": size, "strict": s, "member_io": delta})
    if s["mismatches"]:
        rec.regression(f"strict I/O across the LV segment boundary returned wrong data ({s['mismatches']} bytes)")
    elif not _fastpath(s):
        rec.regression(f"strict I/O across the LV segment boundary did not run on the fastpath ({_why(s)})")
    else:
        idle = [n for n, d in delta.items() if d["write_mib"] <= 0 or d["read_mib"] <= 0]
        if idle:
            rec.regression(f"strict I/O across the LV segment boundary never reached {idle}")


def _mkfs_mount(stack, dev, fstype="ext4", options=None):
    stack.mkfs(dev, fstype)
    return stack.mount(dev, fstype=fstype, options=options)


def _parts(stack, devs, gib):
    return [stack.partition(d, [gib])[0] for d in devs]


# --------------------------------------------------------------------------- fixtures


# The full text is NEED_ARGS in conftest.py, which stops the run before any test starts; this
# short one only matters when the fixture is used without that conftest.py.
_NEED_ARGS = (
    "the NVMe scenarios cannot run: {missing}; see storage_topology/README.md, 'How to run' "
    "(--hf-allow-destructive and --hf-nvme-devices, or HFTEST_ALLOW_DESTRUCTIVE=1 and "
    "HFTEST_NVME_DEVICES)"
)


@pytest.fixture(scope="module")
def pool(cfg, request):
    """The allow-listed NVMe namespaces this module may destroy (claimed, locked, gated)."""
    # conftest.py stops the run before this point when an argument is missing; these checks keep
    # the fixture safe when it is used on its own. None of them skips: a skipped scenario would
    # let a run that tested nothing exit 0.
    if not request.config.getoption("--hf-allow-destructive"):
        pytest.fail(_NEED_ARGS.format(missing="--hf-allow-destructive is missing"), pytrace=False)
    if not cfg.nvme_devices:
        pytest.fail(_NEED_ARGS.format(missing="--hf-nvme-devices is missing or empty"), pytrace=False)
    if not sudo_ok():
        pytest.fail(
            "building block stacks needs passwordless sudo: `sudo -n true` must succeed "
            "for the user running the suite",
            pytrace=False,
        )
    p = storage.Pool(cfg.nvme_devices)
    claimed = p.claim()
    _note(
        "pool-claim",
        {
            "claimed": claimed,
            "identities": {n: storage.ns_identity(n) for n in claimed},
            "refused": p.refused,
        },
    )
    if not claimed:
        pytest.fail(
            "none of the drives in --hf-nvme-devices passed the storage safety gate, so nothing "
            f"can be tested: {p.refused}",
            pytrace=False,
        )
    yield p
    _note("pool-release", p.release())


def _devices(pool, n):
    """The first `n` claimed namespaces, wiped and discarded so that no earlier test's data
    is left on them (RAID arrays are built --assume-clean / --nosync on top)."""
    if len(pool.devices) < n:
        pytest.skip(f"needs {n} blank NVMe namespaces; the gate cleared {len(pool.devices)}")
    devs = [f"/dev/{d}" for d in pool.devices[:n]]
    for d in devs:
        storage.sudo(["wipefs", "--all", "--force", d], check=False)
        storage.sudo(["blkdiscard", "--force", d], timeout=3600)
    return devs


@pytest.fixture
def kmods():
    """Unloads, after the test, the fabrics modules the test loaded (if nothing uses them)."""
    before = set(os.listdir("/sys/module"))
    yield
    for m in ("nvme_loop", "nvmet_rdma", "nvmet", "nvme_rdma", "nvme_fabrics"):
        if m not in before and os.path.isdir(f"/sys/module/{m}"):
            storage.sudo(["modprobe", "-r", m], check=False)


@pytest.fixture
def stack(request):
    # MD keeps "homehost:name" in 32 bytes, so device names stay short: a hash of the test id.
    s = storage.Stack(tag="s" + hashlib.sha1(request.node.nodeid.encode(), usedforsecurity=False).hexdigest()[:6])
    rec_name = request.node.name
    yield s
    errors = s.teardown()
    _note(f"stack-{rec_name}", {"tag": s.tag, "commands": s.log, "teardown_errors": errors})
    if errors:
        pytest.fail(f"block stack teardown failed: {errors}")


@pytest.fixture(scope="session")
def next_ais(request):
    path = request.config.getoption("--hf-next-ais-check")
    return path if path and os.path.isfile(path) else None


@pytest.fixture(scope="module", autouse=True)
def _next_ais_identity(request, next_ais, env_info):
    """Record which newer ais-check (if any) the verdicts are compared with.

    It goes to the summary.md header (through env_info), because the rules change when a newer
    ais-check is used: a regression becomes a finding where it agrees with the measurement.
    """
    info = {"path": next_ais}
    if next_ais:
        r = subprocess.run(
            ["git", "-C", os.path.dirname(next_ais), "log", "-1", "--format=%H %cs"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        info["commit"] = r.stdout.strip() or None
    asked = request.config.getoption("--hf-next-ais-check")
    if next_ais:
        env_info["newer_ais_check"] = f"{next_ais} (commit {info['commit'] or 'unknown'})"
    elif asked:
        env_info["newer_ais_check"] = f"not used: {asked} does not exist"
    else:
        env_info["newer_ais_check"] = "not used"
    _note("next-ais-check", info)


# --------------------------------------------------------------------------- HF-STO-01/02


@pytest.mark.scenario("HF-STO-01")
@pytest.mark.p1
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
def test_ext4_ordered_on_nvme(pool, stack, cfg, next_ais, rec):
    """ext4 data=ordered on a whole local NVMe namespace: fastpath, hashes match."""
    (dev,) = _devices(pool, 1)
    mp = _mkfs_mount(stack, dev, "ext4")
    verdicts, _io, _m = _run_case(
        rec,
        cfg,
        mp,
        dev,
        next_ais,
        {"label": "ext4", "backing": "nvme", "capable": True},
        as_user=True,
        journey=_jcfg(stack, "ext4"),
    )
    row = verdicts["installed_root"]["row"]
    if row and row["fstype"] != "ext4 (ordered)":
        rec.regression(f"ais-check FSTYPE is {row['fstype']!r}, expected 'ext4 (ordered)'")


@pytest.mark.scenario("HF-STO-02")
@pytest.mark.p1
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
def test_xfs_on_nvme(pool, stack, cfg, next_ais, rec):
    """XFS on a whole local NVMe namespace: fastpath, hashes match."""
    (dev,) = _devices(pool, 1)
    mp = _mkfs_mount(stack, dev, "xfs")
    _run_case(
        rec,
        cfg,
        mp,
        dev,
        next_ais,
        {"label": "xfs", "backing": "nvme", "capable": True},
        as_user=True,
        journey=_jcfg(stack, "xfs"),
    )


# --------------------------------------------------------------------------- HF-STO-03


@pytest.mark.scenario("HF-STO-03")
@pytest.mark.p2
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
@pytest.mark.parametrize("data_mode", ["journal", "writeback"])
def test_ext4_non_ordered_journal(pool, stack, cfg, next_ais, rec, data_mode):
    """ext4 data=journal / data=writeback: not capable, strict fails, default falls back."""
    (dev,) = _devices(pool, 1)
    mp = _mkfs_mount(stack, dev, "ext4", options=f"data={data_mode}")
    verdicts, _io, _m = _run_case(
        rec,
        cfg,
        mp,
        dev,
        next_ais,
        {"label": f"ext4_{data_mode}", "backing": "nvme", "capable": False},
        journey=_jcfg(stack, "ext4", options=f"data={data_mode}"),
    )
    row = verdicts["installed_root"]["row"]
    if row and row["fstype"] != f"ext4 ({data_mode})":
        rec.regression(f"ais-check FSTYPE is {row['fstype']!r}, expected 'ext4 ({data_mode})'")


# --------------------------------------------------------------------------- HF-STO-04


@pytest.mark.scenario("HF-STO-04")
@pytest.mark.p1
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
def test_raw_nvme_block_device(pool, cfg, scratch, rec):
    """O_DIRECT hipFile I/O on /dev/nvmeXn1 itself, at two offsets: fastpath, data intact."""
    (dev,) = _devices(pool, 1)
    fio = shutil.which("fio")
    engines = ""
    if fio:
        engines = subprocess.run([fio, "--enghelp"], capture_output=True, text=True, timeout=60).stdout
    rec.info("fio", {"path": fio, "libhipfile_engine": "libhipfile" in engines})
    size = cfg.scale(64 * MiB, 1 * GiB)
    ops = _rw_ops(dev, size, 3401, create=False) + _rw_ops(dev, size, 3402, create=False, file_offset=1 * GiB)
    members = _leaves(dev)
    before = _counters(members)
    strict = _hfio(ops, "fastpath_strict", as_root=True)
    member_io = _delta(before, _counters(members))
    log = os.path.join(scratch, "default.calls.jsonl")
    auto = _hfio(
        _rw_ops(dev, size, 3403, create=False, file_offset=2 * GiB),
        "auto",
        fault.env("off", log=log),
        as_root=True,
    )
    io = {
        "size": size,
        "members": members,
        "member_io": member_io,
        "strict": _summ(strict, n_ops=4),
        "default": dict(_summ(auto), fastpath_calls=fault.totals(log)),
    }
    rec.info("stack", {"device": dev, "lsblk": _lsblk(dev)})
    rec.info("io", io)
    if not fio or "libhipfile" not in engines:
        rec.info(
            "driver",
            "fio with a libhipfile engine is not installed here; the hfio worker issues the "
            "same O_DIRECT hipFileWrite/hipFileRead calls on the block device",
        )
    _judge(rec, None, io, {"label": "raw_nvme", "capable": True})


# --------------------------------------------------------------------------- HF-STO-05/06/07


@pytest.mark.scenario("HF-STO-05")
@pytest.mark.p1
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
@pytest.mark.parametrize("layout", ["linear", "striped"])
def test_lvm_on_nvme(pool, stack, cfg, next_ais, rec, layout):
    """LVM linear (spanning both PVs) and 2-way striped LV on NVMe: lvm, capable, fastpath."""
    devs = _devices(pool, 2)
    gib = cfg.opt("--hf-member-gib")
    vg = stack.vg(devs)
    if layout == "striped":
        lv = stack.lv(vg, size=f"{2 * gib}G", stripes=2, stripe_kb=64)
    else:
        lv = stack.lv(vg, size="1G", pvs=[devs[0]])
        stack.sh(["lvextend", "-y", "-L", f"+{2 * gib - 1}G", lv, devs[1]])
        _boundary_io(rec, cfg, lv, 1 * GiB)
    mp = _mkfs_mount(stack, lv, "ext4")
    _v, io, measured = _run_case(
        rec,
        cfg,
        mp,
        lv,
        next_ais,
        {"label": f"lvm_{layout}", "backing": "lvm", "capable": True},
        as_user=True,
        journey=_jcfg(stack, "ext4", members_reached=layout == "striped"),
    )
    if layout == "striped" and measured:
        _members_reached(rec, io, "striped LV")


@pytest.mark.scenario("HF-STO-06")
@pytest.mark.p2
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
@pytest.mark.parametrize("level", ["raid1", "raid10"])
def test_lvm_raid_mirror(pool, stack, cfg, next_ais, rec, level):
    """LVM raid1 / raid10 LV: capable as root, 'unverified' without root, fastpath used."""
    devs = _devices(pool, 2 if level == "raid1" else 4)
    gib = cfg.opt("--hf-member-gib")
    vg = stack.vg(devs)
    lv = stack.lv(vg, size=f"{gib}G", lvtype=level, mirrors=1, stripes=2 if level == "raid10" else None)
    before = _lvm_scrub(lv)
    mp = _mkfs_mount(stack, lv, "ext4")
    verdicts, io, measured = _run_case(
        rec,
        cfg,
        mp,
        lv,
        next_ais,
        {"label": f"lvm_{level}", "backing": "lvm", "capable": True},
        as_user=True,
        journey=_jcfg(stack, "ext4", members_reached=True, user_cmp=False),
    )
    if measured:
        _members_reached(rec, io, f"LVM {level} LV", need_read=False)
    _redundancy(rec, f"LVM {level} LV", _lvm_scrub, lv, before)
    for key, tool in (("installed_user", "installed ais-check"), ("next_user", "newer ais-check")):
        row = verdicts.get(key, {}).get("row")
        if row and row["hipfile"] != "unverified":
            rec.finding(
                f"the {tool} run without root reports HIPFILE {row['hipfile']!r} for an LVM "
                f"{level} LV; the Storage Topology and Filesystem spec expects 'unverified', "
                "because classifying a RAID LV needs the root-only device-mapper table"
            )


@pytest.mark.scenario("HF-STO-07")
@pytest.mark.p2
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
def test_lvm_parity_raid(pool, stack, cfg, next_ais, rec):
    """LVM raid5 LV: reported not capable, strict copy fails, default falls back."""
    devs = _devices(pool, 3)
    vg = stack.vg(devs)
    size = f"{cfg.opt('--hf-member-gib')}G"
    try:
        lv = stack.lv(vg, size=size, lvtype="raid5", stripes=2, extra=["--nosync"])
        rec.info("raid5_sync", "created with --nosync")
    except storage.StorageError as e:
        rec.info("raid5_sync", f"--nosync refused ({str(e)[-200:]}); waiting for the initial sync")
        lv = stack.lv(vg, size=size, lvtype="raid5", stripes=2)
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            r = storage.sudo(["lvs", "--noheadings", "-o", "sync_percent", lv], check=False)
            if r.stdout.strip().startswith("100"):
                break
            time.sleep(5)
    before = _lvm_scrub(lv)
    mp = _mkfs_mount(stack, lv, "ext4")
    _run_case(
        rec,
        cfg,
        mp,
        lv,
        next_ais,
        {"label": "lvm_raid5", "backing": "lvm", "capable": False, "release_note": LVM_PARITY_NOTE},
        journey=_jcfg(stack, "ext4", capped=True),
    )
    _redundancy(rec, "LVM raid5 LV", _lvm_scrub, lv, before)


# --------------------------------------------------------------------------- HF-STO-08/09


MD_MEMBERS = {"linear": 2, "0": 3, "1": 2, "10": 4, "5": 3, "6": 4}


@pytest.mark.scenario("HF-STO-08")
@pytest.mark.p1
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
@pytest.mark.parametrize("level", ["linear", "0", "1", "10"])
def test_md_passthrough_raid(pool, stack, cfg, next_ais, rec, level):
    """MD linear / RAID0 / RAID1 / RAID10 on NVMe: md, capable, fastpath on every member."""
    if level == "linear":
        storage.sudo(["modprobe", "linear"], check=False)
        with open("/proc/mdstat") as f:
            if "[linear]" not in f.readline():
                pytest.skip(
                    f"kernel {os.uname().release} has no md linear personality "
                    "(CONFIG_MD_LINEAR is not set; Linux 6.8 removed it)"
                )
    devs = _devices(pool, MD_MEMBERS[level])
    md = stack.md(level, _parts(stack, devs, cfg.opt("--hf-member-gib")))
    before = _md_scrub(md) if level in ("1", "10") else None
    mp = _mkfs_mount(stack, md, "ext4")
    name = "md_linear" if level == "linear" else f"md_raid{level}"
    _v, io, measured = _run_case(
        rec,
        cfg,
        mp,
        md,
        next_ais,
        {"label": name, "backing": "md", "capable": True, "release_note": MD_NOTE},
        as_user=True,
        journey=_jcfg(stack, "ext4", members_reached=level in ("0", "1", "10")),
    )
    if measured and level != "linear":
        _members_reached(rec, io, f"MD {name}", need_read=level == "0")
    if level in ("1", "10"):
        _redundancy(rec, f"MD {name}", _md_scrub, md, before)


@pytest.mark.scenario("HF-STO-09")
@pytest.mark.p2
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
@pytest.mark.parametrize("level", ["5", "6"])
def test_md_parity_raid(pool, stack, cfg, next_ais, rec, level):
    """MD RAID5 / RAID6 on NVMe: not capable, fallback only."""
    devs = _devices(pool, MD_MEMBERS[level])
    md = stack.md(level, _parts(stack, devs, cfg.opt("--hf-member-gib")))
    before = _md_scrub(md)
    mp = _mkfs_mount(stack, md, "ext4")
    _run_case(
        rec,
        cfg,
        mp,
        md,
        next_ais,
        {"label": f"md_raid{level}", "backing": "md", "capable": False},
        journey=_jcfg(stack, "ext4", capped=True),
    )
    _redundancy(rec, f"MD RAID{level}", _md_scrub, md, before)


# --------------------------------------------------------------------------- HF-STO-12


@pytest.mark.scenario("HF-STO-12")
@pytest.mark.p2
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
def test_interposing_layer(pool, stack, cfg, next_ais, rec):
    """dm-crypt over an NVMe partition: not capable, strict copy fails."""
    (dev,) = _devices(pool, 1)
    part = stack.partition(dev, [cfg.opt("--hf-member-gib")])[0]
    top = stack.crypt(part)
    mp = _mkfs_mount(stack, top, "ext4")
    _run_case(
        rec,
        cfg,
        mp,
        top,
        next_ais,
        {"label": "crypt", "backing": "crypt", "capable": False},
        journey=_jcfg(stack, "ext4", capped=True),
    )


# --------------------------------------------------------------------------- HF-STO-13


def _rdma_target(cfg):
    """(local address for the nvmet-rdma target, why there is none, ``rdma link show`` lines).

    ``--hf-nvmeof-traddr`` is used as given. Otherwise the target listens on the IPv4 address of
    the first ACTIVE RDMA link. Without either, the reason is returned and the test is skipped.
    """
    links = None
    if shutil.which("rdma"):
        out = subprocess.run(["rdma", "link", "show"], capture_output=True, text=True, timeout=60).stdout
        links = out.strip().splitlines()
    given = cfg.opt("--hf-nvmeof-traddr")
    if given:
        return given, None, links
    if links is None:
        return (
            None,
            "the `rdma` tool (iproute2) is not installed, so no RDMA port can be found",
            None,
        )
    for line in links:
        m = re.search(r"state ACTIVE .*netdev (\S+)", line)
        if not m:
            continue
        addr = subprocess.run(
            ["ip", "-4", "-o", "addr", "show", "dev", m.group(1)], capture_output=True, text=True, timeout=60
        ).stdout
        a = re.search(r"inet (\d+\.\d+\.\d+\.\d+)", addr)
        if a:
            return a.group(1), None, links
    return None, "no RDMA link is ACTIVE with an IPv4 address (`rdma link show`)", links


def _modules_missing(names):
    """The kernel modules among `names` that modprobe cannot find (a dry run, no loading)."""
    return [m for m in names if storage.sudo(["modprobe", "-n", "-q", m], check=False).returncode]


@pytest.mark.scenario("HF-STO-13")
@pytest.mark.p2
@pytest.mark.destructive
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.medium
@pytest.mark.needs_fastpath
def test_nvme_over_fabrics(pool, kmods, stack, cfg, next_ais, rec):
    """NVMe-oF namespace over RDMA (nvmet-rdma target, connected from this host) with ext4.

    Skipped, before any drive is touched, when there is no RDMA port to export on or the RDMA
    NVMe-oF modules are missing. The nvme-loop transport has no PCIe device behind it and is not
    a substitute.
    """
    traddr, why, links = _rdma_target(cfg)
    if links is not None:
        rec.info("rdma_links", links)
    if not traddr:
        pytest.skip(f"NVMe-oF over RDMA needs an RDMA port: {why}; pass --hf-nvmeof-traddr ADDR")
    missing = _modules_missing(["nvmet_rdma", "nvme_rdma"])
    if missing:
        pytest.skip(f"NVMe-oF over RDMA needs the kernel modules {missing}, which are not available")
    (dev,) = _devices(pool, 1)
    part = stack.partition(dev, [cfg.opt("--hf-member-gib")])[0]
    ns = stack.nvmet_export(part, transport="rdma", traddr=traddr)
    ctrl = os.path.basename(os.path.realpath(f"/sys/class/block/{os.path.basename(ns)}/device"))
    rec.info("fabrics_namespace", {"device": ns, "transport": "rdma", "controller": ctrl})
    mp = _mkfs_mount(stack, ns, "ext4")
    _v, io, _measured = _run_case(
        rec,
        cfg,
        mp,
        ns,
        next_ais,
        {"label": "nvmeof_rdma", "backing": "nvme", "capable": True},
        journey=_jcfg(stack, "ext4", capped=True),
    )
    md5 = (io.get("aiscp_fastpath_strict") or {}).get("md5")
    rec.info("strict_copy_md5", md5)
    if md5 and md5["src"] != md5["dst"]:
        rec.regression(f"strict aiscp over NVMe-oF: md5 {md5['dst']} != source {md5['src']}")

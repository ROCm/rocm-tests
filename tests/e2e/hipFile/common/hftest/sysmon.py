# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host health signals for system tests: kernel log, PCIe AER, temperatures, NVMe SMART.

``python3 -m hftest.sysmon smart nvme1`` prints one controller's SMART log as JSON; the
harness runs it through sudo because /dev/nvmeX is root-only.
"""

import ctypes
import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

KERNEL_PATTERNS = re.compile(
    r"(BUG:|Oops|general protection|Call Trace|kernel BUG|"
    r"amdgpu.*(error|fault|timeout|hang|reset|failed)|kfd.*(error|fail)|"
    r"nvme.*(timeout|abort|reset|I/O error|failed)|AER:|p2pdma.*(fail|error)|"
    r"blk_update_request|Buffer I/O error|I/O error, dev|EXT4-fs error|XFS.*(error|corrupt)|"
    r"md/raid.*(fail|error)|device-mapper.*(error|fail)|hung_task|blocked for more than)",
    re.IGNORECASE,
)


def dmesg_lines():
    for cmd in (["dmesg"], ["sudo", "-n", "dmesg"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            if out.returncode == 0:
                return out.stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


BOUNDARY_CONTEXT = 20  # lines before the boundary that must also match


class KernelLogWatch:
    """Collect kernel log lines matching KERNEL_PATTERNS that appear after start()."""

    def __init__(self, patterns=KERNEL_PATTERNS):
        self.patterns = patterns
        self.before = None

    def start(self):
        self.before = dmesg_lines()
        return self

    @property
    def available(self):
        return self.before is not None

    def new_lines(self, matching=True):
        if self.before is None:
            return []
        after = dmesg_lines() or []
        new = self._after_boundary(after)
        return [ln for ln in new if self.patterns.search(ln)] if matching else new

    def _after_boundary(self, after):
        """The lines of `after` that were not in the log at start().

        The boundary is the last line seen at start(). The same text can appear again later
        (repeated driver messages), so a copy is chosen by the lines before it. If that still
        does not pick exactly one copy, the earliest one is used: a line can then be reported
        twice, but a new line is never dropped.
        """
        if not self.before:
            return after
        last = self.before[-1]
        cands = [i for i, ln in enumerate(after) if ln == last]
        if not cands:
            return after  # the boundary has rolled out of the log buffer: report everything
        if len(cands) > 1:
            tail = self.before[-BOUNDARY_CONTEXT:]
            k = len(tail)
            matched = [i for i in cands if i >= k - 1 and after[i - k + 1 : i + 1] == tail]
            cands = matched if len(matched) == 1 else cands[:1]
        return after[cands[0] + 1 :]


def aer_counters():
    """{bdf: {"correctable": n, "fatal": n, "nonfatal": n}} from sysfs TOTAL_ERR_* lines."""
    out = {}
    for dev in glob.glob("/sys/bus/pci/devices/*"):
        d = {}
        for kind in ("correctable", "fatal", "nonfatal"):
            path = os.path.join(dev, f"aer_dev_{kind}")
            try:
                with open(path) as f:
                    for line in f:
                        if line.startswith("TOTAL_ERR"):
                            d[kind] = int(line.split()[-1])
            except OSError:
                continue
        if d:
            out[os.path.basename(dev)] = d
    return out


def aer_delta(before, after):
    delta = {}
    for bdf, counts in after.items():
        for kind, v in counts.items():
            dv = v - before.get(bdf, {}).get(kind, 0)
            if dv:
                delta.setdefault(bdf, {})[kind] = dv
    return delta


def _read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def nvme_temps():
    out = {}
    for c in sorted(glob.glob("/sys/class/nvme/nvme*")):
        t = None
        for p in glob.glob(os.path.join(c, "hwmon*", "temp1_input")):
            t = _read_int(p)
        if t is not None:
            out[os.path.basename(c)] = t / 1000.0
    return out


def gpu_temps():
    """{card: {label: degC}} for amdgpu hwmon sensors."""
    out = {}
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        if "-" in os.path.basename(card):
            continue
        hw = glob.glob(os.path.join(card, "device", "hwmon", "hwmon*"))
        if not hw:
            continue
        try:
            with open(os.path.join(hw[0], "name")) as f:
                if f.read().strip() != "amdgpu":
                    continue
        except OSError:
            continue
        temps = {}
        for inp in glob.glob(os.path.join(hw[0], "temp*_input")):
            label_path = inp.replace("_input", "_label")
            label = os.path.basename(inp)
            if os.path.exists(label_path):
                with open(label_path) as f:
                    label = f.read().strip()
            v = _read_int(inp)
            if v is not None:
                temps[label] = v / 1000.0
        if temps:
            out[os.path.basename(card)] = temps
    return out


class _NvmePassthru(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("rsvd1", ctypes.c_uint16),
        ("nsid", ctypes.c_uint32),
        ("cdw2", ctypes.c_uint32),
        ("cdw3", ctypes.c_uint32),
        ("metadata", ctypes.c_uint64),
        ("addr", ctypes.c_uint64),
        ("metadata_len", ctypes.c_uint32),
        ("data_len", ctypes.c_uint32),
        ("cdw10", ctypes.c_uint32),
        ("cdw11", ctypes.c_uint32),
        ("cdw12", ctypes.c_uint32),
        ("cdw13", ctypes.c_uint32),
        ("cdw14", ctypes.c_uint32),
        ("cdw15", ctypes.c_uint32),
        ("timeout_ms", ctypes.c_uint32),
        ("result", ctypes.c_uint32),
    ]


NVME_IOCTL_ADMIN_CMD = 0xC0484E41


def _admin(ctrl, cmd):
    """Issue an admin passthrough command; a non-zero NVMe completion status raises."""
    fd = os.open(f"/dev/{ctrl}", os.O_RDONLY)
    try:
        status = fcntl.ioctl(fd, NVME_IOCTL_ADMIN_CMD, cmd, True)
    finally:
        os.close(fd)
    if status:
        raise OSError(f"{ctrl}: NVMe admin opcode 0x{cmd.opcode:02x} failed, status 0x{status:x}")


_SMART_FIELDS_128 = {
    "data_units_read": 32,
    "data_units_written": 48,
    "host_read_commands": 64,
    "host_write_commands": 80,
    "controller_busy_time_min": 96,
    "power_cycles": 112,
    "power_on_hours": 128,
    "unsafe_shutdowns": 144,
    "media_errors": 160,
    "num_err_log_entries": 176,
}


def smart_log_local(ctrl):
    """SMART / Health log (LID 0x02) via the NVMe admin passthrough ioctl (needs root)."""
    buf = (ctypes.c_uint8 * 512)()
    cmd = _NvmePassthru()
    cmd.opcode = 0x02
    cmd.nsid = 0xFFFFFFFF
    cmd.addr = ctypes.addressof(buf)
    cmd.data_len = 512
    cmd.cdw10 = (127 << 16) | 0x02
    cmd.timeout_ms = 10000
    _admin(ctrl, cmd)
    raw = bytes(buf)
    out = {
        "critical_warning": raw[0],
        "temperature_c": int.from_bytes(raw[1:3], "little") - 273,
        "available_spare_pct": raw[3],
        "spare_threshold_pct": raw[4],
        "percent_used": raw[5],
    }
    for name, off in _SMART_FIELDS_128.items():
        end = off + 16
        out[name] = int.from_bytes(raw[off:end], "little")
    return out


def identify_ns_local(ctrl, nsid=1):
    """Identify Namespace (CNS 0): size, capacity and utilisation in LBAs and bytes (needs root)."""
    buf = (ctypes.c_uint8 * 4096)()
    cmd = _NvmePassthru()
    cmd.opcode = 0x06
    cmd.nsid = nsid
    cmd.addr = ctypes.addressof(buf)
    cmd.data_len = 4096
    cmd.timeout_ms = 10000
    _admin(ctrl, cmd)
    raw = bytes(buf)
    nsze, ncap, nuse = (int.from_bytes(raw[o:][:8], "little") for o in (0, 8, 16))
    if nsze == 0:
        raise OSError(f"{ctrl}: Identify Namespace {nsid} returned an empty namespace")
    flbas = raw[26] & 0x0F
    lbads = raw[128 + 4 * flbas + 2]
    lba = 1 << lbads if lbads else 512
    return {
        "nsze": nsze,
        "ncap": ncap,
        "nuse": nuse,
        "lba_bytes": lba,
        "nuse_bytes": nuse * lba,
        "size_bytes": nsze * lba,
    }


def _as_root(sub, *args):
    if os.geteuid() == 0:
        return {"smart": smart_log_local, "idns": identify_ns_local}[sub](*args)
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = ["sudo", "-n", "env", f"PYTHONPATH={pkg_root}", sys.executable, "-m", "hftest.sysmon"]
    out = subprocess.run([*cmd, sub, *map(str, args)], capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise RuntimeError(f"{sub}{args} failed: {out.stderr.strip()}")
    return json.loads(out.stdout)


def smart_log(ctrl):
    """SMART log for `ctrl` (e.g. 'nvme1'); escalates through sudo when not root."""
    return _as_root("smart", ctrl)


def identify_ns(ctrl, nsid=1):
    return _as_root("idns", ctrl, nsid)


def smart_delta(before, after):
    return {k: after[k] - before.get(k, 0) for k in after if isinstance(after[k], int)}


def kernel_stacks(pid, samples=5, interval_s=0.2, top=12):
    """Kernel stacks of every thread of `pid`, sampled `samples` times (root reads
    /proc/<pid>/task/<tid>/stack; escalates through sudo). Returns {"samples", "stacks",
    "frames", "innermost"}: each [frame, n] counts the sampled thread stacks that contain the
    frame (innermost: with it on top). None when the stacks cannot be read."""
    script = f'for t in /proc/{int(pid)}/task/*; do echo ==; cat "$t/stack"; done'
    cmd = ["sh", "-c", script] if os.geteuid() == 0 else ["sudo", "-n", "sh", "-c", script]
    frames, inner, stacks = {}, {}, 0
    for i in range(samples):
        if i:
            time.sleep(interval_s)
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        if out.returncode and not out.stdout:
            return None
        for block in out.stdout.split("==")[1:]:
            names = [
                re.sub(r"^\[<[0-9a-f]+>\]\s*|\+0x[0-9a-f]+/0x[0-9a-f]+", "", ln).strip()
                for ln in block.strip().splitlines()
            ]
            names = [n for n in names if n]
            if not names:
                continue
            stacks += 1
            inner[names[0]] = inner.get(names[0], 0) + 1
            for n in set(names):
                frames[n] = frames.get(n, 0) + 1

    def ranked(d):
        return [list(kv) for kv in sorted(d.items(), key=lambda kv: -kv[1])[:top]]

    return {
        "samples": samples,
        "stacks": stacks,
        "frames": ranked(frames),
        "innermost": ranked(inner),
    }


class Sampler:
    """Background sampler of temperatures (and optional callables) for long-running tests."""

    def __init__(self, interval_s=5.0, extra=None):
        self.interval_s = interval_s
        self.extra = extra or {}
        self.samples = []
        self._stop = threading.Event()
        self._t = None

    def _loop(self):
        while not self._stop.is_set():
            s = {"t": time.time(), "nvme_c": nvme_temps(), "gpu_c": gpu_temps()}
            for name, fn in self.extra.items():
                try:
                    s[name] = fn()
                except Exception as e:
                    s[name] = f"error: {e}"
            self.samples.append(s)
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join(timeout=30)

    def max_temps(self):
        nv, gp = {}, {}
        for s in self.samples:
            for k, v in s["nvme_c"].items():
                nv[k] = max(nv.get(k, v), v)
            for card, temps in s["gpu_c"].items():
                for label, v in temps.items():
                    key = f"{card}:{label}"
                    gp[key] = max(gp.get(key, v), v)
        return {"nvme_max_c": nv, "gpu_max_c": gp}


def _main(argv):
    if len(argv) == 2 and argv[0] == "smart":
        print(json.dumps(smart_log_local(argv[1])))
        return 0
    if len(argv) == 3 and argv[0] == "idns":
        print(json.dumps(identify_ns_local(argv[1], int(argv[2]))))
        return 0
    print("usage: python3 -m hftest.sysmon smart <nvmeX> | idns <nvmeX> <nsid>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))

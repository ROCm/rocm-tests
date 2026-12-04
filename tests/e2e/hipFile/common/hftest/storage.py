# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Block-stack builder for storage-topology scenarios, guarded by a data-safety gate.

A device is only ever modified when ALL of the following hold:

1. The operator listed it explicitly (``--hf-nvme-devices`` / ``HFTEST_NVME_DEVICES``,
   by kernel name such as ``nvme1n1`` or by serial number).
2. It is a whole NVMe namespace with no partitions, holders, mounts, or swap use.
3. It is pristine: no on-disk signatures (``wipefs --no-act``), all-zero at sampled
   offsets, and NVMe namespace utilisation (NUSE) below ``NUSE_LIMIT_BYTES``. This is
   checked on every claim; an earlier claim never exempts a drive, because someone may
   have stored data on it since. The one allowance: SSDs deallocate discarded blocks in
   the background, so a namespace this harness wiped and discarded itself may still
   report up to the NUSE recorded right after that release (writes would raise it).
4. No other hftest session holds it. ``Pool.claim()`` takes an exclusive per-namespace
   lock before the checks and keeps it until ``Pool.release()``.

Claims are keyed by namespace identity (controller serial, NSID and WWID), so a device
rename after reboot can never redirect a claim or a release to another drive.

Everything created is recorded in a LIFO undo list. ``Pool.release()`` re-checks the
identity, then wipes signatures and discards the namespace, returning the drive to the
state it was found in, and records the NUSE it reports afterwards.
"""

import contextlib
import fcntl
import getpass
import glob
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time

from . import sysmon

CLAIMS_PATH = os.environ.get("HFTEST_NVME_CLAIMS", f"/var/tmp/hftest-nvme-claims-{getpass.getuser()}.json")
LOCK_DIR = os.environ.get("HFTEST_NVME_LOCK_DIR", "/var/tmp")
NUSE_LIMIT_BYTES = 1 << 30
SAMPLE_POINTS = 16
MOUNT_ROOT = os.environ.get("HFTEST_MOUNT_ROOT", f"/mnt/hftest-{getpass.getuser()}")
PREFIX = "hft"


class UnsafeDevice(RuntimeError):  # noqa: N818
    pass


class StorageError(RuntimeError):
    pass


def _read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def sudo(cmd, check=True, timeout=900, input_=None, env=None):
    full = list(cmd) if os.geteuid() == 0 else ["sudo", "-n", *list(cmd)]
    run_env = dict(os.environ, LVM_SUPPRESS_FD_WARNINGS="1")
    run_env.update(env or {})
    r = subprocess.run(full, capture_output=True, text=True, timeout=timeout, input=input_, env=run_env)
    if check and r.returncode:
        raise StorageError(f"{' '.join(full)} failed rc={r.returncode}: {r.stderr.strip() or r.stdout.strip()}")
    return r


def udev_settle():
    sudo(["udevadm", "settle", "--timeout=60"], check=False)


def serial_of(name):
    ctrl = re.sub(r"n\d+$", "", name)
    return (_read(f"/sys/class/nvme/{ctrl}/serial") or "").strip()


def ns_identity(name):
    """Identity of one namespace: controller serial, NSID and WWID (EUI-64/NGUID/UUID)."""
    nsid = _read(f"/sys/block/{name}/nsid") or name.rsplit("n", 1)[-1]
    return f"{serial_of(name)}/ns{nsid}/{_read(f'/sys/block/{name}/wwid') or ''}"


def name_for(spec):
    """Resolve a kernel name or a controller serial to the current namespace name."""
    if os.path.exists(f"/sys/block/{spec}"):
        return spec
    for c in glob.glob("/sys/class/nvme/nvme*"):
        if (_read(os.path.join(c, "serial")) or "").strip() == spec:
            ns = sorted(
                os.path.basename(n)
                for n in glob.glob(os.path.join(c, os.path.basename(c) + "n*"))
                if "p" not in os.path.basename(n)[5:]
            )
            if len(ns) > 1:
                raise UnsafeDevice(f"{spec}: controller has namespaces {ns}; list one by name")
            if ns:
                return ns[0]
    raise UnsafeDevice(f"{spec}: no such NVMe namespace or serial")


def _lock_file(identity):
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return os.path.join(LOCK_DIR, f"hftest-nvme-{digest}.lock")


def _try_lock(identity):
    """Exclusive non-blocking lock on one namespace; returns an fd, or None if held elsewhere."""
    path = _lock_file(identity)
    try:
        # World-readable: another user's session opens this lock read-only to flock it.
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except PermissionError:
        fd = os.open(path, os.O_RDONLY)  # created by another user; flock works read-only
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    with contextlib.suppress(OSError):
        os.ftruncate(fd, 0)
        os.write(fd, f"{getpass.getuser()} pid={os.getpid()} {identity}\n".encode())
    return fd


def _unlock(fd):
    with contextlib.suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def lock_holder(identity):
    """Contents of the lock file if another process holds the lock, else None (read-only)."""
    try:
        fd = os.open(_lock_file(identity), os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return _read(_lock_file(identity), "unknown holder")
    _unlock(fd)
    return None


def _mount_sources():
    out = set()
    for line in (_read("/proc/mounts", "") or "").splitlines():
        src = line.split()[0]
        if src.startswith("/dev/"):
            out.add(os.path.basename(os.path.realpath(src)))
    for line in (_read("/proc/swaps", "") or "").splitlines()[1:]:
        out.add(os.path.basename(os.path.realpath(line.split()[0])))
    return out


def _root_backing():
    """Kernel names of every block device underneath '/' (never touchable)."""
    return backing("/")


def backing(path):
    """Kernel names of the block devices underneath the filesystem holding ``path``."""
    st = os.stat(path)
    start = os.path.realpath(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
    seen, stack = set(), [start]
    while stack:
        node = stack.pop()
        name = os.path.basename(node)
        if name in seen:
            continue
        seen.add(name)
        parent = os.path.dirname(node)
        if os.path.exists(os.path.join(parent, "dev")) and os.path.basename(parent) != "block":
            stack.append(parent)
        for s in glob.glob(os.path.join(node, "slaves", "*")):
            stack.append(os.path.realpath(s))
    return seen


def _zero_sample(name, size_bytes):
    step = size_bytes // SAMPLE_POINTS
    for i in range(SAMPLE_POINTS):
        off_mib = (step * i) >> 20
        r = subprocess.run(
            (["sudo", "-n"] if os.geteuid() else [])
            + [
                "dd",
                f"if=/dev/{name}",
                "bs=1M",
                "count=1",
                f"skip={off_mib}",
                "iflag=direct",
                "status=none",
            ],
            capture_output=True,
            timeout=120,
        )
        if r.returncode or r.stdout.strip(b"\0"):
            return False
    return True


def inspect(name):
    """Facts the gate decides on (read-only)."""
    sysb = f"/sys/block/{name}"
    info = {"name": name, "exists": os.path.isdir(sysb)}
    if not info["exists"]:
        return info
    ctrl = re.sub(r"n\d+$", "", name)
    info["serial"] = serial_of(name)
    info["is_nvme_ns"] = bool(re.match(r"^nvme\d+n\d+$", name)) and os.path.isdir(f"/sys/class/nvme/{ctrl}")
    info["size_bytes"] = int(_read(f"{sysb}/size", "0")) * 512
    info["partitions"] = sorted(os.path.basename(p) for p in glob.glob(f"{sysb}/{name}p*"))
    info["holders"] = sorted(os.listdir(f"{sysb}/holders"))
    used = _mount_sources()
    info["mounted"] = sorted({name, *info["partitions"]} & used)
    info["backs_root"] = name in _root_backing() or bool(set(info["partitions"]) & _root_backing())
    sig = sudo(["wipefs", "--no-act", "--noheadings", f"/dev/{name}"], check=False)
    info["signatures"] = [ln for ln in sig.stdout.splitlines() if ln.strip()]
    try:
        nsid = int(name.rsplit("n", 1)[1])
        idns = sysmon.identify_ns(ctrl, nsid)
        info["nuse_bytes"] = idns["nuse_bytes"]
    except Exception as e:
        info["nuse_bytes"] = None
        info["nuse_error"] = str(e)
    return info


def load_claims():
    try:
        with open(CLAIMS_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_claims(claims):
    tmp = CLAIMS_PATH + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(claims, f, indent=2)
    os.replace(tmp, CLAIMS_PATH)


@contextlib.contextmanager
def _claims_txn():
    """Serialised read-modify-write of the claims file; yields the dict to modify."""
    fd = os.open(CLAIMS_PATH + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        claims = load_claims()
        yield claims
        _save_claims(claims)
    finally:
        _unlock(fd)


def _allowed_names(allowed):
    out = set()
    for a in allowed:
        with contextlib.suppress(UnsafeDevice):
            out.add(name_for(a))
    return out


def gate(name, allowed, locked=False):  # noqa: C901
    """Return (ok, reasons, info) for destructive use of `name` (read-only).

    ``locked`` says the caller already holds the namespace lock (``Pool.claim``).
    """
    info = inspect(name)
    reasons = []
    if not info["exists"]:
        return False, ["device does not exist"], info
    info["identity"] = ns_identity(name)
    if not locked:
        holder = lock_holder(info["identity"])
        if holder:
            reasons.append(f"in use by another hftest session ({holder})")
    if name not in _allowed_names(allowed):
        reasons.append("not in the operator allow-list (--hf-nvme-devices)")
    if not info["is_nvme_ns"]:
        reasons.append("not a whole NVMe namespace")
    if info["backs_root"]:
        reasons.append("backs the root filesystem")
    if info["partitions"]:
        reasons.append(f"has partitions {info['partitions']}")
    if info["mounted"]:
        reasons.append(f"mounted/swap: {info['mounted']}")
    foreign = [h for h in info["holders"] if not _ours(h)]
    if foreign:
        reasons.append(f"held by {foreign}")
    earlier = load_claims().get(info["identity"])
    info["claimed_before"] = earlier
    released = earlier if earlier and earlier.get("released_at") else None
    limit = NUSE_LIMIT_BYTES
    if released and released.get("nuse_after_release") is not None:
        limit = max(limit, int(released["nuse_after_release"]))
    info["nuse_limit_bytes"] = limit
    if info["signatures"]:
        hint = (
            f" (an hftest session claimed it at {earlier.get('claimed_at')} and did not release "
            "it; clear it by hand only after confirming the structures are yours)"
            if earlier and not released
            else ""
        )
        reasons.append(f"has on-disk signatures {info['signatures']}{hint}")
    if info["nuse_bytes"] is None:
        reasons.append(f"cannot read namespace utilisation: {info.get('nuse_error')}")
    elif info["nuse_bytes"] > limit:
        why = " (what it reported right after hftest released it)" if limit > NUSE_LIMIT_BYTES else ""
        reasons.append(
            f"namespace has {info['nuse_bytes'] >> 20} MiB allocated (limit "
            f"{limit >> 20} MiB{why}): may hold someone's data"
        )
    if not reasons and not _zero_sample(name, info["size_bytes"]):
        reasons.append("sampled blocks are not all zero")
    return not reasons, reasons, info


def _ours(holder):
    """Holders created by this harness (md/dm devices named with the hft_ prefix)."""
    if (_read(f"/sys/block/{holder}/dm/name", "") or "").startswith(PREFIX + "_"):
        return True
    return any(os.path.basename(os.path.realpath(link)) == holder for link in glob.glob(f"/dev/md/{PREFIX}_*"))


class Pool:
    """The set of NVMe namespaces this session may destroy."""

    def __init__(self, allowed):
        self.allowed = [a for a in allowed if a]
        self.devices = []
        self.refused = {}
        self._held = {}

    def claim(self, want=None):
        """Lock, gate and claim allow-listed namespaces; returns the claimed names."""
        for spec in self.allowed:
            if want and len(self.devices) >= want:
                break
            try:
                name = name_for(spec)
            except UnsafeDevice as e:
                self.refused[spec] = [str(e)]
                continue
            if name in self.devices:
                continue
            identity = ns_identity(name)
            fd = _try_lock(identity)
            if fd is None:
                self.refused[name] = [f"in use by another hftest session ({lock_holder(identity)})"]
                continue
            ok, reasons, _info = gate(name, self.allowed, locked=True)
            if not ok:
                _unlock(fd)
                self.refused[name] = reasons
                continue
            with _claims_txn() as claims:
                claims[identity] = {
                    "name": name,
                    "user": getpass.getuser(),
                    "pid": os.getpid(),
                    "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            self._held[name] = (identity, fd)
            self.devices.append(name)
        return list(self.devices)

    def release(self, discard=True):
        """Wipe signatures (and discard) on every claimed device; returns per-device notes."""
        notes = {}
        for name in list(self.devices):
            identity, fd = self._held[name]
            info = inspect(name)
            if ns_identity(name) != identity:
                notes[name] = f"left in place: {name} is now {ns_identity(name)}, not {identity}"
                continue
            if info["mounted"] or info["holders"] or info["partitions"]:
                notes[name] = f"left in place (still in use: {info})"
                continue
            wiped = sudo(["wipefs", "--all", "--force", f"/dev/{name}"], check=False).returncode == 0
            discarded = False
            if discard:
                r = sudo(["blkdiscard", "--force", f"/dev/{name}"], check=False, timeout=3600)
                discarded = r.returncode == 0
                notes[name] = "wiped+discarded" if discarded else f"wiped ({r.stderr})"
            else:
                notes[name] = "wiped"
            nuse = inspect(name).get("nuse_bytes") if wiped and discarded else None
            with _claims_txn() as claims:
                claims.pop(identity, None)
                if nuse is not None:
                    claims[identity] = {
                        "name": name,
                        "user": getpass.getuser(),
                        "released_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "nuse_after_release": nuse,
                    }
            _unlock(fd)
            del self._held[name]
            self.devices.remove(name)
        return notes


class Stack:
    """Builds block stacks / filesystems and undoes them in reverse order."""

    def __init__(self, tag="t"):
        self.tag = re.sub(r"[^A-Za-z0-9]", "", tag)[:20] or "t"
        self.undo = []
        self.log = []
        self._n = 0

    def _name(self, kind):
        self._n += 1
        return f"{PREFIX}_{self.tag}_{kind}{self._n}"

    def sh(self, cmd, check=True, timeout=900, input_=None):
        r = sudo(cmd, check=check, timeout=timeout, input_=input_)
        self.log.append({"cmd": cmd, "rc": r.returncode, "err": r.stderr.strip()[-500:]})
        return r

    def _push(self, desc, *cmds):
        self.undo.append((desc, [list(c) for c in cmds]))

    def partition(self, dev, sizes_gib):
        """GPT partitions of the given sizes; returns the partition device paths."""
        self.sh(["sgdisk", "--zap-all", dev])
        start = 1
        for i, size in enumerate(sizes_gib, 1):
            self.sh(["sgdisk", f"--new={i}:{start}MiB:+{size}GiB", dev])
            start += size * 1024
        self.sh(["partprobe", dev], check=False)
        udev_settle()
        self._push(f"zap {dev}", ["sgdisk", "--zap-all", dev], ["wipefs", "-a", "-f", dev])
        base = os.path.basename(dev)
        return [f"/dev/{base}p{i}" for i in range(1, len(sizes_gib) + 1)]

    def mkfs(self, dev, fstype, extra=()):
        cmd = {
            "ext4": [
                "mkfs.ext4",
                "-F",
                "-q",
                "-E",
                "nodiscard,lazy_itable_init=1,lazy_journal_init=1",
            ],
            "xfs": ["mkfs.xfs", "-f", "-q", "-K"],
            "btrfs": ["mkfs.btrfs", "-f", "-q", "-K"],
        }[fstype]
        self.sh(cmd + list(extra) + [dev], timeout=1800)
        self._push(f"wipefs {dev}", ["wipefs", "-a", "-f", dev])
        return dev

    def mount(self, dev, fstype=None, options=None, name=None, mountpoint=None):
        mp = mountpoint or os.path.join(MOUNT_ROOT, name or self._name("mnt"))
        self.sh(["mkdir", "-p", mp])
        cmd = ["mount"] + (["-t", fstype] if fstype else []) + (["-o", options] if options else [])
        self.sh([*cmd, dev, mp])
        self._push(f"umount {mp}", ["umount", mp], ["rmdir", mp])
        if fstype != "tmpfs":
            self.sh(["chown", f"{os.getuid()}:{os.getgid()}", mp])
        return mp

    def tmpfs(self, size="8G"):
        mp = os.path.join(MOUNT_ROOT, self._name("tmpfs"))
        self.sh(["mkdir", "-p", mp])
        self.sh(["mount", "-t", "tmpfs", "-o", f"size={size},mode=1777", "tmpfs", mp])
        self._push(f"umount {mp}", ["umount", mp], ["rmdir", mp])
        return mp

    def md(self, level, devices, chunk_kb=512, extra=()):
        name = self._name(f"md{level}")
        path = f"/dev/md/{name}"
        cmd = [
            "mdadm",
            "--create",
            path,
            "--run",
            "--quiet",
            f"--level={level}",
            f"--raid-devices={len(devices)}",
            "--metadata=1.2",
            "--homehost=hftest",
        ]
        if str(level) not in ("linear", "1"):
            cmd.append(f"--chunk={chunk_kb}")
        if str(level) not in ("0", "linear"):
            cmd += ["--assume-clean", "--bitmap=none"]
        try:
            self.sh(cmd + list(extra) + list(devices))
        except StorageError:
            # A failed --create can leave an inactive array holding the members.
            for dev in devices:
                hdir = f"/sys/class/block/{os.path.basename(os.path.realpath(dev))}/holders"
                for h in os.listdir(hdir) if os.path.isdir(hdir) else []:
                    if h.startswith("md"):
                        self.sh(["mdadm", "--stop", f"/dev/{h}"], check=False)
            self.sh(["mdadm", "--zero-superblock", *devices], check=False)
            raise
        udev_settle()
        real = os.path.realpath(path)
        self._push(
            f"stop {path}",
            ["mdadm", "--stop", real],
            ["mdadm", "--zero-superblock", *devices],
        )
        return real

    def vg(self, pvs):
        name = self._name("vg")
        self.sh(["pvcreate", "-ff", "-y", *pvs])
        self.sh(["vgcreate", "-y", name, *pvs])
        self._push(f"vgremove {name}", ["vgremove", "-ff", "-y", name], ["pvremove", "-ff", "-y", *pvs])
        return name

    def lv(
        self,
        vg,
        size="100%FREE",
        lvtype=None,
        stripes=None,
        stripe_kb=None,
        mirrors=None,
        pvs=(),
        extra=(),
    ):
        """Logical volume in `vg`, optionally placed on the given PVs; returns its device."""
        name = self._name("lv")
        cmd = ["lvcreate", "-y", "-W", "n", "-Z", "n", "-n", name]
        cmd += ["-l", size] if "%" in str(size) else ["-L", str(size)]
        if lvtype:
            cmd += ["--type", lvtype]
        if stripes:
            cmd += ["-i", str(stripes)]
        if stripe_kb:
            cmd += ["-I", str(stripe_kb)]
        if mirrors is not None:
            cmd += ["-m", str(mirrors)]
        if lvtype in ("raid1", "raid10"):
            cmd.append("--nosync")
        self.sh(cmd + list(extra) + [vg] + list(pvs))
        udev_settle()
        self._push(f"lvremove {vg}/{name}", ["lvremove", "-f", f"{vg}/{name}"])
        return f"/dev/{vg}/{name}"

    def crypt(self, dev):
        """Plain dm-crypt mapping with a throwaway random key (no on-disk header)."""
        name = self._name("crypt")
        fd, keyfile = tempfile.mkstemp(prefix="hft-key-")
        os.write(fd, os.urandom(64))
        os.close(fd)
        try:
            self.sh(
                [
                    "cryptsetup",
                    "open",
                    "--type",
                    "plain",
                    "--cipher",
                    "aes-xts-plain64",
                    "--key-size",
                    "512",
                    "--key-file",
                    keyfile,
                    dev,
                    name,
                ]
            )
        finally:
            os.unlink(keyfile)
        udev_settle()
        self._push(f"close {name}", ["cryptsetup", "close", name])
        return f"/dev/mapper/{name}"

    def mpath(self, dev, uuid_prefix="mpath"):
        """Single-path dm-multipath map; dm uuid prefix 'mpath-' as multipathd would create.

        A running multipathd takes over any map with that prefix (and reloads a single-path
        map it does not recognise with no paths), so pass another prefix on such hosts.
        """
        name = self._name("mpath")
        self.sh(["modprobe", "dm_multipath"], check=False)
        self.sh(["modprobe", "dm_round_robin"], check=False)
        sectors = int(self.sh(["blockdev", "--getsz", dev]).stdout.strip())
        st = os.stat(os.path.realpath(dev))
        majmin = f"{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}"
        table = f"0 {sectors} multipath 0 0 1 1 round-robin 0 1 1 {majmin} 1000"
        self.sh(["dmsetup", "create", name, "--uuid", f"{uuid_prefix}-{name}", "--table", table])
        udev_settle()
        self._push(f"remove {name}", ["dmsetup", "remove", "--retry", name])
        return f"/dev/mapper/{name}"

    def scsi_debug(self, size_mb=2048):
        """RAM-backed SCSI disk from the scsi_debug module (stands in for a SATA/SAS drive).

        Refuses when scsi_debug is already loaded, since that instance belongs to someone else.
        """
        if os.path.isdir("/sys/module/scsi_debug"):
            raise StorageError("scsi_debug is already loaded by someone else; not touching it")
        self.sh(["modprobe", "scsi_debug", f"dev_size_mb={size_mb}", "num_tgts=1", "max_luns=1"])
        self._push("unload scsi_debug", ["modprobe", "-r", "scsi_debug"])
        udev_settle()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            for d in sorted(glob.glob("/sys/block/sd*")):
                if (_read(os.path.join(d, "device", "model")) or "").strip() == "scsi_debug":
                    return f"/dev/{os.path.basename(d)}"
            time.sleep(0.5)
        raise StorageError("scsi_debug disk did not appear")

    def loop(self, backing_file, direct_io=True):
        r = self.sh(["losetup", "--find", "--show", f"--direct-io={'on' if direct_io else 'off'}", backing_file])
        dev = r.stdout.strip()
        self._push(f"detach {dev}", ["losetup", "-d", dev])
        return dev

    def nvmet_export(self, dev, transport="loop", traddr="127.0.0.1", trsvcid="4420"):
        """Export `dev` through the in-kernel NVMe target and connect to it locally.

        transport='loop' uses nvme-loop; 'rdma' needs an RDMA-capable interface at `traddr`.
        Returns the new host-side namespace device (e.g. /dev/nvme10n1).
        """
        nqn = f"nqn.2026-10.io.hftest:{self._name('nvmet')}"
        mods = ["nvmet", "nvme_loop"] if transport == "loop" else ["nvmet_rdma", "nvme_rdma"]
        for m in [*mods, "nvme_fabrics"]:
            self.sh(["modprobe", m])
        cfs = "/sys/kernel/config/nvmet"
        sub = f"{cfs}/subsystems/{nqn}"
        port_id = str(100 + self._n)
        port = f"{cfs}/ports/{port_id}"
        before = set(glob.glob("/sys/class/nvme/nvme*"))
        script = "\n".join(
            [
                "set -e",
                f"mkdir -p {sub}/namespaces/1",
                f"echo 1 > {sub}/attr_allow_any_host",
                f"echo -n {dev} > {sub}/namespaces/1/device_path",
                f"echo 1 > {sub}/namespaces/1/enable",
                f"mkdir -p {port}",
                f"echo {transport} > {port}/addr_trtype",
            ]
            + (
                [
                    f"echo ipv4 > {port}/addr_adrfam",
                    f"echo {traddr} > {port}/addr_traddr",
                    f"echo {trsvcid} > {port}/addr_trsvcid",
                ]
                if transport != "loop"
                else []
            )
            + [f"ln -s {sub} {port}/subsystems/{nqn}"]
        )
        self.sh(["sh", "-c", script])
        self._push(
            f"unexport {nqn}",
            ["rm", "-f", f"{port}/subsystems/{nqn}"],
            ["rmdir", port],
            ["sh", "-c", f"echo 0 > {sub}/namespaces/1/enable"],
            ["rmdir", f"{sub}/namespaces/1"],
            ["rmdir", sub],
        )
        opts = f"transport={transport},nqn={nqn}"
        if transport != "loop":
            opts += f",traddr={traddr},trsvcid={trsvcid}"
        self.sh(["sh", "-c", f"echo '{opts}' > /dev/nvme-fabrics"])
        deadline = time.monotonic() + 30
        ctrl = None
        while time.monotonic() < deadline and ctrl is None:
            for c in set(glob.glob("/sys/class/nvme/nvme*")) - before:
                if _read(os.path.join(c, "subsysnqn")) == nqn:
                    ctrl = os.path.basename(c)
            time.sleep(0.5)
        if not ctrl:
            raise StorageError(f"NVMe-oF ({transport}) controller for {nqn} did not appear")
        self.undo.append(
            (
                f"disconnect {ctrl}",
                [["sh", "-c", f"echo 1 > /sys/class/nvme/{ctrl}/delete_controller"]],
            )
        )
        udev_settle()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            for path in sorted(glob.glob(f"/sys/class/nvme/{ctrl}/nvme*n*")):
                name = os.path.basename(path)
                # With native NVMe multipath the controller holds a hidden per-path node
                # (nvme<subsys>c<ctrl>n<nsid>); I/O goes through the head node nvme<subsys>n<nsid>.
                m = re.match(r"^nvme(\d+)c\d+n(\d+)$", name)
                dev = f"/dev/nvme{m.group(1)}n{m.group(2)}" if m else f"/dev/{name}"
                if os.path.exists(dev):
                    return dev
            time.sleep(0.5)
        raise StorageError(f"no namespace block device appeared for {ctrl}")

    def teardown(self):
        errors = []
        while self.undo:
            desc, cmds = self.undo.pop()
            for cmd in cmds:
                for attempt in range(5):
                    r = sudo(cmd, check=False, timeout=600)
                    if r.returncode == 0:
                        break
                    if cmd[0] == "umount" and attempt == 3:
                        cmd = ["umount", "-l", cmd[-1]]
                    time.sleep(1 + attempt)
                else:
                    errors.append(f"{desc}: {' '.join(cmd)}: {r.stderr.strip()[-300:]}")
        udev_settle()
        return errors

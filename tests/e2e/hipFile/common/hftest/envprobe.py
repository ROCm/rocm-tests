# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host environment discovery (no GPU context needed): the dimensions every suite records."""

import glob
import json
import os
import platform
import re
import shutil
import subprocess

from . import hip


def _read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def _run(cmd, timeout=60):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.returncode, out.stdout
    except (OSError, subprocess.SubprocessError) as e:
        return None, str(e)


def os_release():
    info = {}
    text = _read("/etc/os-release", "")
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k] = v.strip().strip('"')
    return {
        "id": info.get("ID"),
        "version_id": info.get("VERSION_ID"),
        "pretty": info.get("PRETTY_NAME"),
        "kernel": platform.release(),
        "kernel_flavour": kernel_flavour(platform.release(), info),
    }


def kernel_flavour(release, osr=None):
    """GA vs HWE for Ubuntu; RHEL point release from the el tag; else 'other'."""
    osr = osr or {}
    if osr.get("ID") == "ubuntu":
        ga = {"22.04": "5.15", "24.04": "6.8", "20.04": "5.4"}.get(osr.get("VERSION_ID"))
        if ga:
            return "ga" if release.startswith(ga + ".") else "hwe"
    m = re.search(r"\.el(\d+)_(\d+)", release)
    if m:
        return f"rhel{m.group(1)}.{m.group(2)}"
    return "other"


# ROCm system requirements: these kernels report P2PDMA but must not use the fastpath
# because of a DMA-mapping memory-corruption bug.
KNOWN_BAD_KERNEL_TAGS = ("el9_8", "el10_2")


def known_bad_kernel(release=None):
    """The matching tag from KNOWN_BAD_KERNEL_TAGS for ``release`` (default: running kernel)."""
    release = release or platform.release()
    return next((t for t in KNOWN_BAD_KERNEL_TAGS if f".{t}" in release), None)


def kernel_config(option):
    """'y' / 'm' / 'n' / None for a kernel config option of the running kernel."""
    rel = platform.release()
    for path in (f"/boot/config-{rel}", f"/lib/modules/{rel}/build/.config"):
        text = _read(path)
        if text is None:
            continue
        m = re.search(rf"^{option}=(\S+)$", text, re.M)
        if m:
            return m.group(1)
        if f"# {option} is not set" in text:
            return "n"
    return None


def cmdline():
    return _read("/proc/cmdline", "")


def iommu_mode():
    c = cmdline()
    mode = "default"
    for tok in c.split():
        if tok.startswith(("iommu=", "amd_iommu=", "intel_iommu=")):
            mode = tok if mode == "default" else mode + " " + tok
    groups = len(glob.glob("/sys/kernel/iommu_groups/*"))
    return {"cmdline": mode, "iommu_groups": groups}


def rocm_info():
    return {
        "rocm_path": hip.ROCM_PATH,
        "rocm_version": _read(os.path.join(hip.ROCM_PATH, ".info", "version")),
        "amdgpu_version": _read("/sys/module/amdgpu/version"),
        "amdgpu_srcversion": _read("/sys/module/amdgpu/srcversion"),
        "hipfile_lib": os.path.realpath(os.path.join(hip.ROCM_PATH, "lib", "libhipfile.so")),
    }


def gpu_archs():
    """gfx targets of the installed GPUs as reported by amdgpu-arch / rocm_agent_enumerator."""
    for tool in (
        os.path.join(hip.ROCM_PATH, "llvm", "bin", "amdgpu-arch"),
        os.path.join(hip.ROCM_PATH, "bin", "rocm_agent_enumerator"),
        shutil.which("amdgpu-arch") or "",
    ):
        if tool and os.path.exists(tool):
            rc, out = _run([tool])
            archs = {a.strip() for a in (out or "").split() if a.strip().startswith("gfx")}
            archs.discard("gfx000")
            if rc == 0 and archs:
                return sorted(archs)
    return []


def _pci_numa(bdf):
    v = _read(f"/sys/bus/pci/devices/{bdf}/numa_node")
    return int(v) if v not in (None, "") else None


def pci_path(bdf):
    """Chain of PCI bridges from the root complex to the device."""
    real = os.path.realpath(f"/sys/bus/pci/devices/{bdf}")
    return [p for p in real.split("/") if re.match(r"^[0-9a-f]{4}:[0-9a-f]{2}:", p)]


def gpus():
    """amdgpu devices from sysfs (PF/VF, numa, PCI path, product name)."""
    out = []
    cards = [c for c in glob.glob("/sys/class/drm/card*") if re.match(r"^card\d+$", os.path.basename(c))]
    for card in sorted(cards, key=lambda p: int(os.path.basename(p)[4:])):
        dev = os.path.realpath(os.path.join(card, "device"))
        drv = os.path.basename(os.path.realpath(os.path.join(dev, "driver")))
        if drv != "amdgpu":
            continue
        bdf = os.path.basename(dev)
        out.append(
            {
                "card": os.path.basename(card),
                "bdf": bdf,
                "numa": _pci_numa(bdf),
                "device_id": _read(os.path.join(dev, "device")),
                "product": _read(os.path.join(dev, "product_name")),
                "vf": os.path.exists(os.path.join(dev, "physfn")),
                "sriov_numvfs": _read(os.path.join(dev, "sriov_numvfs")),
                "partition_mode": _read(os.path.join(dev, "current_compute_partition")),
                "memory_partition": _read(os.path.join(dev, "current_memory_partition")),
                "pci_path": pci_path(bdf),
                "unique_id": _read(os.path.join(dev, "unique_id")),
            }
        )
    return out


def nvme_controllers():
    out = []
    for c in sorted(glob.glob("/sys/class/nvme/nvme*")):
        name = os.path.basename(c)
        transport = _read(os.path.join(c, "transport"))
        addr = _read(os.path.join(c, "address"))
        bdf = None
        dev = os.path.realpath(os.path.join(c, "device"))
        if re.match(r"^[0-9a-f]{4}:", os.path.basename(dev)):
            bdf = os.path.basename(dev)
        namespaces = sorted(os.path.basename(n) for n in glob.glob(os.path.join(c, f"{name}n*")) if "p" not in n)
        out.append(
            {
                "ctrl": name,
                "model": (_read(os.path.join(c, "model")) or "").strip(),
                "serial": (_read(os.path.join(c, "serial")) or "").strip(),
                "firmware": (_read(os.path.join(c, "firmware_rev")) or "").strip(),
                "transport": transport,
                "address": addr,
                "bdf": bdf,
                "numa": _pci_numa(bdf) if bdf else None,
                "pci_path": pci_path(bdf) if bdf else [],
                "namespaces": namespaces,
            }
        )
    return out


def topology_relation(gpu, nvme):
    """'same-switch' | 'same-root-complex' | 'same-numa' | 'cross-numa' | 'unknown'."""
    gp, np_ = gpu.get("pci_path") or [], nvme.get("pci_path") or []
    if not gp or not np_:
        return "unknown"
    common = 0
    for a, b in zip(gp, np_, strict=False):
        if a != b:
            break
        common += 1
    if common >= 2:
        return "same-switch"
    if common == 1 or gp[0].split(":")[:2] == np_[0].split(":")[:2]:
        return "same-root-complex"
    if gpu.get("numa") is not None and gpu.get("numa") == nvme.get("numa"):
        return "same-numa"
    if gpu.get("numa") is not None and nvme.get("numa") is not None:
        return "cross-numa"
    return "unknown"


def block_devices():
    rc, out = _run(
        [
            "lsblk",
            "-J",
            "-b",
            "-o",
            "NAME,KNAME,TYPE,SIZE,FSTYPE,MOUNTPOINT,PKNAME,TRAN,ROTA,MODEL,SERIAL",
        ]
    )
    if rc != 0:
        return []
    return json.loads(out).get("blockdevices", [])


def mount_of(path):
    """findmnt info for the filesystem containing `path`."""
    rc, out = _run(["findmnt", "-J", "-T", path, "-o", "TARGET,SOURCE,FSTYPE,OPTIONS"])
    if rc != 0:
        return None
    fs = json.loads(out).get("filesystems", [])
    return fs[0] if fs else None


def environment_kind():
    """'container' | 'vm' | 'bare-metal' with the evidence used."""
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return {"kind": "container", "evidence": "container marker file"}
    cg = _read("/proc/1/cgroup", "")
    if re.search(r"(docker|kubepods|containerd|libpod)", cg):
        return {"kind": "container", "evidence": "cgroup"}
    if shutil.which("systemd-detect-virt"):
        rc, out = _run(["systemd-detect-virt"])
        if rc == 0 and out.strip() not in ("", "none"):
            return {"kind": "vm", "evidence": f"systemd-detect-virt={out.strip()}"}
    if "hypervisor" in _read("/proc/cpuinfo", ""):
        return {"kind": "vm", "evidence": "cpuinfo hypervisor flag"}
    return {"kind": "bare-metal", "evidence": "no container/hypervisor markers"}


def cpu_info():
    model = None
    for line in _read("/proc/cpuinfo", "").splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    nodes = len(glob.glob("/sys/devices/system/node/node[0-9]*"))
    return {"model": model, "cpus": os.cpu_count(), "numa_nodes": nodes}


def rdma_devices():
    out = []
    for d in sorted(glob.glob("/sys/class/infiniband/*")):
        ports = []
        for p in sorted(glob.glob(os.path.join(d, "ports", "*"))):
            ports.append(
                {
                    "port": os.path.basename(p),
                    "state": _read(os.path.join(p, "state")),
                    "link_layer": _read(os.path.join(p, "link_layer")),
                }
            )
        out.append({"name": os.path.basename(d), "ports": ports})
    return out


def snapshot():
    """Everything the environment-matrix suite records, in one JSON-friendly dict."""
    return {
        "os": os_release(),
        "cpu": cpu_info(),
        "environment": environment_kind(),
        "rocm": rocm_info(),
        "kernel_config": {
            k: kernel_config(k) for k in ("CONFIG_PCI_P2PDMA", "CONFIG_HSA_AMD_P2P", "CONFIG_DMABUF_MOVE_NOTIFY")
        },
        "iommu": iommu_mode(),
        "gpus": gpus(),
        "nvme": nvme_controllers(),
        "rdma": rdma_devices(),
    }

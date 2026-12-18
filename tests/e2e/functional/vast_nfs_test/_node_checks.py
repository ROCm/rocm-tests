# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
_node_checks.py -- Node probes shared by the VAST NFS + amdgpu tests.

``probe_node`` collects the kernel module facts of one node in a single shell round trip: the VAST NFS package,
the sunrpc/nfs modules on disk and in memory, the amdgpu module (version, ``depends``, the CRC it expects for
``rpc_clnt_iterate_for_each_xprt``), the CRC the installed sunrpc exports, AMD GPU PCI devices and the driver bound
to them, KFD GPU nodes, and the kernel log line that amdgpu leaves when it cannot resolve that symbol.

``predict_load`` uses the module-versioning data to predict whether amdgpu can load next to the installed sunrpc,
without loading anything. The modules are read from disk, so the prediction also holds for the next boot when the
installed amdgpu is newer than the loaded one.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import shlex

from tests.e2e.functional.vast_nfs_test._constants import FIXED_AMDGPU_VERSION, SUNRPC_SYMBOL

# Positional arguments: $1 = symbol, $2 = optional amdgpu.ko path (default: the one modprobe would load).
_PROBE_SCRIPT = r"""
sym=$1
amdgpu_ko=${2:-}
modprobe=$(command -v modprobe || echo /sbin/modprobe)
kv() { printf '%s=%s\n' "$1" "$2"; }
plain_ko() {
    case "$1" in
        *.zst) t=$(mktemp) && zstd -dcq "$1" > "$t" && echo "$t" ;;
        *.xz) t=$(mktemp) && xz -dc "$1" > "$t" && echo "$t" ;;
        *.gz) t=$(mktemp) && gzip -dc "$1" > "$t" && echo "$t" ;;
        *) echo "$1" ;;
    esac
}
# CRC that a module exports for a symbol: the value stored at __crc_<sym> inside its __kcrctab section.
export_crc() {
    ko=$1
    f=$(plain_ko "$ko") || return 0
    set -- $(readelf -sW "$f" 2>/dev/null | awk -v s="__crc_$2" '$8 == s {print $7, $2}')
    if [ $# -eq 2 ]; then
        off=$(readelf -SW "$f" 2>/dev/null | sed -E 's/^ *\[ *([0-9]+)\] /\1 /' | awk -v n="$1" '$1 == n {print $5}')
        [ -n "$off" ] && printf '0x%08x' "0x$(od -An -tx4 -j $((0x$off + 0x$2)) -N4 "$f" | tr -d ' ')"
    fi
    [ "$f" = "$ko" ] || rm -f "$f"
}

pkg=
s=$(dpkg-query -W -f='${db:Status-Abbrev}|${Version}' vastnfs-dkms 2>/dev/null)
case "$s" in ii*) pkg=${s#*|} ;; esac
[ -n "$pkg" ] || pkg=$(rpm -q --qf '%{VERSION}-%{RELEASE}' vastnfs 2>/dev/null | grep -v 'not installed')
kv vast_pkg "$pkg"

for m in sunrpc nfs; do
    kv ${m}_file "$(modinfo -F filename $m 2>/dev/null)"
    kv ${m}_file_srcversion "$(modinfo -F srcversion $m 2>/dev/null)"
    kv ${m}_loaded_srcversion "$(cat /sys/module/$m/srcversion 2>/dev/null)"
done
sunrpc_ko=$(modinfo -F filename sunrpc 2>/dev/null)
[ -r "$sunrpc_ko" ] && kv sunrpc_export_crc "$(export_crc "$sunrpc_ko" "$sym")"

kv amdgpu_candidate "$([ -n "$amdgpu_ko" ] && echo yes || echo no)"
[ -n "$amdgpu_ko" ] || amdgpu_ko=$(modinfo -F filename amdgpu 2>/dev/null)
kv amdgpu_file "$amdgpu_ko"
if [ -r "$amdgpu_ko" ]; then
    kv amdgpu_file_version "$(modinfo -F version "$amdgpu_ko" 2>/dev/null)"
    kv amdgpu_depends "$(modinfo -F depends "$amdgpu_ko" 2>/dev/null)"
    kv amdgpu_import_crc "$("$modprobe" --dump-modversions "$amdgpu_ko" 2>/dev/null |
        awk -v s="$sym" '$2 == s {print tolower($1)}')"
fi
kv amdgpu_loaded "$([ -d /sys/module/amdgpu ] && echo yes || echo no)"
kv amdgpu_loaded_version "$(cat /sys/module/amdgpu/version 2>/dev/null)"

pci=0
bound=0
for d in /sys/bus/pci/devices/*; do
    [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] || continue
    case "$(cat "$d/class" 2>/dev/null)" in 0x0300*|0x0380*|0x1200*) ;; *) continue ;; esac
    pci=$((pci + 1))
    [ "$(basename "$(readlink -f "$d/driver" 2>/dev/null)")" = amdgpu ] && bound=$((bound + 1))
done
kv pci_gpus "$pci"
kv amdgpu_bound_gpus "$bound"
k=0
for f in /sys/class/kfd/kfd/topology/nodes/*/gpu_id; do
    [ -r "$f" ] && [ "$(cat "$f")" != 0 ] && k=$((k + 1))
done
kv kfd_gpu_nodes "$k"

log=$(sudo -n dmesg 2>/dev/null || dmesg 2>/dev/null || journalctl -k -b 0 -q --no-pager 2>/dev/null)
kv kernel_log "$([ -n "$log" ] && echo readable || echo unreadable)"
kv symbol_error "$(printf '%s\n' "$log" |
    grep -o -m1 -E "amdgpu: (disagrees about version of symbol|Unknown symbol) $sym.*")"
kv vast_banner "$(printf '%s\n' "$log" | grep -o -E 'nfs-bundle: sunrpc loading.*' | tail -n1)"
exit 0
"""

_VERSION_TAIL_RE = re.compile(r"(\d{2})(\d{2})(\d{2})\d{2}")


def decode_amdgpu_version(raw: str) -> tuple[int, int, int] | None:
    """Return the amdgpu release encoded in a DKMS module version, e.g. ``7.2.3.31700100`` -> ``(31, 70, 1)``."""
    match = _VERSION_TAIL_RE.fullmatch(raw.strip().rsplit(".", 1)[-1])
    if match is None:
        return None
    major, minor, patch = (int(g) for g in match.groups())
    return major, minor, patch


def format_version(version: tuple[int, int, int] | None, raw: str) -> str:
    """Return ``31.70.1 (7.2.3.31700100)``, or the raw module version when it does not encode a release."""
    if version is None:
        return raw or "unknown (no module version, likely the in-tree driver)"
    return f"{'.'.join(map(str, version))} ({raw})"


def _out_of_tree(path: str) -> bool:
    return "/updates/" in path or "/extra/" in path


@dataclass(frozen=True)
class NodeFacts:
    """Kernel module and GPU facts of one node, as reported by ``probe_node``."""

    raw: dict[str, str]

    def get(self, key: str) -> str:
        """Return a probe value, or '' when the probe did not report it."""
        return self.raw.get(key, "")

    def count(self, key: str) -> int:
        """Return a numeric probe value, or 0 when it is missing."""
        value = self.get(key)
        return int(value) if value.isdigit() else 0

    @property
    def vast_installed(self) -> bool:
        """True when the VAST NFS package is installed or its sunrpc is the module modprobe resolves."""
        return bool(self.get("vast_pkg")) or (_out_of_tree(self.get("sunrpc_file")) and bool(self.get("vast_banner")))

    @property
    def sunrpc_kind(self) -> str:
        """``VAST/out-of-tree`` when sunrpc resolves under updates/ or extra/, else ``stock``."""
        return "VAST/out-of-tree" if _out_of_tree(self.get("sunrpc_file")) else "stock"

    @property
    def amdgpu_version(self) -> tuple[int, int, int] | None:
        """Release of the amdgpu module on disk, decoded from its module version."""
        return decode_amdgpu_version(self.get("amdgpu_file_version"))

    @property
    def amdgpu_version_text(self) -> str:
        """Human-readable release of the amdgpu module on disk."""
        return format_version(self.amdgpu_version, self.get("amdgpu_file_version"))

    @property
    def imports_sunrpc_symbol(self) -> bool:
        """True when amdgpu links against sunrpc (amdgpu 31.40.1 - 31.70.0)."""
        return "sunrpc" in self.get("amdgpu_depends").split(",") or bool(self.get("amdgpu_import_crc"))

    @property
    def all_gpus_bound(self) -> bool:
        """True when amdgpu is loaded and bound to every AMD GPU PCI device."""
        pci = self.count("pci_gpus")
        return self.get("amdgpu_loaded") == "yes" and pci > 0 and self.count("amdgpu_bound_gpus") == pci

    def report(self) -> str:
        """Multi-line summary used in assertion messages and logs."""
        loaded_version = self.get("amdgpu_loaded_version")
        lines = [
            f"VAST NFS package     : {self.get('vast_pkg') or 'not installed'}",
            f"sunrpc               : {self.get('sunrpc_file') or 'not found'} ({self.sunrpc_kind})",
            f"amdgpu on disk       : {self.get('amdgpu_file') or 'not found'}",
            f"amdgpu version       : {self.amdgpu_version_text}",
            f"amdgpu depends       : {self.get('amdgpu_depends') or '(none)'}",
            f"symbol CRC           : {SUNRPC_SYMBOL}: amdgpu expects "
            f"{self.get('amdgpu_import_crc') or '(not imported)'}, sunrpc exports "
            f"{self.get('sunrpc_export_crc') or '(unknown)'}",
            f"amdgpu loaded        : {self.get('amdgpu_loaded')}"
            + (f" (version {loaded_version})" if loaded_version else ""),
            f"GPUs bound to amdgpu : {self.count('amdgpu_bound_gpus')}/{self.count('pci_gpus')} PCI devices, "
            f"{self.count('kfd_gpu_nodes')} KFD GPU nodes",
        ]
        if self.get("symbol_error"):
            lines.append(f"kernel log           : {self.get('symbol_error')}")
        file_version = self.get("amdgpu_file_version")
        if self.get("amdgpu_candidate") != "yes" and loaded_version and file_version and loaded_version != file_version:
            lines.append("note                 : the loaded amdgpu differs from the one on disk; a reboot is pending")
        return "\n".join(lines)


@dataclass(frozen=True)
class LoadPrediction:
    """Whether amdgpu can load next to the installed sunrpc (``None`` when it cannot be determined)."""

    will_load: bool | None
    reason: str


def predict_load(facts: NodeFacts) -> LoadPrediction:
    """Predict whether the amdgpu module on disk loads next to the sunrpc module on disk."""
    kind = facts.sunrpc_kind
    if not facts.imports_sunrpc_symbol:
        return LoadPrediction(True, "amdgpu does not depend on sunrpc (fixed in 31.70.1)")
    expected = facts.get("amdgpu_import_crc")
    exported = facts.get("sunrpc_export_crc")
    if not expected:
        return LoadPrediction(None, "amdgpu depends on sunrpc, but its modversions list no CRC for " + SUNRPC_SYMBOL)
    if not exported:
        return LoadPrediction(
            None, f"could not read the {SUNRPC_SYMBOL} CRC exported by the {kind} sunrpc (readelf, od, zstd needed)"
        )
    if expected == exported:
        return LoadPrediction(True, f"amdgpu imports {SUNRPC_SYMBOL} and its CRC matches the {kind} sunrpc")
    return LoadPrediction(False, f"amdgpu expects {SUNRPC_SYMBOL} CRC {expected}, the {kind} sunrpc exports {exported}")


def has_sunrpc_fix(facts: NodeFacts) -> bool | None:
    """True when the amdgpu release is 31.70.1 or newer, False when older, None when it is not encoded."""
    version = facts.amdgpu_version
    return None if version is None else version >= FIXED_AMDGPU_VERSION


def probe_node(executor, amdgpu_ko: str | None = None, timeout: float = 120.0) -> NodeFacts:
    """Collect ``NodeFacts`` on the node behind *executor*; *amdgpu_ko* overrides the amdgpu module to inspect."""
    args = [SUNRPC_SYMBOL] + ([amdgpu_ko] if amdgpu_ko else [])
    cmd = f"bash -c {shlex.quote(_PROBE_SCRIPT)} probe " + " ".join(shlex.quote(a) for a in args)
    result = executor.run(cmd, timeout=timeout)
    assert result.ok, f"node probe failed (exit={result.exit_code}):\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
    raw: dict[str, str] = {}
    for line in result.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep and re.fullmatch(r"[a-z_]+", key):
            raw[key] = value.strip()
    return NodeFacts(raw)


# fstype, NFS client module identity and mount options of the filesystem holding a directory.
_MOUNT_INFO_SCRIPT = r"""
dir=$1
kv() { printf '%s=%s\n' "$1" "$2"; }
kv fstype "$(findmnt -n -o FSTYPE -T "$dir" 2>/dev/null)"
kv source "$(findmnt -n -o SOURCE -T "$dir" 2>/dev/null)"
kv options "$(findmnt -n -o OPTIONS -T "$dir" 2>/dev/null)"
kv nfs_file "$(modinfo -F filename nfs 2>/dev/null)"
kv nfs_file_srcversion "$(modinfo -F srcversion nfs 2>/dev/null)"
kv nfs_loaded_srcversion "$(cat /sys/module/nfs/srcversion 2>/dev/null)"
exit 0
"""


def nfs_mount_problem(executor, directory: str) -> tuple[str | None, dict[str, str]]:
    """Return ``(problem, info)``; *problem* is None when *directory* is on NFS served by the VAST NFS client."""
    cmd = f"bash -c {shlex.quote(_MOUNT_INFO_SCRIPT)} mountinfo {shlex.quote(directory)}"
    result = executor.run(cmd, timeout=60.0)
    info = dict(line.partition("=")[::2] for line in result.stdout.splitlines() if "=" in line)
    if info.get("fstype") not in ("nfs", "nfs4"):
        return f"{directory} is on {info.get('fstype') or 'an unknown filesystem'}, not NFS", info
    if not _out_of_tree(info.get("nfs_file", "")):
        return f"the nfs module resolves to {info.get('nfs_file')}, not the VAST NFS build", info
    if info.get("nfs_loaded_srcversion") != info.get("nfs_file_srcversion"):
        return (
            f"the loaded nfs module (srcversion {info.get('nfs_loaded_srcversion')}) is not the VAST build on disk "
            f"(srcversion {info.get('nfs_file_srcversion')}); reload the NFS modules or reboot",
            info,
        )
    return None, info

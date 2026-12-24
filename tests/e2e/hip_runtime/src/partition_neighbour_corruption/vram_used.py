"""Print used-VRAM bytes from `amd-smi metric --mem-usage --json` on stdin.

Exit 0 and one integer on stdout. Exit 2 when the payload has no used_vram
reading with a unit. A bare number is rejected so a missing unit cannot be
counted as bytes.
"""

import json
import sys

# amd-smi labels binary megabytes as MB. 192 GiB is reported as 196608 MB.
SCALE = {
    "B": 1,
    "KB": 1024,
    "MB": 1024**2,
    "GB": 1024**3,
    "TB": 1024**4,
    "KIB": 1024,
    "MIB": 1024**2,
    "GIB": 1024**3,
    "TIB": 1024**4,
}

_KEYS = ("used_vram", "USED_VRAM", "vram_used")


def as_bytes(node):
    if isinstance(node, str):
        parts = node.replace(",", "").split()
        if len(parts) != 2:
            return None
        try:
            value = float(parts[0])
        except ValueError:
            return None
        unit = parts[1].upper()
        if unit not in SCALE:
            return None
        return int(value * SCALE[unit])
    if isinstance(node, dict) and "value" in node and "unit" in node:
        try:
            value = float(node["value"])
        except (TypeError, ValueError):
            return None
        unit = str(node["unit"]).upper()
        if unit not in SCALE:
            return None
        return int(value * SCALE[unit])
    return None


def find_used(obj):
    if isinstance(obj, dict):
        for key in _KEYS:
            if key in obj:
                got = as_bytes(obj[key])
                if got is not None:
                    return got
        for value in obj.values():
            found = find_used(value)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = find_used(item)
            if found is not None:
                return found
    return None


def used_bytes(data, gpu_id):
    if gpu_id and isinstance(data, dict) and isinstance(data.get("gpu_data"), list):
        matched = [
            entry for entry in data["gpu_data"] if isinstance(entry, dict) and str(entry.get("gpu")) == str(gpu_id)
        ]
        if len(matched) == 1:
            data = matched[0]
        elif len(data["gpu_data"]) == 1:
            data = data["gpu_data"][0]
        else:
            return None
    return find_used(data)


def self_check():
    one_gib = 1024**3
    samples = [
        ({"mem_usage": {"used_vram": {"value": 1536, "unit": "MB"}}}, "", 1536 * 1024**2),
        ({"used_vram": "2 MiB"}, "", 2 * 1024**2),
        (
            {
                "gpu_data": [
                    {"gpu": 1, "mem_usage": {"used_vram": {"value": 9, "unit": "GB"}}},
                    {"gpu": 3, "mem_usage": {"used_vram": {"value": 4, "unit": "GB"}}},
                ]
            },
            "3",
            4 * one_gib,
        ),
    ]
    for payload, gpu, expect in samples:
        got = used_bytes(payload, gpu)
        if got != expect:
            print(f"self_check: {payload} gpu {gpu} -> {got}, expected {expect}")
            return 1
    if used_bytes({"used_vram": 8192}, "") is not None:
        print("self_check: bare number was accepted")
        return 1
    if used_bytes({"used_vram": {"value": 1}}, "") is not None:
        print("self_check: missing unit was accepted")
        return 1
    if used_bytes({"gpu_data": [{"gpu": 1}, {"gpu": 2}]}, "9") is not None:
        print("self_check: unknown gpu was accepted")
        return 1
    print("self_check: PASS")
    return 0


def main(argv):
    if len(argv) > 1 and argv[1] == "--self-check":
        return self_check()
    gpu_id = argv[1] if len(argv) > 1 else ""
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 2
    got = used_bytes(data, gpu_id)
    if got is None:
        return 2
    print(got)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Environment probe: versions, GPUs, and whether the scratch dir supports the fastpath."""

import os
import platform

from _common import gpu_verify, hf, hip, init, pattern, workerlib


def main(p):
    res = {
        "hipfile_version": ".".join(map(str, hf.version())),
        "kernel": platform.release(),
        "rocm_path": hip.ROCM_PATH,
    }
    hip.init()
    res["gpu_count"] = hip.device_count()
    res["hip_runtime_version"] = hip.runtime_version()
    res["gpu_name"] = hip.device_name(0) if res["gpu_count"] else None
    init()
    os.makedirs(p["scratch"], exist_ok=True)
    path = os.path.join(p["scratch"], f".probe-{os.getpid()}.bin")
    size = 4 << 20
    try:
        pattern.write_pattern_file(path, size, 11)
        with hf.Registered(path) as f, hf.DeviceBuffer(size, register=True) as b:
            n = hf.read(f.fh, b.ptr, size, 0)
            # A short read or wrong data is a failure to report, not a reason to skip fastpath tests.
            if n != size:
                res["integrity_error"] = f"the probe read returned {n} of {size} bytes ({path})"
            else:
                try:
                    gpu_verify(b.ptr, n, 0, 11, what="the probe read")
                except AssertionError as e:
                    res["integrity_error"] = f"{e} ({path})"
        s = hf.path_summary()
        res["fastpath_ok"] = s["n_nvfs_reads"] > 0 and s["n_posix_reads"] == 0 and "integrity_error" not in res
    except Exception as e:
        res["fastpath_ok"] = False
        res["fastpath_error"] = str(e)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    return res


if __name__ == "__main__":
    workerlib.run(main)

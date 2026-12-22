# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Profiler-relevant settings a framework environment (container image) applies before any profiler starts.

Run with the environment under test (a container's processes inherit the image's environment). Checks:
  - environment variables that change profiling: ROCPROFILER_QUEUE_INTERPOSITION=0 forces the legacy queue path in every
    profiled run (that path drops CU masks and stream priorities); AMD_LOG_LEVEL > 0 adds 10-22 us per launch to every
    run and inflates measured overhead; preset ROCP_TOOL_LIBRARIES / HSA_TOOLS_LIB / LD_PRELOAD tools;
    ROCPROFILER_REGISTER_ENABLED=0 disables every SDK tool; ROCP_TOOL_ATTACH; vLLM engine-profiler output presets
  - after `import torch` and GPU start-up (when torch is present): whether librocprofiler-sdk is loaded (Kineto loads it
    in every PyTorch process) and whether a loaded library exports rocprofiler_configure (keeps attach support off) -
    reported, not judged.
Judged: preset tool libraries (they change what users measure and no documentation describes them as a switch).
Reported as INFO, not defects: AMD_LOG_LEVEL > 0 (an image's choice; it adds 10-22 us per launch to baseline and
profiled runs alike, so overhead measurements must keep it identical in both), and documented switches an image may set
on purpose, ROCPROFILER_QUEUE_INTERPOSITION=0 (rocprofiler-sdk tool library environment documentation; its
consequence, CU masks and priorities dropped on the legacy path, is a known defect) and ROCPROFILER_REGISTER_ENABLED=0
(rocprofiler-register README: disables rocprofiler-register).

All HIP_*, HSA_* and DEBUG_HIP_* variables are listed (report only).

  python3 image_env.py <framework python>      PROFILER_TEST_IMAGE: label for the report
"""

import json
import os
import subprocess
import sys

from _driver_common import log, setup, verdict

TEST = setup("rpo_367_framework_image_profiler_env")
PY = sys.argv[1] if len(sys.argv) > 1 else sys.executable
KNOWN: dict = {}
INFO = {  # check: why it is reported, not judged
    "queue_interposition_off": "documented switch (rocprofiler-sdk tool library environment); the legacy path drops "
    "CU masks and priorities (a known defect)",
    "sdk_tools_disabled": "documented switch (rocprofiler-register README: disables rocprofiler-register)",
    "debug_logging_on": "image setting, not a profiler defect; keep AMD_LOG_LEVEL identical in baseline and profiled "
    "runs",
}

PROBE = r"""
import json, os, ctypes
res = {"torch": None}
try:
    import torch
    res["torch"] = torch.__version__
    if torch.cuda.is_available():
        torch.ones(1, device="cuda").sum().item()
        res["gpu"] = 1
except Exception as e:
    res["torch_error"] = type(e).__name__
libs = set()
with open("/proc/self/maps") as fh:
    for line in fh:
        p = line.split()[-1] if len(line.split()) >= 6 else ""
        if p.endswith(".so") or ".so." in p:
            libs.add(p)
res["sdk_loaded"] = sorted(l for l in libs if "librocprofiler-sdk.so" in l)
exp = []
for l in libs:
    try:
        h = ctypes.CDLL(l, mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
        getattr(h, "rocprofiler_configure")
        exp.append(l)
    except (OSError, AttributeError):
        pass
res["exports_rocprofiler_configure"] = sorted(exp)
print("PROBE " + json.dumps(res))
"""


def env_checks(env):
    out = []
    if env.get("ROCPROFILER_QUEUE_INTERPOSITION", "").lower() in ("0", "false", "off", "no"):
        out.append(
            (
                "queue_interposition_off",
                "ROCPROFILER_QUEUE_INTERPOSITION=0: every profiled run uses the legacy queue path (drops CU masks and "
                "stream priorities)",
            )
        )
    try:
        if int(env.get("AMD_LOG_LEVEL", "0")) > 0:
            out.append(("debug_logging_on", f"AMD_LOG_LEVEL={env['AMD_LOG_LEVEL']}: adds 10-22 us per launch"))
    except ValueError:
        pass
    for k in ("ROCP_TOOL_LIBRARIES", "HSA_TOOLS_LIB"):
        if env.get(k):
            out.append(("tool_preset", f"{k}={env[k]}"))
    if any("rocprof" in x for x in env.get("LD_PRELOAD", "").split(":")):
        out.append(("tool_preset", f"LD_PRELOAD={env['LD_PRELOAD']}"))
    if env.get("ROCPROFILER_REGISTER_ENABLED", "").lower() in ("0", "false", "off"):
        out.append(("sdk_tools_disabled", "ROCPROFILER_REGISTER_ENABLED=0: no SDK-based profiler works"))
    return out


PREFIXES = (
    "ROCPROF",
    "ROCP_",
    "HSA_TOOLS",
    "AMD_LOG",
    "KINETO",
    "VLLM_TORCH_PROFILER",
    "TORCH_PROFILER",
    "DEBUG_HIP",
    "HIP_",
    "HSA_",
    "AMD_SERIALIZE",
)


def main():
    env = dict(os.environ)
    image = os.environ.get("PROFILER_TEST_IMAGE", "?")
    relevant = {k: v for k, v in env.items() if k.startswith(PREFIXES)}
    log(
        f"image={image} profiler-relevant variables: "
        + (" ".join(f"{k}={v}" for k, v in sorted(relevant.items())) or "none")
    )
    found = env_checks(env)
    if env.get("KINETO_CONFIG"):
        try:
            with open(env["KINETO_CONFIG"]) as fh:
                conf = fh.read().strip().replace("\n", "; ")
        except OSError as e:
            conf = f"unreadable ({e.strerror})"
        log(
            f"INFO KINETO_CONFIG={env['KINETO_CONFIG']}: {conf} (ROCTRACER_MAX_EVENTS caps torch.profiler records; "
            f"at a "
            f"full buffer Kineto stops tracing with no message at the default log level, a warning only with "
            f"KINETO_LOG_LEVEL=1)"
        )
    if env.get("VLLM_TORCH_PROFILER_DIR"):
        log(
            f"INFO VLLM_TORCH_PROFILER_DIR preset ({env['VLLM_TORCH_PROFILER_DIR']}): engine profiler output (tens of "
            f"GB per window with default settings)"
        )
    r = subprocess.run([PY, "-c", PROBE], capture_output=True, text=True, timeout=300, check=False)
    line = next((x for x in r.stdout.splitlines() if x.startswith("PROBE ")), None)
    if line:
        p = json.loads(line[6:])
        exp = ",".join(os.path.basename(x) for x in p["exports_rocprofiler_configure"]) or "-"
        log(f"INFO torch={p.get('torch')} sdk_loaded={len(p['sdk_loaded'])} exports_rocprofiler_configure={exp}")
    else:
        log(f"INFO probe failed rc={r.returncode}: {r.stderr.strip()[-200:]}")
    new, known, info = [], [], []
    for check, detail in found:
        if check in INFO:
            info.append(check)
            log(f"INFO {check}: {detail} ({INFO[check]})")
            continue
        tag = KNOWN.get(check, "")
        (known if tag else new).append(check + (f"({tag})" if tag else ""))
        log(f"{'KNOWN' if tag else 'DEFECT'} {check}: {detail}" + (f" [known: {tag}]" if tag else ""))
    ev = {"image": image, "variables": len(relevant), "info": ",".join(info) or "-"}
    if new:
        verdict("FAIL", ev, new=new, known=known)
    if known:
        verdict("FAIL", ev, known=known)
    verdict("PASS", ev)


if __name__ == "__main__":
    main()

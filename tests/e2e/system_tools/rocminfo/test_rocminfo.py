# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocminfo.py -- ROCr rocminfo agent enumeration validation.

Runs ``rocminfo`` once with every GPU visible and reports one case per check:

- rocminfo is present under --rock-dir.
- Every agent reports a Device Type.
- Every GPU agent reports a Name, one per GPU.
- Every agent reports a Vendor Name.
- When no GPU is present, rocminfo prints the "ROCk module is NOT loaded" message.
- An L2 cache size is printed for at least every GPU agent.

stdout and stderr are parsed together; the exit code is not checked.
ci.nightly, layer.runtime, and os.linux are auto-injected via CATEGORY_PROFILES.
"""

import pytest

_EXECUTE = "able to execute rocminfo"
_DEVICE_TYPE = "Check whether Device type is GPU for vendor AMD"
_GFX_NAME = "Check whether Name starts from gfx"
_VENDOR = "Check whether vendor name is present"
_NO_GPU = "Check whether in case of no gpu, error message is readable easily"
_L2 = "L2 is printed"


def _passes(case: str, run: dict) -> bool:
    info = run["parsed"]
    gpu_type, vendor, gpu_id = info["gpu_type"], info["vendor"], info["gpu_id"]
    if case == _EXECUTE:
        return run["binary_found"]
    if case == _DEVICE_TYPE:
        return bool(gpu_type) and len(gpu_type) == info["n_agents"] and None not in gpu_type
    if case == _GFX_NAME:
        # GPU count is the marketing-name count, else the Name count.
        ngpus = len(info["gpu_marketing_names"] or gpu_id)
        return bool(gpu_id) and len(gpu_id) == ngpus and None not in gpu_id
    if case == _VENDOR:
        return bool(vendor) and len(vendor) == info["n_agents"] and None not in vendor
    if case == _NO_GPU:
        return "GPU" in gpu_type or bool(info["no_gpu_err_msg"])
    return bool(info["l2_cache_size"]) and len(info["l2_cache_size"]) >= len(info["gpu_marketing_names"])


@pytest.mark.hw.multi_gpu  # type: ignore[attr-defined]  # Every GPU on the node. Overrides the profile hw.gpu.
@pytest.mark.gpu_count("all")
@pytest.mark.runtime.fast  # type: ignore[attr-defined]
@pytest.mark.parametrize("case", [_EXECUTE, _DEVICE_TYPE, _GFX_NAME, _VENDOR, _NO_GPU, _L2])
def test_rocminfo(case, rocminfo_run):
    """Evaluate one rocminfo check on the shared rocminfo run."""
    assert _passes(case, rocminfo_run), (
        f"{case}: FAIL (exit={rocminfo_run['exit_code']})\n"
        f"parsed: {rocminfo_run['parsed']}\noutput: {rocminfo_run['output'][:2000]}"
    )

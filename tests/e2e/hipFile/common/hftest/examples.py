# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build and run the example programs shipped with hipFile (share/doc/hipfile/examples)."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess

from . import hip, runner
from .kernels import cache_dir

SRC = os.environ.get("HFTEST_EXAMPLES_SRC", os.path.join(hip.ROCM_PATH, "share", "doc", "hipfile", "examples"))
GROUPS = {
    "api": ["get-version"],
    "basics": [
        "bufregister-write",
        "no-bufregister-write",
        "no-odirect-write",
        "iterative-read",
        "iterative-devmem-offset-read",
        "various-mem-rw",
        "subregion-write",
        "roundtrip-verify",
    ],
    "batch": ["batch-roundtrip"],
    "async": [
        "roundtrip-async",
        "roundtrip-async-nonblocking-stream",
        "roundtrip-async-multi-stream",
        "roundtrip-async-multi-stream-registered",
    ],
    "aiscp": ["aiscp"],
}
GROUP_OF = {name: g for g, names in GROUPS.items() for name in names}


class BuildError(RuntimeError):
    pass


def available():
    return os.path.isdir(SRC)


def _rocm_version():
    try:
        with open(os.path.join(hip.ROCM_PATH, ".info", "version")) as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def _source_identity():
    """Digest of the example sources and the hipFile install they build against."""
    h = hashlib.sha1(usedforsecurity=False)
    h.update(os.path.realpath(SRC).encode())
    h.update(os.path.realpath(os.path.join(hip.ROCM_PATH, "lib", "libhipfile.so")).encode())
    for dirpath, dirnames, filenames in os.walk(SRC):
        dirnames.sort()
        for fn in sorted(filenames):
            path = os.path.join(dirpath, fn)
            h.update(os.path.relpath(path, SRC).encode())
            with open(path, "rb") as f:
                h.update(hashlib.sha1(f.read(), usedforsecurity=False).digest())
    return h.hexdigest()[:12]


def build(groups=None, defines=None, tag=None):
    """Configure and build example groups; returns {program: path}.

    `defines` are compile-time overrides (e.g. {"IR_CAP": "1073741824UL"}) passed as
    CMAKE_CXX_FLAGS; each distinct set gets its own build tree.
    """
    if not available():
        raise BuildError(f"hipFile examples not found at {SRC}")
    groups = list(groups or GROUPS)
    defines = {k: str(v) for k, v in (defines or {}).items()}
    for k, v in defines.items():
        # The values reach the compiler command line unquoted.
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or not re.fullmatch(r"[A-Za-z0-9_.]+", v):
            raise BuildError(f"define {k}={v!r}: use a plain identifier and literal")
    key = json.dumps(defines, sort_keys=True)
    tag = tag or ("default" if not defines else hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:10])
    root = cache_dir(os.path.join("examples", f"{_rocm_version()}-{_source_identity()}", tag))
    src = os.path.join(root, "src")
    out = {}
    with open(os.path.join(root, ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.isdir(src):
            shutil.copytree(SRC, src + ".tmp", dirs_exist_ok=True)
            os.rename(src + ".tmp", src)
        cxxflags = " ".join(f"-D{k}={v}" for k, v in defines.items())
        for g in groups:
            bdir = os.path.join(root, "build", g)
            names = GROUPS[g]
            if all(os.path.exists(os.path.join(bdir, n)) for n in names):
                out.update({n: os.path.join(bdir, n) for n in names})
                continue
            cfg = [
                "cmake",
                "-S",
                os.path.join(src, g),
                "-B",
                bdir,
                f"-DCMAKE_PREFIX_PATH={hip.ROCM_PATH}",
                "-DCMAKE_BUILD_TYPE=Release",
            ]
            if shutil.which("ninja"):
                cfg += ["-G", "Ninja"]
            if cxxflags:
                cfg.append(f"-DCMAKE_CXX_FLAGS={cxxflags}")
            for step in (cfg, ["cmake", "--build", bdir, "--parallel"]):
                r = subprocess.run(step, capture_output=True, text=True)
                with open(os.path.join(root, f"build-{g}.log"), "a") as f:
                    f.write(f"$ {' '.join(step)}\n{r.stdout}\n{r.stderr}\n")
                if r.returncode:
                    raise BuildError(f"building examples/{g} failed (rc={r.returncode}):\n{r.stderr[-3000:]}")
            out.update({n: os.path.join(bdir, n) for n in names})
    return out


def path(name, defines=None):
    return build([GROUP_OF[name]], defines)[name]


def run(name, args, mode=None, env=None, timeout=900, defines=None, as_root=False, gpu=None):
    """Run one example; returns runner.run_cmd() output plus `ok` (rc 0 and an OK line)."""
    exe = path(name, defines)
    extra = dict(env or {})
    if gpu is not None:
        extra["HIP_VISIBLE_DEVICES"] = str(gpu)
    res = runner.run_cmd(
        [exe, *[str(a) for a in args]],
        env=extra,
        mode=mode or "auto",
        timeout=timeout,
        as_root=as_root,
        log_name=f"example-{name}",
    )
    res["ok"] = res["rc"] == 0 and any(line.startswith("OK") for line in res["stdout"].splitlines())
    return res

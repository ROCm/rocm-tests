# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_rocprof_compute_roofline_html_stable_frame.py -- Roofline HTML stable-frame check.

Profiles two different kernels with the installed rocprof-compute, copies one
workload's roofline.csv onto the other, and verifies that both HTML reports
embed the same machine-fixed frame.

Pass criteria:
- Both HTML reports contain the same frame (identical x/y decade bounds).
- Every frame edge is a power of ten; x[0] equals 0.01.
- Each HTML contains "Axes fixed to this GPU".
- The two workloads plot different kernel names or coordinates.
- When roofline.csv has a device row the HTML must not display the fallback
  "benchmark ceilings unavailable" subtitle.

hw.gpu, ci.comprehensive, layer.runtime, e2e.stack, and os.linux are auto-injected
via CATEGORY_PROFILES. Only runtime.medium must be declared explicitly.
"""

from __future__ import annotations

import logging
import re
import shlex

import pytest

from tests.e2e.system_tools.rocprof_compute.frame_rules import (
    FrameCheckError,
    extract_model,
    frame_problems,
    frames_equal,
    kernel_signature,
    precisions,
    select_empir_report,
    workloads_differ,
)

logger = logging.getLogger("rocm.test")

PROFILE_TIMEOUT_S = 1800
ANALYZE_TIMEOUT_S = 900
DTYPE_FLAG = "--roofline-data-type"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _env_prefix(rock_dir: str) -> str:
    """Return shell environment setup prefix for rocprof-compute to find tools."""
    if not rock_dir:
        return ""
    rock = rock_dir.rstrip("/")
    return (
        f"export ROCM_PATH={shlex.quote(rock)}; "
        f"export PATH={shlex.quote(rock)}/bin:{shlex.quote(rock)}/llvm/bin:$PATH; "
        f"export LD_LIBRARY_PATH={shlex.quote(rock)}/lib:$LD_LIBRARY_PATH; "
    )


def _run(target_executor, cmd: str, *, timeout: int, rock_dir: str = "") -> str:
    """Run *cmd* via target_executor; fail the test on non-zero exit."""
    env_pfx = _env_prefix(rock_dir)
    full_cmd = f"{env_pfx}{cmd}" if env_pfx else cmd
    result = target_executor.run(full_cmd, timeout=timeout)
    if not result.ok:
        tail = (result.stdout + "\n" + result.stderr)[-4000:]
        pytest.fail(f"command failed (exit={result.exit_code}): {cmd}\n{tail}")
    return result.stdout or ""


def _read_remote(target_executor, path: str) -> str:
    """Return the text content of *path* on the target node."""
    result = target_executor.run(f"cat {shlex.quote(path)}", timeout=60)
    if not result.ok:
        pytest.fail(f"could not read {path}: {result.stderr}")
    return result.stdout or ""


def _list_remote(target_executor, pattern: str) -> list[str]:
    """Return paths matching shell glob *pattern* on the target node."""
    result = target_executor.run(f"ls {pattern} 2>/dev/null || true", timeout=30)
    return [p for p in (result.stdout or "").splitlines() if p.strip()]


def _gpu_label(target_executor, rock_dir: str) -> str:
    """Return a human-readable GPU name from rocminfo."""
    env_pfx = _env_prefix(rock_dir)
    rocminfo = f"{rock_dir.rstrip('/')}/bin/rocminfo"
    result = target_executor.run(f"{env_pfx}{rocminfo}", timeout=60)
    text = (result.stdout or "") + (result.stderr or "")
    gpu_blocks = [b for b in re.split(r"(?=Agent \d+)", text) if re.search(r"Device Type:\s+GPU", b)]
    if not gpu_blocks:
        return "unknown GPU"
    block = gpu_blocks[0]
    marketing = re.search(r"Marketing Name:\s+(.+)", block)
    gfx = re.search(r"^\s*Name:\s+(gfx\S+)", block, re.MULTILINE)
    parts = []
    if marketing:
        parts.append(marketing.group(1).strip())
    if gfx:
        parts.append(gfx.group(1).strip())
    return " ".join(parts) or "unknown GPU"


def _supports_datatype_flag(target_executor, rocprof: str, rock_dir: str) -> bool:
    env_pfx = _env_prefix(rock_dir)
    result = target_executor.run(f"{env_pfx}{shlex.quote(rocprof)} analyze --help", timeout=60)
    return DTYPE_FLAG in ((result.stdout or "") + (result.stderr or ""))


def _profile(target_executor, rocprof: str, workdir: str, name: str, binary: str, rock_dir: str) -> str:
    """Run rocprof-compute profile; return the workload directory containing roofline.csv."""
    # Resolve binary to absolute path before cd'ing to workdir.
    abs_binary_cmd = f"abs_binary=$(readlink -f {shlex.quote(binary)})"
    # Change to workdir so rocprof-compute writes output to workdir/workloads/<name>/<asic>/.
    cmd = (
        f"{abs_binary_cmd} && cd {shlex.quote(workdir)} && "
        f"{shlex.quote(rocprof)} profile --name {shlex.quote(name)} -- $abs_binary"
    )
    _run(
        target_executor,
        cmd,
        timeout=PROFILE_TIMEOUT_S,
        rock_dir=rock_dir,
    )
    # Find the single asic-named sub-directory that holds roofline.csv.
    csvs = _list_remote(target_executor, f"{workdir}/workloads/{name}/*/roofline.csv")
    if len(csvs) != 1:
        pytest.fail(
            f"{name} produced {len(csvs)} roofline.csv files under {workdir}/workloads/{name}; "
            "this test requires exactly one GPU"
        )
    # Return the directory, not the file path.
    return csvs[0].rsplit("/", 1)[0]


def _analyze(
    target_executor,
    rocprof: str,
    workload_dir: str,
    datatype: str | None,
    dest: str,
    rock_dir: str,
) -> str:
    """Analyze a workload; copy its empirRoof HTML to *dest* and return *dest*."""
    cmd = f"{shlex.quote(rocprof)} analyze --path {shlex.quote(workload_dir)}"
    if datatype is not None:
        cmd += f" {DTYPE_FLAG} {shlex.quote(datatype)}"
    # Change to workload_dir so rocprof-compute finds its output there.
    _run(target_executor, f"cd {shlex.quote(workload_dir)} && {cmd}", timeout=ANALYZE_TIMEOUT_S, rock_dir=rock_dir)

    html_paths = _list_remote(target_executor, f"{shlex.quote(workload_dir)}/empirRoof_gpu-*.html")
    try:
        chosen = select_empir_report(html_paths, datatype)
    except FrameCheckError as exc:
        pytest.fail(str(exc))

    _run(target_executor, f"cp {shlex.quote(chosen)} {shlex.quote(dest)}", timeout=30, rock_dir=rock_dir)
    return dest


def _check_html(target_executor, html_path: str, csv_text: str) -> dict:
    """Assert frame rules pass for *html_path*; return its model dict."""
    html = _read_remote(target_executor, html_path)
    problems = frame_problems(html, csv_text)
    if problems:
        pytest.fail(f"{html_path.rsplit('/', 1)[-1]}: " + "; ".join(problems))
    return extract_model(html)


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.runtime.medium  # type: ignore[attr-defined]
def test_rocprof_compute_roofline_html_stable_frame(
    target_executor,
    rock_dir: str,
    rocprof_compute_binary: str,
    mem_stream_binary: str,
    fma_chain_binary: str,
) -> None:
    """Two rocprof-compute workloads must share one machine-fixed roofline frame."""
    rocprof = rocprof_compute_binary
    gpu = _gpu_label(target_executor, rock_dir)
    logger.info("running roofline stable-frame check on %s", gpu)

    # Allocate a temporary working directory on the target node.
    workdir = _run(target_executor, "mktemp -d", timeout=30, rock_dir=rock_dir).strip()
    try:
        _run(
            target_executor,
            f"mkdir -p {shlex.quote(workdir)}/workloads",
            timeout=30,
            rock_dir=rock_dir,
        )

        # Profile two workloads in the same working directory so rocprof-compute
        # writes both under workdir/workloads/<name>/<asic>/.
        roof_a = _profile(target_executor, rocprof, workdir, "roofA", mem_stream_binary, rock_dir)
        roof_b = _profile(target_executor, rocprof, workdir, "roofB", fma_chain_binary, rock_dir)

        # Copy roofA's roofline.csv onto roofB so both reports share the same
        # machine metadata — this is the key operation the test validates.
        shared_csv_path = f"{roof_a}/roofline.csv"
        _run(
            target_executor,
            f"cp {shlex.quote(shared_csv_path)} {shlex.quote(roof_b)}/roofline.csv",
            timeout=30,
            rock_dir=rock_dir,
        )
        shared_csv = _read_remote(target_executor, shared_csv_path)

        html_dir = f"{workdir}/html"
        _run(target_executor, f"mkdir -p {shlex.quote(html_dir)}", timeout=30, rock_dir=rock_dir)

        if _supports_datatype_flag(target_executor, rocprof, rock_dir):
            reports = {
                "roofA_fp32": _analyze(
                    target_executor, rocprof, roof_a, "FP32", f"{html_dir}/roofA_fp32.html", rock_dir
                ),
                "roofA_fp64": _analyze(
                    target_executor, rocprof, roof_a, "FP64", f"{html_dir}/roofA_fp64.html", rock_dir
                ),
                "roofB_fp32": _analyze(
                    target_executor, rocprof, roof_b, "FP32", f"{html_dir}/roofB_fp32.html", rock_dir
                ),
            }
        else:
            reports = {
                "roofA": _analyze(target_executor, rocprof, roof_a, None, f"{html_dir}/roofA.html", rock_dir),
                "roofB": _analyze(target_executor, rocprof, roof_b, None, f"{html_dir}/roofB.html", rock_dir),
            }

        models: dict[str, dict] = {}
        for label, html_path in reports.items():
            models[label] = _check_html(target_executor, html_path, shared_csv)
            logger.info(
                "GPU %s  %s  frame %s  precisions %s",
                gpu,
                label,
                models[label].get("frame"),
                precisions(models[label]),
            )

        # Both reports must embed the same frame.
        reference = next(iter(models.values()))["frame"]
        for label, model in models.items():
            if not frames_equal(reference, model["frame"]):
                pytest.fail(f"{label} frame differs on {gpu}: {model['frame']} vs {reference}")

        # The two workloads must plot different kernels (otherwise the comparison is invalid).
        roof_a_label = next(lbl for lbl in models if lbl.startswith("roofA"))
        roof_b_label = next(lbl for lbl in models if lbl.startswith("roofB"))
        sig_a = kernel_signature(models[roof_a_label])
        sig_b = kernel_signature(models[roof_b_label])
        if not sig_a or not sig_b:
            pytest.fail(f"one or both workloads produced no kernel data: roofA={len(sig_a)}, roofB={len(sig_b)}")
        if not workloads_differ(sig_a, sig_b):
            pytest.fail("roofA and roofB plotted the same kernels; the comparison is invalid")

        for label, model in models.items():
            seen = precisions(model)
            if "FP32" in seen and "FP64" in seen:
                logger.info("%s lists FP32 and FP64 on one frame %s", label, model["frame"])

        logger.info("roofline stable-frame pass on %s: frame %s", gpu, reference)
    finally:
        target_executor.run(f"rm -rf {shlex.quote(workdir)}", timeout=60)

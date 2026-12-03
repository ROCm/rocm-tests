# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pick the rocm-systems commit that matches the installed ROCm."""

from __future__ import annotations

import json
import logging
import os
import pathlib
import shlex

logger = logging.getLogger(__name__)


def _read_manifest(rock_dir: str, cmake_executor) -> str | None:
    """Read the TheRock manifest on the node that owns the ROCm install; ``None`` when absent.

    In ``--remote-node`` mode ``rock_dir`` lives on the remote host, so a local read
    would always miss.
    """
    manifest = f"{rock_dir}/share/therock/therock_manifest.json"
    if cmake_executor is not None:
        result = cmake_executor.run(f"cat {shlex.quote(manifest)}", timeout=60)
        return result.stdout if result.ok else None
    try:
        return pathlib.Path(manifest).read_text()
    except OSError:
        return None


def rocm_systems_ref(rock_dir: str, cmake_executor, label: str) -> str:
    """Pick the rocm-systems ref to clone; ``label`` prefixes the log lines.

    Order: ``ROCM_TEST_ROCM_SYSTEMS_REF``, else the commit the installed ROCm was
    built from (TheRock manifest ``pin_sha``), else ``develop``. The pinned commit
    keeps the cloned sources in step with the installed ROCm.
    """
    override = os.environ.get("ROCM_TEST_ROCM_SYSTEMS_REF")
    if override:
        return override
    raw = _read_manifest(rock_dir, cmake_executor)
    if raw:
        try:
            for sm in json.loads(raw).get("submodules", []):
                if sm.get("submodule_name") == "rocm-systems" or "rocm-systems" in sm.get("submodule_url", ""):
                    sha = sm.get("pin_sha")
                    if sha:
                        logger.info("%s: pinning rocm-systems to manifest commit %s", label, sha)
                        return sha
        except ValueError as exc:
            logger.warning("%s: TheRock manifest is not valid JSON (%s)", label, exc)
    # Non-TheRock ROCm installs ship no manifest, so this stays a fallback rather
    # than a hard failure. Set ROCM_TEST_ROCM_SYSTEMS_REF to pin explicitly.
    logger.warning(
        "%s: no rocm-systems pin_sha found in %s; falling back to 'develop', which may skew from the installed ROCm",
        label,
        rock_dir,
    )
    return "develop"

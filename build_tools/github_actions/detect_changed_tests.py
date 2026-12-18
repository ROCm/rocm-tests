#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Detect which test files are impacted by a PR's changed file list.

Reads CHANGED_FILES from the environment (newline-separated relative paths as
produced by ``git diff --name-only``), applies impact rules, and writes two
GitHub Actions outputs:

    test_paths   Space-separated list of paths to pass to pytest.
                 Empty when nothing is impacted.
    has_tests    'true' or 'false'.

**Full-suite runs are never permitted.**  The maximum output is always
``_MAX_SMOKE_TESTS`` (5) randomly-chosen test files, one per area.  This keeps
every PR run within the 20-minute job wall-clock cap.

Impact rules (evaluated in order; first matching rule for each changed file wins):

1. ``tests/e2e/<area>/test_*.py``
   → that exact file only.

2. ``tests/e2e/<area>/conftest.py``
   ``tests/e2e/<area>/_*.py``
   ``tests/e2e/<area>/src/**``
   any ``.py / .cpp / .hip / .h / .hpp / .cu / .cmake`` or ``CMakeLists.txt``
   → the entire ``tests/e2e/<area>/`` directory.

3. ``tests/common/_cmake_build.py``
   → ``_MAX_SMOKE_TESTS`` randomly-sampled dirs from the 7 CMake-dependent areas:
     compiler, hipblaslt, hwq_heuristic, rocprim, rocm_libs, hpc/quda, recovery/criu.

4. ``tests/common/**`` (any other shared util/factory)
   → random smoke: ``_MAX_SMOKE_TESTS`` test files from randomly-sampled areas.

5. ``conftest.py`` at repo root, ``tests/conftest.py``, or ``tests/e2e/conftest.py``
   → random smoke: ``_MAX_SMOKE_TESTS`` test files from randomly-sampled areas.

6. ``framework/**`` — subdirectory-aware:
   - ``framework/executors/**``, ``framework/builder/**``, ``framework/common/**``,
     ``framework/plugins/**``, or ``framework/nodes/**``
     → random smoke: ``_MAX_SMOKE_TESTS`` test files from randomly-sampled areas.
   - ``framework/markers/taxonomy.py`` (diff parsed for new ``CATEGORY_PROFILES`` keys):
     New keys → those specific new e2e area directories only.
     No new profile keys → random smoke (same as other non-critical framework files).
   - Any other ``framework/`` file (``config/``, ``gpu/``, ``markers/`` excl.
     ``taxonomy.py``, ``os_adapter/``, ``reporting/``, ``scheduling/``, etc.)
     → random smoke: ``_MAX_SMOKE_TESTS`` test files from randomly-sampled areas.

7. Any change outside ``tests/`` and ``framework/`` → no tests run.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import random
import re
import sys

# Allow imports from both build_tools/github_actions/ and the repo root.
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_REPO_ROOT))

from github_actions_api import gha_set_output  # noqa: E402

from framework.markers.taxonomy import CATEGORY_PROFILES  # noqa: E402

# ── Constants ─────────────────────────────────────────────────────────────────

# Directories whose tests depend on the shared CMake build helper.
_CMAKE_DIRS: list[str] = [
    "tests/e2e/compiler/",
    "tests/e2e/hipblaslt/",
    "tests/e2e/hwq_heuristic/",
    "tests/e2e/rocprim/",
    "tests/e2e/rocm_libs/",
    "tests/e2e/hpc/quda/",
    "tests/e2e/recovery/criu/",
]

# Framework subdirs whose changes can affect every test.
_CRITICAL_FW_DIRS: frozenset[str] = frozenset(
    {
        "framework/executors",
        "framework/builder",
        "framework/common",
        "framework/plugins",
        "framework/nodes",
    }
)

# Hard cap: maximum test files selected for any broad-impact change (Rules 4-6).
# Full-suite runs are never allowed in PR CI — nightly covers the full matrix
# post-merge.  1 file x 5 randomly-chosen areas keeps the run within 20 min.
_MAX_SMOKE_TESTS: int = 5

# Regex to find newly added CATEGORY_PROFILES keys in a taxonomy.py unified diff.
# Matches lines like: +    "tests/e2e/rocwmma": [
_CATEGORY_PROFILE_KEY_RE = re.compile(r'^\+\s{4}"(tests/e2e/[^"]+)"\s*:\s*\[')


# ── Helpers ───────────────────────────────────────────────────────────────────


def _parse_taxonomy_diff(diff_text: str) -> list[str]:
    """Return ``'tests/e2e/<area>/'`` for each new ``CATEGORY_PROFILES`` key in the diff.

    Parses a unified diff of ``framework/markers/taxonomy.py`` and extracts the path
    component of any added dict keys.  Returns an empty list for ``MARKER_SCHEMA``-only
    edits or when ``diff_text`` is empty.
    """
    return [match.group(1) + "/" for line in diff_text.splitlines() if (match := _CATEGORY_PROFILE_KEY_RE.match(line))]


def _random_smoke_paths(repo_root: Path, n: int = _MAX_SMOKE_TESTS) -> list[str]:
    """Return one test file from each of ``n`` randomly-sampled e2e areas.

    Areas are sampled without replacement from all entries in ``CATEGORY_PROFILES``.
    Within each chosen area the alphabetically first ``test_*.py`` is used.
    Areas with no ``test_*.py`` files are silently skipped (another area fills the
    slot if available).  The final list is sorted for deterministic pytest ordering.

    Random sampling (no fixed seed) means successive pushes to the same PR exercise
    different areas, maximising cross-stack coverage over the life of the PR.
    """
    all_areas = list(CATEGORY_PROFILES.keys())
    random.shuffle(all_areas)  # nosec B311
    smoke: list[str] = []
    for area_key in all_areas:
        if len(smoke) >= n:
            break
        area_dir = repo_root / area_key
        test_files = sorted(area_dir.glob("test_*.py"))
        if test_files:
            smoke.append(test_files[0].relative_to(repo_root).as_posix())
    return sorted(smoke)


def _e2e_area(path: PurePosixPath) -> str | None:
    """Return the e2e area prefix if path lives under a known ``CATEGORY_PROFILES`` dir.

    Walks from the deepest possible area down to the shallowest, returning the
    longest prefix that matches a ``CATEGORY_PROFILES`` key.  This correctly
    handles both flat areas (``tests/e2e/hip_runtime/``) and nested areas
    (``tests/e2e/hpc/quda/``) while ignoring intermediate directories like
    ``src/`` that are not themselves registered areas.

    For ``tests/e2e/hip_runtime/src/kernel.cpp`` returns ``tests/e2e/hip_runtime``.
    For ``tests/e2e/hpc/quda/test_foo.py`` returns ``tests/e2e/hpc/quda``.
    Returns ``None`` when no ancestor matches any ``CATEGORY_PROFILES`` key.
    """
    parts = path.parts
    if len(parts) < 3 or parts[0] != "tests" or parts[1] != "e2e":
        return None
    # Try longest prefix first (deepest nesting), then shorten.
    # Depth range: at least 1 component after tests/e2e/ (index 2), up to the
    # parent of the file (index len-1).
    for depth in range(len(parts) - 1, 2, -1):
        candidate = "tests/e2e/" + "/".join(parts[2:depth])
        if candidate in CATEGORY_PROFILES:
            return candidate
    return None


def _is_test_file(path: PurePosixPath) -> bool:
    return path.name.startswith("test_") and path.suffix == ".py"


def _is_conftest(path: PurePosixPath) -> bool:
    return path.name == "conftest.py"


def _is_workload_or_src(path: PurePosixPath) -> bool:
    """True for underscore-prefixed files (e.g. _workload.py) or files under a src/ subtree."""
    return path.name.startswith("_") or "src" in path.parts


def _classify_e2e_path(path: PurePosixPath, raw: str) -> str | None:
    """Return the pytest path to add for a tests/e2e/** changed file, or None to skip.

    Rules 1 & 2 from the module-level docstring:
    - test_*.py → the file itself (Rule 1)
    - conftest, underscore helpers, src/ trees, other .py, C/HIP/CMake sources → whole area dir (Rule 2)
    - anything else (e.g. .md, .txt non-CMake) → None (no test impact)
    """
    area = _e2e_area(path)
    if area is None:
        return None
    area_prefix = area + "/"
    if _is_test_file(path):
        return raw.strip()
    if (
        _is_conftest(path)
        or _is_workload_or_src(path)
        or path.suffix == ".py"
        or path.suffix in (".cpp", ".hip", ".h", ".hpp", ".cu", ".cmake")
        or path.name == "CMakeLists.txt"
    ):
        return area_prefix
    return None


# ── Core detection logic ──────────────────────────────────────────────────────


def _is_global_conftest(path: PurePosixPath) -> bool:
    """Return True for conftest.py files that trigger a broad-impact smoke run (Rule 5).

    Covers the repo root, ``tests/``, and ``tests/e2e/`` levels only.
    Per-area ``tests/e2e/<area>/conftest.py`` files are handled by Rule 2.
    """
    parts = path.parts
    return path.name == "conftest.py" and (
        len(parts) == 1
        or (len(parts) == 2 and parts[0] == "tests")
        or (len(parts) == 3 and parts[0] == "tests" and parts[1] == "e2e")
    )


def _classify_single_file(
    raw: str,
    broad_impact: bool,
    other_fw_files: set[str],
    impacted: set[str],
) -> bool:
    """Classify one changed file path and update the mutable collections in-place.

    Returns the (possibly updated) ``broad_impact`` flag after processing this file.
    When ``broad_impact`` is already True the function returns immediately — the
    caller will discard any ``impacted`` paths accumulated so far and emit a random
    smoke set, so there is no point classifying further files.

    ``broad_impact`` True means a broad-impact rule (4, 5, or 6a) was hit.
    Full-suite runs are never emitted regardless of which rules fire.
    """
    if broad_impact:
        return True  # already decided; skip remaining classification

    path = PurePosixPath(raw.strip())
    parts = path.parts
    if not parts:
        return broad_impact

    # Rule 6: framework/**
    if parts[0] == "framework":
        fw_subdir = f"framework/{parts[1]}" if len(parts) > 1 else "framework"
        if fw_subdir in _CRITICAL_FW_DIRS:
            return True  # Rule 6a: critical infra → broad impact
        other_fw_files.add(raw.strip())
        return broad_impact

    # Rule 5: global conftest → broad impact (random smoke, not full suite)
    if _is_global_conftest(path):
        return True

    # Rules 3 & 4: tests/common/**
    if len(parts) >= 2 and parts[0] == "tests" and parts[1] == "common":
        if path.name == "_cmake_build.py":
            # Rule 3: CMake-dependent dirs. Sample randomly so all 7 entries get
            # covered over successive PR pushes — no area is permanently excluded.
            cmake_sample = random.sample(_CMAKE_DIRS, min(_MAX_SMOKE_TESTS, len(_CMAKE_DIRS)))  # nosec B311
            impacted.update(cmake_sample)
        else:
            return True  # Rule 4: broad impact (random smoke)
        return broad_impact

    # Guard: only tests/e2e/** remains relevant
    if parts[0] != "tests" or (len(parts) > 1 and parts[1] != "e2e"):
        return broad_impact

    # Rules 1 & 2: tests/e2e/**
    result = _classify_e2e_path(path, raw)
    if result is not None:
        impacted.add(result)
    return broad_impact


def _resolve_framework_impacted(
    other_fw_files: set[str],
    taxonomy_diff: str | None,
    repo_root: Path,
) -> set[str]:
    """Resolve impacted paths for non-critical ``framework/`` file changes (Rule 6b/6c).

    If ``taxonomy.py`` is among the changed files and the diff adds new
    ``CATEGORY_PROFILES`` keys, include only those new area directories (Rule 6b).
    For all remaining non-critical framework files, emit a random smoke set capped
    at ``_MAX_SMOKE_TESTS`` files (Rule 6c).  Full-suite runs are never emitted.
    """
    impacted: set[str] = set()
    remaining = other_fw_files
    taxonomy_path = "framework/markers/taxonomy.py"
    if taxonomy_path in other_fw_files and taxonomy_diff is not None:
        new_dirs = _parse_taxonomy_diff(taxonomy_diff)
        impacted.update(new_dirs)
        if new_dirs:
            remaining = other_fw_files - {taxonomy_path}
    if remaining:
        impacted.update(_random_smoke_paths(repo_root))
    return impacted


def _deduplicate(impacted: set[str]) -> list[str]:
    """Drop individual file paths that are already covered by a directory entry."""
    dirs = {p for p in impacted if p.endswith("/")}
    files = {p for p in impacted if not p.endswith("/")}
    filtered = {f for f in files if not any(f.startswith(d) for d in dirs)}
    return sorted(dirs | filtered)


def detect_impacted_paths(
    changed_files: list[str],
    taxonomy_diff: str | None = None,
    repo_root: Path | None = None,
) -> list[str]:
    """Map a list of changed file paths to the pytest paths that should run.

    Full-suite runs are never returned.  Any broad-impact rule (4, 5, 6a, 6c)
    resolves to at most ``_MAX_SMOKE_TESTS`` randomly-sampled test files.

    Args:
        changed_files: Newline-free paths as produced by ``git diff --name-only``.
        taxonomy_diff: Raw unified diff text for ``framework/markers/taxonomy.py``
            when that file is among the changed files.  Used to detect newly added
            ``CATEGORY_PROFILES`` keys.  Pass ``None`` when unavailable.
        repo_root: Absolute path to the repository root.  Used by
            ``_random_smoke_paths`` to locate ``test_*.py`` files.  Defaults to
            ``_REPO_ROOT``.

    Returns:
        A deduplicated, sorted list of paths (files or directories) to pass to pytest.
        Never longer than ``_MAX_SMOKE_TESTS`` entries for broad-impact changes.
    """
    root = repo_root if repo_root is not None else _REPO_ROOT
    impacted: set[str] = set()
    broad_impact = False
    other_fw_files: set[str] = set()

    for raw in changed_files:
        broad_impact = _classify_single_file(raw, broad_impact, other_fw_files, impacted)

    # ── Resolve broad-impact and framework buckets ────────────────────────────
    # broad_impact=True covers Rules 4 (tests/common), 5 (global conftest),
    # and 6a (critical fw dirs). All resolve to the same random smoke set.
    # Framework Rule 6b/6c is handled separately via _resolve_framework_impacted.
    if broad_impact:
        return _random_smoke_paths(root)

    if other_fw_files:
        impacted.update(_resolve_framework_impacted(other_fw_files, taxonomy_diff, root))

    return _deduplicate(impacted)


# ── Entry point ───────────────────────────────────────────────────────────────


def main() -> int:
    raw = os.environ.get("CHANGED_FILES", "").strip()
    changed_files = [line for line in raw.splitlines() if line.strip()]

    if not changed_files:
        print("No changed files provided — nothing to run.", flush=True)
        gha_set_output({"test_paths": "", "has_tests": "false"})
        return 0

    print(f"Changed files ({len(changed_files)}):", flush=True)
    for f in changed_files:
        print(f"  {f}", flush=True)

    # Fetch the unified diff for taxonomy.py when it appears in the changed set.
    # BASE_SHA and HEAD_SHA are exported by the detect_changes job in pr-test-run.yml.
    taxonomy_diff: str | None = None
    fw_files = [f.strip() for f in changed_files if f.strip().startswith("framework/")]
    if "framework/markers/taxonomy.py" in fw_files:
        base_sha = os.environ.get("BASE_SHA", "").strip()
        head_sha = os.environ.get("HEAD_SHA", "HEAD").strip()
        if base_sha:
            import subprocess

            result = subprocess.run(
                ["git", "diff", base_sha, head_sha, "--", "framework/markers/taxonomy.py"],
                capture_output=True,
                text=True,
                check=False,
            )
            taxonomy_diff = result.stdout

    paths = detect_impacted_paths(changed_files, taxonomy_diff=taxonomy_diff, repo_root=_REPO_ROOT)

    if paths:
        test_paths_str = " ".join(paths)
        print(f"\nImpacted test paths ({len(paths)}):", flush=True)
        for p in paths:
            print(f"  {p}", flush=True)
        gha_set_output({"test_paths": test_paths_str, "has_tests": "true"})
    else:
        print("\nNo test files impacted by these changes.", flush=True)
        gha_set_output({"test_paths": "", "has_tests": "false"})

    return 0


if __name__ == "__main__":
    sys.exit(main())

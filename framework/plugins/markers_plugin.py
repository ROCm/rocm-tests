# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
markers_plugin.py -- CATEGORY_PROFILES marker injection at collection time.

Reads CATEGORY_PROFILES from taxonomy.py. For each test item, injects missing
required-dimension markers based on the item's file path prefix. Function-level
markers always win; this plugin only fills gaps. Must be loaded FIRST in
pytest_plugins (markers_plugin.py → all other plugins).

Also expands ``-m`` so a CI tier selects every tier below it (CI_TIER_ORDER):
``-m "ci.standard"`` runs as ``-m "(ci.standard or ci.quick)"``. Pass
``--ci-tier-exact`` to match tiers literally.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from framework.markers.taxonomy import CATEGORY_PROFILES, CI_COMPONENTS, CI_TIER_ORDER

# ci.<tier> or ci.<component>.<tier>, not part of a longer dotted identifier.
_CI_TIER_RE = re.compile(
    r"(?<![\w.])ci\.(?:(?P<component>" + "|".join(CI_COMPONENTS) + r")\.)?"
    r"(?P<tier>" + "|".join(CI_TIER_ORDER) + r")(?![\w.])"
)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the opt-out for CI tier expansion."""
    parser.getgroup("rocm-markers").addoption(
        "--ci-tier-exact",
        action="store_true",
        default=False,
        help="Match ci.* tiers in -m literally instead of also selecting lower tiers "
        "(by default ci.standard also selects ci.quick, ci.comprehensive selects ci.standard, ...).",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Rewrite -m so each ci tier also selects the tiers below it."""
    markexpr = getattr(config.option, "markexpr", "")
    if markexpr and not config.getoption("--ci-tier-exact"):
        config.option.markexpr = expand_ci_tiers(markexpr)


def expand_ci_tiers(markexpr: str) -> str:
    """Expand each ci tier in a -m expression to include all lower tiers.

    Idempotent: an already expanded expression is returned unchanged.

    Args:
        markexpr: pytest -m expression, e.g. ``"ci.standard and hw.gpu"``.

    Returns:
        Expression with tiers expanded, e.g. ``"(ci.standard or ci.quick) and hw.gpu"``.
    """

    def _expand(match: re.Match) -> str:
        prefix = f"ci.{match['component']}." if match["component"] else "ci."
        tiers = CI_TIER_ORDER[: CI_TIER_ORDER.index(match["tier"]) + 1]
        if len(tiers) == 1:
            return match.group(0)
        # Already expanded (e.g. re-run on an xdist worker): the next lower tier follows directly.
        if match.string.startswith(f" or {prefix}{tiers[-2]}", match.end()):
            return match.group(0)
        return "(" + " or ".join(prefix + t for t in reversed(tiers)) + ")"

    return _CI_TIER_RE.sub(_expand, markexpr)


def pytest_collection_modifyitems(  # pylint: disable=unused-argument
    session: pytest.Session,
    config: pytest.Config,
    items: list,
) -> None:
    """Inject category-profile markers onto collected test items.

    Args:
        session: Active pytest session (unused; required by hook spec).
        config:  Active pytest config (unused; required by hook spec).
        items:   Collected test items, modified in place.
    """
    _apply_profiles(items)


def _apply_profiles(items: list) -> None:
    """Add profile markers to each item whose path matches a category profile."""
    cwd = pathlib.Path.cwd()
    for item in items:
        profile = _matching_profile(item, cwd)
        if not profile:
            continue
        # Collect dimensions already covered by existing markers on this item.
        covered = {m.name.split(".", 1)[0] for m in item.iter_markers() if m.name and "." in m.name}
        for marker_str in profile:
            dim = marker_str.split(".", 1)[0]
            if dim not in covered:
                item.add_marker(getattr(pytest.mark, marker_str))


def _matching_profile(item: pytest.Item, cwd: pathlib.Path) -> list[str]:
    """Return the profile marker list for the longest matching path prefix.

    Args:
        item: A collected pytest test item.
        cwd:  Repository root (current working directory when pytest was invoked).

    Returns:
        List of ``"dim.val"`` strings, or empty list if no profile matches.
    """
    try:
        rel = pathlib.Path(str(item.fspath)).relative_to(cwd)
    except ValueError:
        return []
    rel_str = rel.as_posix()
    # Choose the longest matching prefix (more specific directories win).
    match = ""
    for prefix in CATEGORY_PROFILES:
        if rel_str.startswith(prefix) and len(prefix) > len(match):
            match = prefix
    return CATEGORY_PROFILES.get(match, [])

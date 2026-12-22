# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Consistency checks of the rocprofv3 feature catalog (``drivers/rocprofv3_features.py``), for the offline tests.

``check()``: every combination and recipe meets the requirements of its options, runs on a workload that provides
what its options need and uses only catalog values; a combination that is not stand-alone contains no refused, broken
or risky set. ``coverage()``: options covered by a maximal combination or a stand-alone check, and the feature pairs
that can legally share a run.
"""

from __future__ import annotations

import itertools
import re

from tests.e2e.profiler.combinations import _cases

cat = _cases.CATALOG

PAIR_GROUPS = {"trace", "counters", "replay", "spm", "pcs", "att", "summary", "naming", "filter", "window"}


def help_options(text: str) -> set[str]:
    """Long options of a ``rocprofv3 --help`` text."""
    opts = set()
    for line in text.splitlines():
        m = re.match(r"^\s{2}(-\w, )?(--[\w-]+)", line)
        if m:
            opts.add(m.group(2))
        for extra in re.findall(
            r", (--[\w-]+)", line.split("  ")[1] if line.startswith("  -") and "  " in line[2:] else ""
        ):
            opts.add(extra)
    return opts


def catalog_options() -> set[str]:
    opts = set()
    for f in cat.F.values():
        opts |= set(re.findall(r"--[\w-]+", f["opt"]))
    return opts


def violations(features):
    return [(k, s, src) for k, s, src in cat.CONSTRAINTS if s <= features]


def legal_with(features) -> bool:
    """True when the features plus the options they require can share a run (depth-first over the alternatives)."""

    def solve(fs):
        if violations(fs):
            return False
        for fid in sorted(fs):
            for alt in cat.F[fid]["requires"]:
                if not fs & set(alt):
                    return any(solve(fs | {a}) for a in alt)
        return True

    return solve(set(features))


def all_runs():
    return list(cat.COMBOS) + [(r[0], r[1], r[2], r[3], False) for r in cat.RECIPES]


def _option_errors(cid: str, wl: str, feats: dict) -> list[str]:
    """Requirements, workload needs and values of every option of one run."""
    errors = []
    fs, has = set(feats), cat.WORKLOADS[wl]["has"]
    for fid in fs:
        f = cat.F[fid]
        for alt in f["requires"]:
            if not fs & set(alt):
                errors.append(f"{cid}: {f['opt']} requires one of {[cat.F[a]['opt'] for a in alt]}")
        if f["needs"] - has:
            errors.append(f"{cid}: {f['opt']} needs {sorted(f['needs'] - has)}, not provided by workload {wl}")
        for v in feats[fid] if isinstance(feats[fid], list) else [feats[fid]]:
            if v is not None and f["values"] and v not in f["values"]:
                errors.append(f"{cid}: {f['opt']} value '{v}' not in {f['values']}")
    return errors


def check(help_text: str | None = None) -> tuple[list[str], list[str]]:
    """Errors and notes for the combinations and the recipes (recipes are checked like non-stand-alone ones)."""
    errors, notes = [], []
    if help_text:
        missing = sorted(help_options(help_text) - catalog_options())
        if missing:
            errors.append(f"options in --help but not in the catalog: {', '.join(missing)}")
    for cid, wl, feats, _purpose, standalone in all_runs():
        fs = set(feats)
        unknown = fs - set(cat.F)
        if unknown:
            errors.append(f"{cid}: unknown features {sorted(unknown)}")
            continue
        errors += _option_errors(cid, wl, feats)
        hit = violations(fs)
        if hit and not standalone:
            errors += [f"{cid}: contains {kind} set {sorted(s)} ({src})" for kind, s, src in hit]
        if standalone and not hit and cid != "S1":
            notes.append(f"{cid}: stand-alone but hits no constraint")
    return errors, notes


def coverage():
    """(maximal combinations, options they cover, options any combination covers, compatible pairs, covered pairs)."""
    main = [c for c in cat.COMBOS if not c[4]]
    covered = {f for c in main for f in c[2]}
    any_cov = {f for c in cat.COMBOS for f in c[2]}
    pair_feats = [fid for fid, f in cat.F.items() if f["group"] in PAIR_GROUPS and not f["helper"]]
    compatible = [p for p in itertools.combinations(sorted(pair_feats), 2) if legal_with(set(p))]
    pairs_cov = {p for c in main for p in itertools.combinations(sorted(set(c[2]) & set(pair_feats)), 2)}
    return main, covered, any_cov, compatible, pairs_cov

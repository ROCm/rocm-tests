# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Condense a results directory into one reference-run text file in a suite's committed logs/.

``python3 -m hftest.evidence <results_dir> <logs_dir> [--max-kib K]``

Writes ``<logs_dir>/reference-run.txt`` with the run's ``summary.md`` (environment, per-scenario
results, regressions and findings) followed by its ``console.txt`` (pytest output). Per-worker
logs, command logs, ``results.json`` and ``junit.xml`` stay in the git-ignored ``results/``
directory. An oversized console log is truncated (head and tail kept) to keep the file reviewable.
User names, home directories, checkout paths and the host name are replaced by placeholders, so
the committed file carries nothing specific to the machine or the person who made the run.
"""

import argparse
import getpass
import os
import re
import socket

OUT_NAME = "reference-run.txt"
SECTIONS = (
    ("summary.md", "SUMMARY (summary.md)"),
    ("console.txt", "CONSOLE (console.txt)"),
)


def scrub(text):
    """Replace user, host and checkout-specific strings with generic placeholders."""
    text = re.sub(r"(/[^\s:]*?)/test_contents/", "<repo>/test_contents/", text)
    text = re.sub(r"/(?:home|Users)/[^/\s:]+", "/home/<user>", text)
    text = re.sub(r"(/(?:var/)?tmp/hftest-(?:nvme-claims-)?)[A-Za-z0-9._]+", r"\1<user>", text)
    text = re.sub(r"(/mnt/hftest-)[A-Za-z0-9._]+", r"\1<user>", text)
    names = {socket.gethostname(), socket.gethostname().split(".")[0]}
    for user in {getpass.getuser(), os.environ.get("USER", "")}:
        if len(user) > 2:
            names.add(user)
    for n in sorted((n for n in names if len(n) > 2), key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", "<host-or-user>", text)
    return text


def _read(path, max_bytes):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) > max_bytes:
        half = max_bytes // 2
        cut = len(data) - 2 * half
        data = data[:half] + f"\n\n[... {cut} bytes truncated ...]\n\n".encode() + data[-half:]
    return scrub(data.decode("utf-8", errors="replace")).rstrip() + "\n"


def collect(results_dir, logs_dir, max_kib=256):
    """Write logs_dir/reference-run.txt and return its path."""
    os.makedirs(logs_dir, exist_ok=True)
    out = os.path.join(logs_dir, OUT_NAME)
    parts = []
    for name, title in SECTIONS:
        src = os.path.join(results_dir, name)
        if os.path.isfile(src):
            bar = "=" * 78
            parts.append(f"{bar}\n{title}\n{bar}\n\n{_read(src, max_kib * 1024)}")
    if not parts:
        raise SystemExit(f"{results_dir}: no summary.md or console.txt to collect")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    os.replace(tmp, out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_dir")
    p.add_argument("logs_dir")
    p.add_argument("--max-kib", type=int, default=256, help="cap per section (default 256)")
    a = p.parse_args()
    print(f"wrote {collect(a.results_dir, a.logs_dir, a.max_kib)}")


if __name__ == "__main__":
    main()

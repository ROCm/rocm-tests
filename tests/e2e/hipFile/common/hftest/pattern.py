# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host-side copy of the data pattern in kernels.hip (must stay bit-identical)."""

import errno
import hashlib
import os

import numpy as np

_C1 = np.uint64(0x9E3779B97F4A7C15)
_C2 = np.uint64(0xBF58476D1CE4E5B9)
CHUNK = 64 << 20


def pattern_bytes(seed, offset, n):
    """Bytes [offset, offset+n) of the pattern stream for `seed`."""
    first_word = offset >> 3
    last_word = (offset + n + 7) >> 3
    with np.errstate(over="ignore"):
        w = np.arange(first_word, last_word, dtype=np.uint64) * _C1 + np.uint64(seed)
        w ^= w >> np.uint64(29)
        w *= _C2
        w ^= w >> np.uint64(32)
    raw = w.astype("<u8").view(np.uint8)
    start = offset & 7
    end = start + n
    return raw[start:end]


def write_pattern_file(path, size, seed, file_offset=0, sync=True, drop_cache=True):
    """Create (or overwrite a region of) a file with pattern data using normal buffered I/O."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        done = 0
        while done < size:
            n = min(CHUNK, size - done)
            data = memoryview(pattern_bytes(seed, file_offset + done, n).tobytes())
            while data:
                k = os.pwrite(fd, data, file_offset + done)
                if k <= 0:
                    raise OSError(errno.EIO, f"pwrite wrote nothing at {file_offset + done}", path)
                data, done = data[k:], done + k
        if sync:
            os.fsync(fd)
        if drop_cache:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def verify_file(path, size, seed, file_offset=0):
    """Returns (mismatch_count, first_bad_file_offset or None), reading with buffered I/O."""
    fd = os.open(path, os.O_RDONLY)
    bad, first = 0, None
    try:
        done = 0
        while done < size:
            n = min(CHUNK, size - done)
            got = np.frombuffer(os.pread(fd, n, file_offset + done), dtype=np.uint8)
            exp = pattern_bytes(seed, file_offset + done, len(got))
            diff = np.nonzero(got != exp)[0]
            if len(got) < n:
                bad += n - len(got)
                if first is None:
                    first = file_offset + done + len(got)
            if diff.size:
                bad += int(diff.size)
                if first is None:
                    first = file_offset + done + int(diff[0])
            if len(got) < n:
                break
            done += n
    finally:
        os.close(fd)
    return bad, first


def file_sha256(path, size=None, offset=0):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        left = size
        while left is None or left > 0:
            chunk = f.read(CHUNK if left is None else min(CHUNK, left))
            if not chunk:
                break
            h.update(chunk)
            if left is not None:
                left -= len(chunk)
    return h.hexdigest()


def drop_file_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)

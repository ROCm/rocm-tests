# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A stand-in for a hipFile process's statistics server that misbehaves in one chosen way.

Binds the abstract socket ais-stats looks for (``@AISSTATS<pid>``), prints ``READY <pid>``, accepts
one client and answers according to the mode given as the only argument. The test kills it.
"""

import os
import socket
import struct
import sys
import time

HEADER = struct.pack("<i", 1)  # what a real server sends along with the memfd

# Raw replies without a file descriptor, after which the peer closes the connection.
REPLIES = {"close": b"", "short_header": HEADER[:2], "no_fd": HEADER}

# Contents of the statistics memfd. The first 8 bytes are the layout version.
MEMFDS = {
    "memfd_empty": b"",
    "memfd_short": b"\x01" * 16,
    "memfd_corrupt": b"\xff" * 65536,
    "wrong_version": struct.pack("<Q", 99).ljust(65536, b"\0"),
}


def _open_fd(mode):
    if mode == "non_memfd":
        return os.open("/dev/null", os.O_RDONLY)
    fd = os.memfd_create("fake_stats")
    os.write(fd, MEMFDS[mode])
    return fd


def main(mode):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        # The client connects with the whole 108-byte sun_path, so the name is NUL-padded.
        srv.bind((b"\0AISSTATS%08x" % os.getpid()).ljust(108, b"\0"))
        srv.listen(1)
        srv.settimeout(30)
        print("READY", os.getpid(), flush=True)
        conn, _ = srv.accept()
        with conn:
            if mode in REPLIES:
                conn.sendall(REPLIES[mode])
            elif mode != "stall":
                socket.send_fds(conn, [HEADER], [_open_fd(mode)])
            if mode not in REPLIES:
                time.sleep(60)
        time.sleep(60)  # stay alive: a dead target is a different scenario


if __name__ == "__main__":
    main(sys.argv[1])

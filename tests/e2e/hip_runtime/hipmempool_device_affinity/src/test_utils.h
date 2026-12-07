// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Shared helpers for the hipMemPoolImportFromShareableHandle device-affinity
// test suite: CLI parsing, file-based handshake signaling, and
// UNIX-domain-socket fd-passing (SCM_RIGHTS).
//
// The fd-passing helpers exist because hipMemPoolExportToShareableHandle's
// POSIX-fd handle -- unlike hipIpcMemHandle_t's opaque byte blob -- is only a
// valid reference inside the exporting process's file-descriptor table.
// Genuine cross-process sharing requires SCM_RIGHTS over a UNIX domain
// socket; writing the raw int to a file does not work, because fd numbers
// are per-process table indices, not globally meaningful values.
#pragma once

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/uio.h>
#include <unistd.h>

inline void hip_die(hipError_t e, const char *file, int line) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error: %s at %s:%d\n", hipGetErrorString(e), file, line);
        std::exit(1);
    }
}

#define HIP_CHECK(cmd) hip_die((cmd), __FILE__, __LINE__)

// ---------------------------------------------------------------------------
// Minimal CLI helpers.
// ---------------------------------------------------------------------------
inline bool arg_flag(int argc, char **argv, const char *flag) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return true;
    return false;
}

inline int arg_int(int argc, char **argv, const char *key, int def) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], key) == 0) return std::atoi(argv[i + 1]);
    return def;
}

inline const char *arg_str(int argc, char **argv, const char *key, const char *def) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], key) == 0) return argv[i + 1];
    return def;
}

// ---------------------------------------------------------------------------
// File-based coordination (producer/consumer handshake).
// ---------------------------------------------------------------------------
inline bool wait_for_file(const std::string &path, int timeout_sec) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (std::chrono::steady_clock::now() < deadline) {
        FILE *f = std::fopen(path.c_str(), "r");
        if (f) {
            std::fclose(f);
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

inline void signal_file(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "w");
    if (f) {
        std::fprintf(f, "1\n");
        std::fclose(f);
    }
}

// ---------------------------------------------------------------------------
// UNIX domain socket fd-passing (SCM_RIGHTS).
// ---------------------------------------------------------------------------
inline int unix_listen(const std::string &path) {
    unlink(path.c_str());
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    if (bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 1) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

inline int accept_with_timeout(int listen_fd, int timeout_sec) {
    struct pollfd pfd {
        listen_fd, POLLIN, 0
    };
    int rv = poll(&pfd, 1, timeout_sec * 1000);
    if (rv <= 0) return -1;
    return accept(listen_fd, nullptr, nullptr);
}

inline int unix_connect(const std::string &path, int timeout_sec) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (std::chrono::steady_clock::now() < deadline) {
        int fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        struct sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
        if (connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0) return fd;
        close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return -1;
}

// Sends a single open file descriptor over a connected AF_UNIX stream socket.
inline bool send_fd(int sock, int fd_to_send) {
    char dummy = 'x';
    struct iovec iov {
        &dummy, 1
    };
    char cmsgbuf[CMSG_SPACE(sizeof(int))];
    std::memset(cmsgbuf, 0, sizeof(cmsgbuf));

    struct msghdr msg {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsgbuf;
    msg.msg_controllen = sizeof(cmsgbuf);

    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), &fd_to_send, sizeof(int));

    return sendmsg(sock, &msg, 0) >= 0;
}

// Receives a single file descriptor sent via send_fd(); returns -1 on failure.
inline int recv_fd(int sock) {
    char dummy = 0;
    struct iovec iov {
        &dummy, 1
    };
    char cmsgbuf[CMSG_SPACE(sizeof(int))];
    std::memset(cmsgbuf, 0, sizeof(cmsgbuf));

    struct msghdr msg {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsgbuf;
    msg.msg_controllen = sizeof(cmsgbuf);

    if (recvmsg(sock, &msg, 0) <= 0) return -1;

    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) return -1;

    int received_fd = -1;
    std::memcpy(&received_fd, CMSG_DATA(cmsg), sizeof(int));
    return received_fd;
}

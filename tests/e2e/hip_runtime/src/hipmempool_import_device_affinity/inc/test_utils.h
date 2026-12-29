// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Shared helpers for hipMemPool import device-affinity tests.
// HIP_CHECK aborts on HIP errors. wait_for_file/signal_file coordinate
// producer/consumer handshakes. send_fd/recv_fd pass a POSIX file descriptor
// via SCM_RIGHTS — hipMemPoolExportToShareableHandle returns a process-local
// fd that is not valid across process boundaries when written as an integer.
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

inline bool wait_for_file(const std::string &path, int timeout_sec) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (std::chrono::steady_clock::now() < deadline) {
        FILE *f = std::fopen(path.c_str(), "r");
        if (f) { std::fclose(f); return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

inline void signal_file(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "w");
    if (f) { std::fprintf(f, "1\n"); std::fclose(f); }
}

inline int unix_listen(const std::string &path) {
    // sockaddr_un.sun_path is typically 108 bytes; reject oversize paths early.
    if (path.size() >= sizeof(sockaddr_un{}.sun_path)) {
        std::fprintf(stderr, "unix_listen: path too long (%zu >= %zu): %s\n", path.size(),
                     sizeof(sockaddr_un{}.sun_path), path.c_str());
        return -1;
    }
    unlink(path.c_str());
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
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
    struct pollfd pfd{listen_fd, POLLIN, 0};
    int rv = poll(&pfd, 1, timeout_sec * 1000);
    if (rv <= 0) return -1;
    return accept(listen_fd, nullptr, nullptr);
}

inline int unix_connect(const std::string &path, int timeout_sec) {
    // Match unix_listen: reject oversize sun_path early (typically 108 bytes).
    if (path.size() >= sizeof(sockaddr_un{}.sun_path)) {
        std::fprintf(stderr, "unix_connect: path too long (%zu >= %zu): %s\n", path.size(),
                     sizeof(sockaddr_un{}.sun_path), path.c_str());
        return -1;
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    while (std::chrono::steady_clock::now() < deadline) {
        int fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
        if (connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0)
            return fd;
        close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return -1;
}

inline bool send_fd(int sock, int fd_to_send) {
    char dummy = 'x';
    struct iovec iov{&dummy, 1};
    char cmsgbuf[CMSG_SPACE(sizeof(int))];
    std::memset(cmsgbuf, 0, sizeof(cmsgbuf));

    struct msghdr msg{};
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

inline int recv_fd(int sock) {
    char dummy = 0;
    struct iovec iov{&dummy, 1};
    char cmsgbuf[CMSG_SPACE(sizeof(int))];
    std::memset(cmsgbuf, 0, sizeof(cmsgbuf));

    struct msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsgbuf;
    msg.msg_controllen = sizeof(cmsgbuf);

    if (recvmsg(sock, &msg, 0) <= 0) return -1;

    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS)
        return -1;

    int received_fd = -1;
    std::memcpy(&received_fd, CMSG_DATA(cmsg), sizeof(int));
    return received_fd;
}

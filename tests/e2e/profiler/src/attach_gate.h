// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Attach gate for C++ workloads (the protocol of the attach-session driver in tests/common/profiler/node_helper/attach_session.py).
//
// With PROFILER_TEST_ATTACH_GATE=<file>: test_attach_gate() prints "GATE pid=<pid>" and waits (up to 120 s) for <file> while the
// harness attaches a profiler; test_detach_gate() prints "DETACH pid=<pid>" and waits (up to 300 s, longer than the harness waits for the detach) for <file>.detached
// while it detaches; when the file never appears it prints "GATE_TIMEOUT what=<GATE|DETACH> pid=<pid> waited_s=<s>" and
// goes on (the workload then ran without the attach or detach it waited for). Without the variable both return at once. Call test_attach_gate() after the first HIP call: the
// attach thread exists only once the GPU runtime is up.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

inline void test_gate_wait(const char* what, const char* suffix, int limit_10ms)
{
    const char* gate = getenv("PROFILER_TEST_ATTACH_GATE");
    if(!gate || !*gate) return;
    std::string path = std::string(gate) + suffix;
    printf("%s pid=%d\n", what, getpid());
    fflush(stdout);
    int i = 0;
    for(; i < limit_10ms && access(path.c_str(), F_OK) != 0; ++i)
        usleep(10000);
    if(access(path.c_str(), F_OK) != 0)
    {
        printf("GATE_TIMEOUT what=%s pid=%d waited_s=%d\n", what, getpid(), i / 100);
        fflush(stdout);
    }
}

inline void test_attach_gate() { test_gate_wait("GATE", "", 12000); }
inline void test_detach_gate() { test_gate_wait("DETACH", ".detached", 30000); }

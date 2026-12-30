// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Minimal rocprofiler-sdk tool: kernel-dispatch records into one buffer with a chosen size and policy.
// Loaded with ROCP_TOOL_LIBRARIES=<path to this library>. Environment:
//   DISCARD_CLIENT_POLICY        discard (default) or lossless
//   DISCARD_CLIENT_BUFFER_BYTES  buffer size in bytes (default 8192); the watermark is half of it
// At exit it prints one line:
//   DISCARD_CLIENT policy=<p> buffer_bytes=<n> delivered=<records received> dropped=<last drop_count reported>
//       callbacks=<buffer callbacks>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
rocprofiler_context_id_t ctx       = {};
rocprofiler_buffer_id_t  buf       = {};
bool                     lossless  = false;
size_t                   buf_bytes = 8192;
std::atomic<uint64_t>    delivered{0};
std::atomic<uint64_t>    dropped{0};
std::atomic<uint64_t>    callbacks{0};

void
on_records(rocprofiler_context_id_t,
           rocprofiler_buffer_id_t,
           rocprofiler_record_header_t** headers,
           size_t                        n,
           void*,
           uint64_t drop_count)
{
    for(size_t i = 0; i < n; ++i)
        if(headers[i]->category == ROCPROFILER_BUFFER_CATEGORY_TRACING &&
           headers[i]->kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH)
            ++delivered;
    uint64_t d = dropped.load();
    while(drop_count > d && !dropped.compare_exchange_weak(d, drop_count))
    {}
    ++callbacks;
}

void
check(rocprofiler_status_t s, const char* what)
{
    if(s != ROCPROFILER_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "DISCARD_CLIENT error: %s: %s\n", what, rocprofiler_get_status_string(s));
        std::exit(3);
    }
}

int
tool_init(rocprofiler_client_finalize_t, void*)
{
    const char* p = std::getenv("DISCARD_CLIENT_POLICY");
    lossless      = p && std::strcmp(p, "lossless") == 0;
    if(const char* b = std::getenv("DISCARD_CLIENT_BUFFER_BYTES")) buf_bytes = std::strtoull(b, nullptr, 10);
    check(rocprofiler_create_context(&ctx), "create context");
    check(rocprofiler_create_buffer(ctx,
                                    buf_bytes,
                                    buf_bytes / 2,
                                    lossless ? ROCPROFILER_BUFFER_POLICY_LOSSLESS
                                             : ROCPROFILER_BUFFER_POLICY_DISCARD,
                                    on_records,
                                    nullptr,
                                    &buf),
          "create buffer");
    check(rocprofiler_configure_buffer_tracing_service(
              ctx, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, buf),
          "configure kernel dispatch tracing");
    check(rocprofiler_start_context(ctx), "start context");
    return 0;
}

void
tool_fini(void*)
{
    rocprofiler_flush_buffer(buf);
    std::printf("DISCARD_CLIENT policy=%s buffer_bytes=%zu delivered=%llu dropped=%llu callbacks=%llu\n",
                lossless ? "lossless" : "discard",
                buf_bytes,
                static_cast<unsigned long long>(delivered.load()),
                static_cast<unsigned long long>(dropped.load()),
                static_cast<unsigned long long>(callbacks.load()));
    std::fflush(stdout);
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* id)
{
    id->name = "discard_policy_client";
    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, nullptr};
    return &cfg;
}

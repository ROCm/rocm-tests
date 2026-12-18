// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared helpers for the hipstdpar zero-size allocation probe.
//
// Every binary reports its verdict as one sentinel-prefixed JSON line, so the
// harness can find it among HIP runtime banners and a crash's stack dump.

#pragma once

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <string>

namespace zsa {

constexpr const char* result_prefix = "##ZERO_SIZE_RESULT##";

// --hipstdpar-interpose-alloc replaces allocation calls after optimization. An
// allocation whose result is never used can be removed before that happens, so
// every pointer under test is published through a volatile.
inline void* volatile published{};

template <class T>
T* publish(T* p) {
    published = const_cast<void*>(static_cast<const volatile void*>(p));
    return p;
}

// Compilers may assume malloc/calloc leave errno unchanged, and they are only
// interposed after optimization, so errno is accessed through a volatile.
inline volatile int& error_number() {
    return errno;
}

// realloc(nullptr, n) is folded into malloc(n) before interposition unless the
// null pointer is opaque to the optimizer.
inline void* volatile null_pointer{};

class Record {
   public:
    Record& status(bool ok) {
        passed_ = ok;
        return add("status", ok ? "pass" : "fail");
    }

    bool passed() const { return passed_; }

    Record& add(const char* key, const std::string& value) {
        field(key);
        body_ += '"';
        for (const char c : value) {
            if (c == '"' || c == '\\') {
                body_ += '\\';
                body_ += c;
            } else if (static_cast<unsigned char>(c) < 0x20) {
                body_ += ' ';
            } else {
                body_ += c;
            }
        }
        body_ += '"';
        return *this;
    }

    Record& add(const char* key, const char* value) {
        return add(key, std::string(value ? value : ""));
    }

    Record& add(const char* key, bool value) {
        field(key);
        body_ += value ? "true" : "false";
        return *this;
    }

    Record& add(const char* key, long long value) {
        field(key);
        body_ += std::to_string(value);
        return *this;
    }

    Record& add(const char* key, int value) { return add(key, static_cast<long long>(value)); }

    // JSON has no NaN or infinity.
    Record& add(const char* key, double value) {
        char text[64];
        std::snprintf(text, sizeof(text), "%.17g", value);
        field(key);
        body_ += std::isfinite(value) ? text : "null";
        return *this;
    }

    void emit() const {
        std::printf("%s {%s}\n", result_prefix, body_.c_str());
        std::fflush(stdout);
    }

   private:
    void field(const char* key) {
        if (!body_.empty()) {
            body_ += ", ";
        }
        body_ += '"';
        body_ += key;
        body_ += "\": ";
    }

    std::string body_;
    bool passed_ = false;
};

}  // namespace zsa

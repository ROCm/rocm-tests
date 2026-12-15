// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// hipstdpar zero-size allocation probe: one zero-size allocation per process.
//
//   zero_size_probe <case>   run one case and print its verdict line
//   zero_size_probe list     print the case names, one per line
//
// Each case runs in its own process because a broken interposer does not only
// throw: its nothrow paths can fall off the end of a function, so a single bad
// case can take the whole process down.
//
// C++ cases must return a non-null pointer without throwing. C cases may return
// either a null pointer or a unique one, but must not fail with ENOMEM; the
// harness also checks that interposition gives the same null/non-null answer as
// a build of this file without --hipstdpar-interpose-alloc.

#include <malloc.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>

#include "zero_size_support.hpp"

namespace {

constexpr std::size_t alignment = 64;

struct alignas(alignment) OverAligned {
    char payload;
};

bool aligned(const void* p, std::size_t to) {
    return reinterpret_cast<std::uintptr_t>(p) % to == 0;
}

zsa::Record cxx_result(const char* name, const void* p, bool ok, const char* failure = nullptr) {
    zsa::Record r;
    r.add("case", name).add("family", "cxx").status(ok).add("returned_null", p == nullptr);
    if (!ok) {
        r.add("reason", failure ? failure
                                : (p == nullptr ? "returned a null pointer"
                                                : "returned a misaligned pointer"));
    }
    return r;
}

zsa::Record c_result(const char* name, const void* p, int error) {
    const bool enomem = p == nullptr && error == ENOMEM;
    zsa::Record r;
    r.add("case", name)
        .add("family", "c")
        .status(!enomem)
        .add("returned_null", p == nullptr)
        .add("errno", error)
        .add("errno_name", error == 0 ? "0" : (error == ENOMEM ? "ENOMEM" : std::strerror(error)));
    if (enomem) {
        r.add("reason", "zero-size request failed with ENOMEM");
    }
    return r;
}

zsa::Record operator_new() {
    void* p = zsa::publish(::operator new(0));
    zsa::Record r = cxx_result("operator_new", p, p != nullptr);
    ::operator delete(p);
    return r;
}

zsa::Record operator_new_array() {
    int* p = zsa::publish(new int[0]);
    zsa::Record r = cxx_result("operator_new_array", p, p != nullptr);
    delete[] p;
    return r;
}

zsa::Record operator_new_distinct() {
    void* p = zsa::publish(::operator new(0));
    void* q = zsa::publish(::operator new(0));
    const bool ok = p != nullptr && q != nullptr && p != q;
    zsa::Record r = cxx_result("operator_new_distinct", p, ok,
                               "two operator new(0) calls must return distinct non-null pointers");
    ::operator delete(q);
    ::operator delete(p);
    return r;
}

zsa::Record operator_new_aligned() {
    void* p = zsa::publish(::operator new (0, std::align_val_t{alignment}));
    zsa::Record r = cxx_result("operator_new_aligned", p, p != nullptr && aligned(p, alignment));
    ::operator delete (p, std::align_val_t{alignment});
    return r;
}

zsa::Record operator_new_array_overaligned() {
    OverAligned* p = zsa::publish(new OverAligned[0]);
    zsa::Record r =
        cxx_result("operator_new_array_overaligned", p, p != nullptr && aligned(p, alignment));
    delete[] p;
    return r;
}

zsa::Record operator_new_nothrow() {
    void* p = zsa::publish(::operator new(0, std::nothrow));
    zsa::Record r = cxx_result("operator_new_nothrow", p, p != nullptr);
    ::operator delete(p);
    return r;
}

zsa::Record operator_new_aligned_nothrow() {
    void* p = zsa::publish(::operator new (0, std::align_val_t{alignment}, std::nothrow));
    zsa::Record r =
        cxx_result("operator_new_aligned_nothrow", p, p != nullptr && aligned(p, alignment));
    ::operator delete (p, std::align_val_t{alignment});
    return r;
}

zsa::Record allocator_allocate() {
    // The pointer std::allocator<T>::allocate(0) returns is unspecified; the
    // request itself must not throw.
    std::allocator<double> allocator;
    double* p = zsa::publish(allocator.allocate(0));
    zsa::Record r = cxx_result("allocator_allocate", p, true);
    allocator.deallocate(p, 0);
    return r;
}

zsa::Record c_malloc() {
    zsa::error_number() = 0;
    void* p = zsa::publish(std::malloc(0));
    zsa::Record r = c_result("malloc", p, zsa::error_number());
    std::free(p);
    return r;
}

zsa::Record c_calloc() {
    zsa::error_number() = 0;
    void* p = zsa::publish(std::calloc(0, 0));
    zsa::Record r = c_result("calloc", p, zsa::error_number());
    std::free(p);
    return r;
}

zsa::Record c_aligned_alloc() {
    zsa::error_number() = 0;
    void* p = zsa::publish(std::aligned_alloc(alignment, 0));
    zsa::Record r = c_result("aligned_alloc", p, zsa::error_number());
    std::free(p);
    return r;
}

zsa::Record c_memalign() {
    zsa::error_number() = 0;
    void* p = zsa::publish(memalign(alignment, 0));
    zsa::Record r = c_result("memalign", p, zsa::error_number());
    std::free(p);
    return r;
}

zsa::Record c_realloc_null() {
    zsa::error_number() = 0;
    void* p = zsa::publish(std::realloc(zsa::null_pointer, 0));
    zsa::Record r = c_result("realloc_null", p, zsa::error_number());
    std::free(p);
    return r;
}

zsa::Record c_reallocarray_null() {
    zsa::error_number() = 0;
    void* p = zsa::publish(reallocarray(zsa::null_pointer, 0, sizeof(double)));
    zsa::Record r = c_result("reallocarray_null", p, zsa::error_number());
    std::free(p);
    return r;
}

zsa::Record c_posix_memalign() {
    // posix_memalign reports failure through its return value and must store
    // the result, null or not, into *p on success.
    static char marker;
    void* const untouched = &marker;
    void* p = untouched;
    const int rc = posix_memalign(&p, alignment, 0);
    zsa::publish(p);
    const bool stored = p != untouched;
    zsa::Record r;
    r.add("case", "posix_memalign")
        .add("family", "c")
        .status(rc == 0 && stored)
        .add("returned_null", stored && p == nullptr)
        .add("rc", rc)
        .add("stored", stored);
    if (rc != 0) {
        r.add("reason", std::string("returned ") + (rc == ENOMEM ? "ENOMEM" : std::strerror(rc)));
    } else if (!stored) {
        r.add("reason", "returned 0 without storing a pointer");
    }
    // *p is unspecified after a failed call.
    if (rc == 0 && stored) {
        std::free(p);
    }
    return r;
}

struct Case {
    const char* name;
    zsa::Record (*run)();
};

constexpr Case cases[] = {
    {"operator_new", operator_new},
    {"operator_new_array", operator_new_array},
    {"operator_new_distinct", operator_new_distinct},
    {"operator_new_aligned", operator_new_aligned},
    {"operator_new_array_overaligned", operator_new_array_overaligned},
    {"operator_new_nothrow", operator_new_nothrow},
    {"operator_new_aligned_nothrow", operator_new_aligned_nothrow},
    {"allocator_allocate", allocator_allocate},
    {"malloc", c_malloc},
    {"calloc", c_calloc},
    {"aligned_alloc", c_aligned_alloc},
    {"memalign", c_memalign},
    {"posix_memalign", c_posix_memalign},
    {"realloc_null", c_realloc_null},
    {"reallocarray_null", c_reallocarray_null},
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <case>|list\n", argv[0]);
        return 2;
    }
    const std::string wanted = argv[1];
    if (wanted == "list") {
        for (const Case& c : cases) {
            std::printf("%s\n", c.name);
        }
        return 0;
    }
    for (const Case& c : cases) {
        if (wanted != c.name) {
            continue;
        }
        try {
            const zsa::Record r = c.run();
            r.emit();
            return r.passed() ? 0 : 1;
        } catch (const std::exception& e) {
            zsa::Record r;
            r.add("case", c.name)
                .status(false)
                .add("threw", true)
                .add("what", e.what())
                .add("reason", "zero-size allocation threw");
            r.emit();
            return 1;
        }
    }
    std::fprintf(stderr, "unknown case '%s'\n", wanted.c_str());
    return 2;
}

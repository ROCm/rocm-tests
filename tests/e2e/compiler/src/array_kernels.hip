/*
 *   Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *  SPDX-License-Identifier:  MIT
*/

/*
    TEST DESCRIPTION: This script is to compile and validate std::array in device code in different aspects.
*/

#include "hip/hip_runtime.h"
#include <cstdio>
#include <array>
#include <cassert>
#include <complex>
#include <tuple>

#if __cplusplus >= 201103L

#if __cplusplus >= 201402L
#define TEST(expr)                                                             \
  do {                                                                         \
    size_t M = expr;                                                           \
    (void)(M);                                                                 \
    constexpr size_t N = expr;                                                 \
    (void)(N);                                                                 \
  } while (0)
#define MAYBE_CONSTEXPR constexpr
#else
#define TEST(expr)                                                             \
  do {                                                                         \
    size_t M = expr;                                                           \
    (void)(M);                                                                 \
  } while (0)
#define MAYBE_CONSTEXPR
#endif

MAYBE_CONSTEXPR __host__ __device__ size_t test_int() {
    // Before C++17 only "operator[] const" is constexpr (thus available on
    // device).
    #if __cplusplus < 201703L
      const
    #endif
          std::array<int, 1> A = {42};

      size_t N = A.size();
      assert(N == 1);

    #if __cplusplus >= 201402L
      int fst = A[0];
      assert(fst == 42);
    #endif

    #if __cplusplus >= 201703L
      A[0] = 4;
      int snd = A[0];
      assert(snd == 4);
    #endif
      return N;

}

MAYBE_CONSTEXPR __host__ __device__ size_t test_float() {
    // Before C++17 only "operator[] const" is constexpr (thus available on
    // device).
    #if __cplusplus < 201703L
      const
    #endif
          std::array<float, 1> f = {3.14f};

      size_t N = f.size();
      assert(N == 1);

    #if __cplusplus >= 201402L
      float fst = f[0];
      assert(fst == 3.14f);
    #endif

    #if __cplusplus >= 201703L
      f[0] = 4.1f;
      float snd = f[0];
      assert(snd == 4.1f);
    #endif
      return N;
}

MAYBE_CONSTEXPR __host__ __device__ size_t test_double() {
    // Before C++17 only "operator[] const" is constexpr (thus available on
    // device).
    #if __cplusplus < 201703L
      const
    #endif
          std::array<double, 1> d = {2.718281828459045};

      size_t N = d.size();
      assert(N == 1);

    #if __cplusplus >= 201402L
      double fst = d[0];
      assert(fst == 2.718281828459045);
    #endif

    #if __cplusplus >= 201703L
      d[0] = 3.718281828459045;
      double snd = d[0];
      assert(snd == 3.718281828459045); 
    #endif
      return N;
}

MAYBE_CONSTEXPR __host__ __device__ size_t test_char() {
    // Before C++17 only "operator[] const" is constexpr (thus available on
    // device).
    #if __cplusplus < 201703L
      const
    #endif
          std::array<char, 1> c = {'z'};

      size_t N = c.size();
      assert(N == 1);

    #if __cplusplus >= 201402L
      char fst = c[0];
      assert(fst == 'z');
    #endif

    #if __cplusplus >= 201703L
      c[0] = 'y';
      char snd = c[0];
      assert(snd == 'y');
    #endif
      return N;
}

MAYBE_CONSTEXPR __host__ __device__ size_t test_array_of_arrays() {
    // Before C++17 only "operator[] const" is constexpr (thus available on
    // device).
    #if __cplusplus < 201703L
      const
    #endif
          std::array<std::array<int, 4>, 1> v = {{{1, 2, 3, 4}}};

      size_t N = v.size();
      assert(N == 1);

    #if __cplusplus >= 201402L
      int fst = v[0][3];
      assert(fst == 4);
    #endif

    #if __cplusplus >= 201703L
      v[0][3] = 5;
      int snd = v[0][3];
      assert(snd == 5);
    #endif
      return N;
}

MAYBE_CONSTEXPR __host__ __device__ size_t test_bool() {
    // Before C++17 only "operator[] const" is constexpr (thus available on
    // device).
    #if __cplusplus < 201703L
      const
    #endif
          std::array<bool, 1> b = {true};

      size_t N = b.size();
      assert(N == 1);

    #if __cplusplus >= 201402L
      bool fst = b[0];
      assert(fst == true);
    #endif

    #if __cplusplus >= 201703L
      b[0] = true;
      bool snd = b[0];
      assert(snd == true);
    #endif
      return N;
}

MAYBE_CONSTEXPR __host__ __device__ size_t test_array_of_complex() {
    // Using std::array of std::complex<double>
    #if __cplusplus < 201703L
      const
    #endif 

    // Properly initialize std::complex<double> values for the array
    std::array<std::complex<double>, 4> v = {
        std::complex<double>(1.0, 2.0), 
        std::complex<double>(3.0, 4.0), 
        std::complex<double>(5.0, 6.0), 
        std::complex<double>(7.0, 8.0)
    };

    size_t N = v.size();
    assert(N == 4); // Verify size of the array

    #if __cplusplus >= 201402L
      std::complex<double> fst = v[3]; // Access the last element
      assert(fst == std::complex<double>(7.0, 8.0));
    #endif 

    #if __cplusplus >= 201703L
      // Modify the last element
      v[3] = std::complex<double>(5.0, 5.0); // Change value using std::complex constructor
      std::complex<double> snd = v[3];
      assert(snd == std::complex<double>(5.0, 5.0));
    #endif 

    return N;
}

MAYBE_CONSTEXPR __host__ __device__ size_t test_tuple() {
#if __cplusplus >= 201703L
    std::array<std::tuple<int, float>, 1> tup = {std::make_tuple(1, 3.14f)};
    assert(std::get<0>(tup[0]) == 1);
    assert(std::get<1>(tup[0]) == 3.14f);
#endif
    return 1;  // successful completion
}

// Templated function to test std::array with a given type
template <typename T>
MAYBE_CONSTEXPR __host__ __device__ size_t test_array_template() {
  #if __cplusplus < 201703L
    const
  #endif 
  std::array<T, 4> A = {T(0), T(1), T(2), T(3)};
  size_t N = A.size();
  assert(N == 4);

#if __cplusplus >= 201402L
  T fst = A[0];
  assert(fst == T(0));
#endif

#if __cplusplus >= 201703L
  A[0] = T(4);
  T snd = A[0];
  assert(snd == T(4));
#endif
  return N;
}

__host__ __device__ void do_all_tests() {
    TEST(test_int());
    TEST(test_float());
    TEST(test_double());
    TEST(test_char());
    TEST(test_bool());

    // array of arrays, std::complex
    #if __cplusplus >= 201103L
    TEST(test_array_of_arrays());
    TEST(test_array_of_complex());
    #endif

    // std::tuple
    #if __cplusplus >= 201703L
    TEST(test_tuple());
    #endif

      // Call the templated test_array function with different types
    TEST(test_array_template<int>());
    TEST(test_array_template<float>());
    TEST(test_array_template<double>());
    TEST(test_array_template<char>());
}

__global__ void kernel() {
    do_all_tests();
}

int main() {
    kernel<<<32, 32>>>();
    hipError_t launch = hipGetLastError();
    if (launch != hipSuccess) {
        printf("HIP error %d\n", (int)launch);
        return 1;
    }
    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        printf("HIP error %d\n", (int)err);
        return 1;
    }

    do_all_tests();
    printf("Success!\n");
    return 0;
}
#else
int main() {
    printf("Success!\n");
    return 0;
}
#endif


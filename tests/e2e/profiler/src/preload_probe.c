// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <stdio.h>

__attribute__((constructor)) static void preload_probe(void) { fprintf(stderr, "PRELOAD_PROBE_LOADED\n"); }

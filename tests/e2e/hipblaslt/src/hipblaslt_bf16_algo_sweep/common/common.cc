// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common/common_utils.hpp"

XLogMessage::XLogMessage(const char* fname, int line, int/* severity*/) :
  fname_(fname), line_(line) { }

XLogMessage::~XLogMessage() {
  fprintf(stderr, "[%s:%d] %s\n", fname_, line_, str().c_str());
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common.hpp"
#include <iostream>
#include <unistd.h>
int main(){
  std::string s="Process 42 PASID 42:\n  Compute queue on device 483a\n"
  "    00000000: 00000000 00000000 00000000 00000000 00000000 00000000 00000000 00000000\n"
  "    000002a0: 00000000 00000000 00000000 00001000 00000001 00000000 00000eec 00001000\n"
  "    000004a0: 00000000 00000000 00000000 00000000 03f2b6d7 00000000 03f2bceb 00000000\n"
  "    000004c0: 0439da13 00000000 0439db43 00000000 00000000 00000000 00000000 00000000\n";
  auto v=cwsr::parse_mqds(s,42,0x483a);
  bool ok=v.size()==1&&v[0].ctx_base==0x100001000ULL&&v[0].stack_offset==0xeec&&
    v[0].stack_size==0x1000&&v[0].save_start==0x03f2b6d7&&v[0].save_end==0x03f2bceb&&
    v[0].restore_start==0x0439da13&&v[0].restore_end==0x0439db43;
  std::cout<<(ok?"PASS":"FAIL")<<": gfx1250 MQD fixture\n";return ok?0:1;
}

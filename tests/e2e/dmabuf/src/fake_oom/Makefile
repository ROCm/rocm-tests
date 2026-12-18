# Cross-GPU dma-buf pin userspace binaries (built on the test node).
# Host-only: no device code; link libamdhip64 / libhsa-runtime64 with c++.
ROCM_PATH ?=
ifeq ($(strip $(ROCM_PATH)),)
$(error ROCM_PATH must point to the ROCm install that provides HIP/HSA headers and libs)
endif
CXX ?= c++
REPLICATE := replicate_count_dmabufsize
FAKE_4MB := fake_oom_4mb

CPPFLAGS := -I$(ROCM_PATH)/include -D__HIP_PLATFORM_AMD__
LDFLAGS := -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib
CXXFLAGS := -O2 -Wall -Wextra -std=c++17

.PHONY: all clean

all: $(REPLICATE) $(FAKE_4MB)

$(REPLICATE): replicate_count_dmabufsize.cpp pin_dmabuf_kmod/pin_dmabuf.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< -lamdhip64 -lhsa-runtime64

$(FAKE_4MB): fake_oom_4mb.cpp pin_dmabuf_kmod/pin_dmabuf.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< -lamdhip64 -lhsa-runtime64

clean:
	rm -f $(REPLICATE) $(FAKE_4MB)

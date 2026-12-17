# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Build one bit-extract binary and assembly file per target-id feature combination.
# Usage: make all ROCM_PATH=<rocm> GFX_ID=<gfxid>

ROCM_PATH?=/opt/rocm
HIPCC=$(ROCM_PATH)/bin/hipcc

ifeq ($(strip $(GFX_ID)),)
$(error Missing required argument: GFX_ID. Usage: make all ROCM_PATH=<rocm> GFX_ID=<value>)
endif

HIP_PLATFORM=$(shell $(ROCM_PATH)/bin/hipconfig --platform)

ifeq (${HIP_PLATFORM}, nvcc)
	HIPCC_FLAGS = -gencode=arch=compute_20,code=sm_20
endif

ifeq (${HIP_PLATFORM}, amd)
	HIPCC_FLAGS = -fno-offload-lto
endif

EXE=XANY XOFF XON SON SOFF SONXON SONXOFF SOFFXON SOFFXOFF

XANY: bit_extract.cpp
	$(HIPCC) -S -Wno-everything $(HIPCC_FLAGS) $< -o XANY.s
	$(HIPCC) $(HIPCC_FLAGS) $< -o $@

XOFF: bit_extract.cpp
	$(HIPCC) -S -Wno-everything --offload-arch="$(GFX_ID):xnack-" $(HIPCC_FLAGS) $< -o XOFF.s
	$(HIPCC) --offload-arch="$(GFX_ID):xnack-" $(HIPCC_FLAGS) $< -o $@

XON: bit_extract.cpp
	$(HIPCC) -S -Wno-everything --offload-arch="$(GFX_ID):xnack+" $(HIPCC_FLAGS) $< -o XON.s
	$(HIPCC) --offload-arch="$(GFX_ID):xnack+" $(HIPCC_FLAGS) $< -o $@

SON: bit_extract.cpp
	$(HIPCC) -S -Wno-everything --offload-arch="$(GFX_ID):sramecc+" $(HIPCC_FLAGS) $< -o SON.s
	$(HIPCC) --offload-arch="$(GFX_ID):sramecc+" $(HIPCC_FLAGS) $< -o $@

SOFF: bit_extract.cpp
	$(HIPCC) -S -Wno-everything --offload-arch="$(GFX_ID):sramecc-" $(HIPCC_FLAGS) $< -o SOFF.s
	$(HIPCC) --offload-arch="$(GFX_ID):sramecc-" $(HIPCC_FLAGS) $< -o $@

SONXON: bit_extract.cpp
	$(HIPCC) -S -Wno-everything --offload-arch="$(GFX_ID):sramecc+:xnack+" $(HIPCC_FLAGS) $< -o SONXON.s
	$(HIPCC) --offload-arch="$(GFX_ID):sramecc+:xnack+" $(HIPCC_FLAGS) $< -o $@

SONXOFF: bit_extract.cpp
	$(HIPCC) -S -Wno-everything --offload-arch="$(GFX_ID):sramecc+:xnack-" $(HIPCC_FLAGS) $< -o SONXOFF.s
	$(HIPCC) --offload-arch="$(GFX_ID):sramecc+:xnack-" $(HIPCC_FLAGS) $< -o $@

SOFFXON: bit_extract.cpp
	$(HIPCC) -S -Wno-everything --offload-arch="$(GFX_ID):sramecc-:xnack+" $(HIPCC_FLAGS) $< -o SOFFXON.s
	$(HIPCC) --offload-arch="$(GFX_ID):sramecc-:xnack+" $(HIPCC_FLAGS) $< -o $@

SOFFXOFF: bit_extract.cpp
	$(HIPCC) -S -Wno-everything --offload-arch="$(GFX_ID):sramecc-:xnack-" $(HIPCC_FLAGS) $< -o SOFFXOFF.s
	$(HIPCC) --offload-arch="$(GFX_ID):sramecc-:xnack-" $(HIPCC_FLAGS) $< -o $@

all: $(EXE)

clean:
	rm -f *.o $(EXE)
	rm -rf *.s

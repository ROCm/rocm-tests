# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

FROM rocm/dev-ubuntu-24.04:latest
RUN apt-get update && apt-get install -y --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY src/ src/
ARG GPU_ARCH=gfx942
RUN mkdir -p out && cd out \
    && cmake ../src -DCMAKE_PREFIX_PATH=/opt/rocm -DGPU_ARCH=${GPU_ARCH} \
    && make -j$(nproc) \
    && cp gpu_tenant_workload hip_ipc_test /usr/local/bin/
ENTRYPOINT ["gpu_tenant_workload"]

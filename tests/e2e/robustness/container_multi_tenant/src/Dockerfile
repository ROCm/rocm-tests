# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

FROM rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86
RUN apt-get update && apt-get install -y --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY src/ src/
ARG GPU_ARCH=gfx942
WORKDIR /build/out
RUN cmake ../src -DCMAKE_PREFIX_PATH=/opt/rocm -DGPU_ARCH=${GPU_ARCH} \
    && make -j$(nproc) \
    && cp gpu_tenant_workload hip_ipc_test /usr/local/bin/
RUN useradd --create-home --user-group rocmtest
USER rocmtest
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD test -x /usr/local/bin/gpu_tenant_workload && test -x /usr/local/bin/hip_ipc_test
ENTRYPOINT ["gpu_tenant_workload"]

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configuration constants for IFoE RCCL AllGather test."""

# Message size sweep: 1 GiB through 16 GiB, factor of 2
MESSAGE_SIZES_GIB = [1, 2, 4, 8, 16]

# Bus bandwidth threshold for performance mode (GB/s)
MIN_BUS_BANDWIDTH_GBS = 80.0

# Efficiency threshold (percent)
MIN_EFFICIENCY_PERCENT = 80.0

# Isolation efficiency threshold (percent)
ISOLATION_EFFICIENCY_PERCENT = 60.0

# XRSEC overhead threshold (percent) for compare mode
XRSEC_DELTA_PERCENT = 5.0

# Theoretical bandwidth for 2x400GE fabric (GB/s)
THEORETICAL_BW_GBS = 100.0

# MPI configuration
DEFAULT_MPI_WARMUPS = 2
DEFAULT_MPI_ITERATIONS = 5

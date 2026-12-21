// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// OpenMP-offload proxy for walker-based Monte Carlo codes (QMCPACK's pattern): every step runs 8 small target
// regions over all walkers plus a reduction, and every 10 steps (one block) an MPI_Allreduce of the energy.
//   omp_walkers <steps> [walkers] [elements_per_walker]
// One GPU per rank (set ROCR_VISIBLE_DEVICES per rank). Rank 0 prints:
//   OMPW ranks=<n> steps=<s> step_ms_median=<x> block_ms_median=<y> energy=<e> offloaded=<0|1>
// offloaded=0 (exit 3): at least one rank ran its target regions on the host (no usable device image). steps >= 20.
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static int cmp(const void* a, const void* b) { double d = *(const double*) a - *(const double*) b; return (d > 0) - (d < 0); }

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int steps = argc > 1 ? atoi(argv[1]) : 2000, W = argc > 2 ? atoi(argv[2]) : 512, N = argc > 3 ? atoi(argv[3]) : 2048;
    if(steps < 20) steps = 20;  // the medians below need at least two blocks of 10 steps
    long M = (long) W * N;
    double* pos = malloc(M * sizeof(double));
    double* st = malloc(steps * sizeof(double));
    double* bt = malloc((steps / 10 + 1) * sizeof(double));
    if(!pos || !st || !bt) MPI_Abort(MPI_COMM_WORLD, 1);
    int on_dev = 0, all_dev = 0;
#pragma omp target map(from : on_dev)
    on_dev = !omp_is_initial_device();
    MPI_Allreduce(&on_dev, &all_dev, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    int nb = 0;
    double energy = 0, t_block = MPI_Wtime();
#pragma omp target enter data map(alloc : pos[0:M])
#pragma omp target teams distribute parallel for
    for(long i = 0; i < M; ++i) pos[i] = sin(i * 1e-3 + rank);
    for(int s = 0; s < steps; ++s)
    {
        double t0 = MPI_Wtime();
        for(int k = 1; k <= 8; ++k)
        {
#pragma omp target teams distribute parallel for
            for(long i = 0; i < M; ++i) pos[i] = pos[i] * 0.999 + 1e-3 * sin((double) (i % 1024) * k * 1e-3);
        }
        double e = 0;
#pragma omp target teams distribute parallel for reduction(+ : e) map(tofrom : e)
        for(long i = 0; i < M; ++i) e += pos[i] * pos[i];
        st[s] = 1e3 * (MPI_Wtime() - t0);
        if(s % 10 == 9)
        {
            double g = 0;
            MPI_Allreduce(&e, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            energy = g / ((double) M * size);
            double now = MPI_Wtime();
            bt[nb++] = 1e3 * (now - t_block);
            t_block = now;
        }
    }
#pragma omp target exit data map(delete : pos[0:M])
    int skip = steps / 10;
    qsort(st + skip, steps - skip, sizeof(double), cmp);
    qsort(bt + 1, nb - 1, sizeof(double), cmp);
    if(rank == 0)
        printf("OMPW ranks=%d steps=%d step_ms_median=%.3f block_ms_median=%.3f energy=%.6f offloaded=%d\n", size, steps,
               st[skip + (steps - skip) / 2], bt[1 + (nb - 1) / 2], energy, all_dev);
    MPI_Finalize();
    return all_dev ? 0 : 3;
}

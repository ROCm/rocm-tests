# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Application inputs written by the tests (no input file is copied from an application's sources).

lammps_lj(): a Lennard-Jones melt in reduced units (fcc lattice at density 0.8442, 4 x 20 x 20 x 20 atoms per unit of
the x, y, z scaling variables, temperature 1.44, cutoff 2.5, NVE), built from the commands documented in the LAMMPS
manual; the scale and the step count come from ``-var x/y/z/steps``.
warpx_plasma(): a periodic uniform thermal electron plasma (256 x 256 x 512 cells, 2 particles per cell), built from the
input parameters documented in the WarpX manual; ``max_step`` is given on the command line.
"""

from __future__ import annotations

import base64

from tests.e2e.profiler._context import CaseContext


def lammps_lj() -> str:
    scale = [f"variable     {v} index 8" for v in ("x", "y", "z")] + ["variable     steps index 2000"]
    box = [f"variable     {v}{v} equal 20*${v}" for v in ("x", "y", "z")]
    model = [
        ("units", "lj"),
        ("atom_style", "atomic"),
        ("lattice", "fcc 0.8442"),
        ("region", "box block 0 ${xx} 0 ${yy} 0 ${zz}"),
        ("create_box", "1 box"),
        ("create_atoms", "1 box"),
        ("mass", "1 1.0"),
        ("velocity", "all create 1.44 87287 loop geom"),
        ("pair_style", "lj/cut 2.5"),
        ("pair_coeff", "1 1 1.0 1.0 2.5"),
        ("neighbor", "0.3 bin"),
        ("neigh_modify", "delay 0 every 20 check no"),
        ("fix", "1 all nve"),
        ("thermo", "500"),
        ("run", "100"),
        ("run", "${steps}"),
    ]
    lines = ["# Lennard-Jones melt scaled by x, y, z (32,000 atoms each), run for ${steps} steps.", *scale, *box]
    lines += [f"{k:<12} {v}" for k, v in model]
    return "\n".join(lines) + "\n"


def warpx_plasma() -> str:
    params = {
        "max_step": "400",
        "amr.n_cell": "256 256 512",
        "amr.max_grid_size": "128",
        "amr.blocking_factor": "16",
        "amr.max_level": "0",
        "geometry.dims": "3",
        "geometry.prob_lo": "-40.e-6 -40.e-6 -80.e-6",
        "geometry.prob_hi": "40.e-6 40.e-6 80.e-6",
        "boundary.field_lo": "periodic periodic periodic",
        "boundary.field_hi": "periodic periodic periodic",
        "warpx.verbose": "1",
        "warpx.cfl": "1.0",
        "algo.particle_shape": "1",
        "particles.species_names": "electrons",
        "electrons.species_type": "electron",
        "electrons.injection_style": '"NUniformPerCell"',
        "electrons.num_particles_per_cell_each_dim": "1 1 2",
        "electrons.profile": "constant",
        "electrons.density": "1.e25",
        "electrons.momentum_distribution_type": '"gaussian"',
        "electrons.ux_th": "0.01",
        "electrons.uy_th": "0.01",
        "electrons.uz_th": "0.01",
        "diagnostics.diags_names": "diag1",
        "diag1.intervals": "1000000",
        "diag1.diag_type": "Full",
        "diag1.fields_to_plot": "Ex",
    }
    head = "# Uniform thermal plasma, 256 x 256 x 512 cells, 2 particles per cell, periodic, no diagnostics written."
    return head + "\n" + "\n".join(f"{k} = {v}" for k, v in params.items()) + "\n"


def write(ctx: CaseContext, path: str, text: str) -> None:
    """Write *text* to *path* on the node."""
    b64 = base64.b64encode(text.encode()).decode()
    r = ctx.sh(f"echo {b64} | base64 -d > {path}")
    if not r.ok:
        raise RuntimeError(f"cannot write {path} on the node: {r.stderr[-300:]}")

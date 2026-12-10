# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyFR helpers: case preparation, short logging runs and step-rate measurement."""

from __future__ import annotations

import configparser
import os
import time

import hgl_core as core

MESH_NAME = "couette-flow.msh"
INI_NAME = "couette-flow.ini"
_TIME_INTEGRATOR = "solver-time-integrator"


def pyfr_exe(venv: str) -> str:
    return os.path.join(venv, "bin", "pyfr")


def pyfr_env(venv: str, scheduling: int, log: bool = False) -> dict:
    """Environment for a PyFR run.

    Inherited from the caller (so the GPU selection reaches PyFR) with every
    DEBUG_HIP_GRAPH_* value dropped first: a stray DEBUG_HIP_GRAPH_MIN_OVERLAP in the
    caller's shell silently disables the gate, which would make a collapse-on run
    secretly measure collapse-off. Rule 0 selects the slack gate alone, as in the
    workload runs.
    """
    rocm = core.rocm_path()
    env = {k: v for k, v in os.environ.items() if not k.startswith("DEBUG_HIP_GRAPH_")}
    env.update(
        {
            "PATH": f"{venv}/bin:{rocm}/bin:{env.get('PATH', '/usr/bin:/bin')}",
            "ROCM_PATH": rocm,
            "LD_LIBRARY_PATH": env.get("LD_LIBRARY_PATH") or f"{rocm}/lib",
            "DEBUG_HIP_GRAPH_CLASSIC_PATH": "0",
            "DEBUG_HIP_GRAPH_COLLAPSE_RULE": "0",
            "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING": str(scheduling),
            "AMD_LOG_LEVEL": "5" if log else "0",
        }
    )
    return env


def make_ini(base_ini: str, nsteps: int, out_path: str) -> str:
    """A plugin-free config of exactly ``nsteps`` steps: fixed dt, no controller, no output."""
    cfg = configparser.ConfigParser(inline_comment_prefixes=(";",), interpolation=None)
    cfg.optionxform = str  # type: ignore[assignment,method-assign]  # keep keys case-sensitive
    cfg.read(base_ini)
    dt = cfg.getfloat(_TIME_INTEGRATOR, "dt")
    tstart = cfg.getfloat(_TIME_INTEGRATOR, "tstart", fallback=0.0)
    cfg.set(_TIME_INTEGRATOR, "controller", "none")
    cfg.set(_TIME_INTEGRATOR, "tend", repr(tstart + nsteps * dt))
    for section in [s for s in cfg.sections() if s.startswith("soln-plugin")]:
        cfg.remove_section(section)
    with open(out_path, "w", encoding="utf-8") as fh:
        cfg.write(fh)
    return out_path


def prepare_case(venv: str, case_dir: str) -> tuple[str, str, str]:
    """Import the couette mesh; return (work_dir, mesh, ini).

    Fails when PyFR is missing, the case files are missing or the import fails: the
    test fixture has already installed PyFR, so any of these is a broken setup.
    """
    if not os.access(pyfr_exe(venv), os.X_OK):
        core.fail(f"no pyfr in {venv}")
    msh = os.path.join(case_dir, MESH_NAME)
    ini = os.path.join(case_dir, INI_NAME)
    if not (os.path.isfile(msh) and os.path.isfile(ini)):
        core.fail(f"PyFR couette case files not found in {case_dir}")
    work = core.scratch("pyfr-")
    mesh = os.path.join(work, "couette-flow.pyfrm")
    proc = core.run_bounded(
        [pyfr_exe(venv), "import", msh, mesh], core.DEFAULT_TIMEOUT, env=pyfr_env(venv, 0), cwd=work
    )
    if proc.returncode != 0:
        core.fail(f"pyfr import failed: {proc.stderr.strip()[-600:]}")
    return work, mesh, ini


def pyfr_log(venv: str, work: str, mesh: str, ini: str, scheduling: int, steps: int) -> str:
    """Run PyFR briefly with logging on and return stderr.

    Separate from the timed runs: AMD_LOG_LEVEL=5 costs roughly 10x, so it must never be
    enabled while measuring throughput.
    """
    short = make_ini(ini, steps, os.path.join(work, f"log_{scheduling}.ini"))
    proc = core.run_bounded(
        [pyfr_exe(venv), "run", "-b", "hip", mesh, short],
        core.DEFAULT_TIMEOUT,
        env=pyfr_env(venv, scheduling, log=True),
        cwd=work,
    )
    if proc.returncode != 0:
        core.fail(f"pyfr log run (scheduling={scheduling}) failed: {proc.stderr.strip()[-600:]}")
    return proc.stderr


def _timed_run(venv: str, work: str, mesh: str, ini: str, scheduling: int) -> float | None:
    start = time.perf_counter()
    proc = core.run_bounded(
        [pyfr_exe(venv), "run", "-b", "hip", mesh, ini],
        core.DEFAULT_TIMEOUT,
        env=pyfr_env(venv, scheduling),
        cwd=work,
    )
    if proc.returncode != 0:
        core.say(f"note: pyfr run (scheduling={scheduling}) failed: {proc.stderr.strip()[-400:]}")
        return None
    return time.perf_counter() - start


def steps_per_second(
    venv: str, work: str, mesh: str, ini: str, scheduling: int, steps: tuple[int, int]
) -> float | None:
    """One step-rate measurement, or None when a run failed.

    Times a short and a long run and takes the difference, so one-off startup costs
    (kernel JIT, autotuning) cancel and the steady-state stepping rate remains. A first
    short run is made and discarded to warm those caches.
    """
    short_steps, long_steps = steps
    if long_steps <= short_steps:
        core.fail(f"steps need long > short, got {short_steps} and {long_steps}")
    short_ini = make_ini(ini, short_steps, os.path.join(work, f"bench_{short_steps}.ini"))
    long_ini = make_ini(ini, long_steps, os.path.join(work, f"bench_{long_steps}.ini"))
    if _timed_run(venv, work, mesh, short_ini, scheduling) is None:
        return None
    t_short = _timed_run(venv, work, mesh, short_ini, scheduling)
    t_long = _timed_run(venv, work, mesh, long_ini, scheduling)
    if t_short is None or t_long is None:
        return None
    if t_long <= t_short:
        core.say(
            f"note: long run ({t_long:.2f}s) was not slower than short ({t_short:.2f}s) "
            f"at scheduling={scheduling}; the step counts did not take effect"
        )
        return None
    return (long_steps - short_steps) / (t_long - t_short)

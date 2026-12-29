# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""rocsparse-bench case definitions and output validation.

Each ``BenchTest`` is one routine: a fixed list of ``rocsparse-bench`` argument
sets (cases) and the matrices every case runs on.

``rocsparse-bench`` prints one header line and one value line. Every cell is
left-aligned to a fixed width and never truncated, so a value that fills its
cell runs into the next one (``mac_econ_fwd500`` followed by ``f32_r`` prints as
``mac_econ_fwd500f32_r``). Rows are therefore cut at the header's column start
positions, never split on whitespace.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

ALL_MATRICES: tuple[str, ...] = (
    "amazon0312",
    "Chevron2",
    "Chevron3",
    "Chevron4",
    "mac_econ_fwd500",
    "mc2depi",
    "mplate",
    "nos1",
    "nos2",
    "nos3",
    "nos4",
    "nos5",
    "nos6",
    "nos7",
    "qc2534",
    "rma10",
    "scircuit",
    "shipsec1",
    "sme3Dc",
    "webbase-1M",
    "ASIC_320k",
    "bibd_22_8",
    "bmwcra_1",
    "Chebyshev4",
)

# ELL pads every row to the longest row, so irregular matrices blow up in size.
# These are the regular matrices the library's own ELL benchmark uses.
ELL_MATRICES: tuple[str, ...] = (
    "nos1",
    "nos2",
    "nos3",
    "nos4",
    "nos5",
    "nos6",
    "nos7",
    "Chevron2",
    "Chevron3",
    "qc2534",
    "mplate",
)

# rocsparse-bench skips non-square matrices for csrsv without printing a result.
SQUARE_MATRICES: tuple[str, ...] = tuple(m for m in ALL_MATRICES if m != "bibd_22_8")

# Matrices used by the default (short) sweep; the full sweep uses every matrix of the test.
DEFAULT_MATRICES: tuple[str, ...] = ("nos1", "nos4", "scircuit")

STAT_COLUMNS: tuple[str, ...] = (
    "min_nnz_per_row",
    "max_nnz_per_row",
    "median_nnz_per_row",
    "min_nnz_per_col",
    "max_nnz_per_col",
    "median_nnz_per_col",
)

PRECISION_CTYPE = {"s": "f32_r", "d": "f64_r", "c": "f32_c", "z": "f64_c"}
INDEXTYPE_ITYPE = {"s": "i32", "d": "i64"}

# Name printed in the ``algorithm`` column for each --spmv_alg value.
SPMV_ALG_NAME = {
    0: "default",
    1: "coo",
    2: "csradaptive",
    3: "csrrowsplit",
    4: "ell",
    5: "cooatomic",
    6: "bsr",
    7: "csrlrb",
    8: "csrnnzsplit",
    9: "sell",
}

# Name printed in the ``algorithm`` column for each --spmm_alg value used with -f csrmm.
SPMM_ALG_NAME = {
    1: "csr",
    4: "csrrow_split",
    5: "csrnnz_split",
    9: "csrmerge_path",
}

_SPMV = ("--alpha", "1", "--beta", "0", "--iters", "20")


@dataclass(frozen=True)
class Case:
    name: str
    function: str
    precision: str
    extra_args: tuple[str, ...]
    spmv_alg: int | None = None
    spmm_alg: int | None = None
    indextype: str = "s"
    # rocsparse-bench prints wrong per-row statistics for COO and ELL, and validate_row fails any
    # statistic that is not a non-negative integer, so enable this only for CSR and BSR cases.
    sparsity_stats: bool = False
    # (column, value) pairs the result row must show, so that a flag rocsparse-bench ignores fails the run.
    expect: tuple[tuple[str, str], ...] = ()

    def bench_args(self) -> list[str]:
        args = ["-f", self.function, "--precision", self.precision]
        if self.spmv_alg is not None:
            args += ["--spmv_alg", str(self.spmv_alg)]
        if self.spmm_alg is not None:
            args += ["--spmm_alg", str(self.spmm_alg)]
        if self.indextype != "s":
            args += ["--indextype", self.indextype]
        args += list(self.extra_args)
        if self.sparsity_stats:
            args.append("--sparsity-pattern-statistics")
        return args

    @property
    def expected_ctype(self) -> str:
        return PRECISION_CTYPE[self.precision]

    @property
    def expected_itype(self) -> str:
        return INDEXTYPE_ITYPE[self.indextype]

    @property
    def expected_algorithm(self) -> str | None:
        if self.spmm_alg is not None:
            return SPMM_ALG_NAME[self.spmm_alg]
        return SPMV_ALG_NAME[self.spmv_alg] if self.spmv_alg is not None else None


@dataclass(frozen=True)
class BenchTest:
    routine: str
    matrices: tuple[str, ...]
    cases: tuple[Case, ...]


def _spmv(name: str, function: str, precision: str, stats: bool, **kw) -> Case:
    extra = kw.pop("extra", ())
    return Case(name, function, precision, tuple(extra) + _SPMV, sparsity_stats=stats, **kw)


def _csrmv_cases() -> tuple[Case, ...]:
    algs = [_spmv(f"dcsrmv_alg{a}", "csrmv", "d", True, spmv_alg=a) for a in (0, 2, 3, 7, 8)]
    return tuple(
        [
            *algs,
            _spmv("dcsrmv_i64", "csrmv", "d", True, indextype="d"),
            _spmv("ccsrmv", "csrmv", "c", True),
            _spmv("zcsrmv", "csrmv", "z", True),
        ]
    )


def _coomv_cases() -> tuple[Case, ...]:
    algs = [_spmv(f"dcoomv_alg{a}", "coomv", "d", False, spmv_alg=a) for a in (0, 1, 5)]
    return tuple(
        [
            _spmv("scoomv", "coomv", "s", False, spmv_alg=5),
            *algs,
            _spmv("dcoomv_i64", "coomv", "d", False, indextype="d"),
            _spmv("ccoomv", "coomv", "c", False),
            _spmv("zcoomv", "coomv", "z", False),
            _spmv(
                "scoomv_transA", "coomv", "s", False, spmv_alg=5, extra=("--transposeA", "T"), expect=(("transA", "T"),)
            ),
        ]
    )


_BSR = ("--blockdim", "3")
_CSRMM = ("--sizen", "7", "--alpha", "1", "--beta", "0", "--iters", "4")
_CSRMM_N64 = ("--sizen", "64", "--alpha", "1", "--beta", "0", "--iters", "4")
_CSRGEMM = ("--sizen", "500000", "--alpha", "1", "--iters", "4")
_CSRGEAM = ("--alpha", "1", "--iters", "4")
_CSRSV = ("--alpha", "1", "--iters", "20")

TESTS: dict[str, BenchTest] = {
    t.routine: t
    for t in (
        BenchTest("csrmv", ALL_MATRICES, _csrmv_cases()),
        BenchTest("coomv", ALL_MATRICES, _coomv_cases()),
        BenchTest(
            "ellmv",
            ELL_MATRICES,
            (
                _spmv("dellmv_alg0", "ellmv", "d", False, spmv_alg=0),
                _spmv("dellmv_alg4", "ellmv", "d", False, spmv_alg=4),
                _spmv("dellmv_i64", "ellmv", "d", False, indextype="d"),
            ),
        ),
        BenchTest(
            "bsrmv",
            ALL_MATRICES,
            (
                _spmv("sbsrmv", "bsrmv", "s", True, extra=_BSR),
                _spmv("dbsrmv_alg0", "bsrmv", "d", True, extra=_BSR, spmv_alg=0),
                _spmv("dbsrmv_alg6", "bsrmv", "d", True, extra=_BSR, spmv_alg=6),
                _spmv(
                    "sbsrmv_bdim4",
                    "bsrmv",
                    "s",
                    True,
                    extra=("--blockdim", "4"),
                    expect=(("bdim_A", "4"),),
                ),
                _spmv(
                    "dbsrmv_bdim8",
                    "bsrmv",
                    "d",
                    True,
                    extra=("--blockdim", "8"),
                    expect=(("bdim_A", "8"),),
                ),
            ),
        ),
        BenchTest(
            "sellmv",
            ALL_MATRICES,
            (
                _spmv("ssellmv", "sellmv", "s", False),
                _spmv("dsellmv_alg0", "sellmv", "d", False, spmv_alg=0),
                _spmv("dsellmv_alg9", "sellmv", "d", False, spmv_alg=9),
            ),
        ),
        BenchTest(
            "csrmm",
            ALL_MATRICES,
            (
                Case("scsrmm", "csrmm", "s", _CSRMM),
                # The csrmm row has no column for B's transpose or storage order, so scsrmmt and
                # scsrmm_rowmajor cannot be checked with ``expect``.
                Case("scsrmmt", "csrmm", "s", ("--transposeB", "T", *_CSRMM)),
                Case("dcsrmm_i64", "csrmm", "d", _CSRMM, indextype="d"),
                *(Case(f"scsrmm_alg{a}", "csrmm", "s", _CSRMM, spmm_alg=a) for a in (1, 4, 5, 9)),
                Case("scsrmm_n64", "csrmm", "s", _CSRMM_N64, expect=(("N", "64"),)),
                Case("scsrmm_rowmajor", "csrmm", "s", ("--order", "0", *_CSRMM)),
            ),
        ),
        BenchTest(
            "csrgemm",
            ALL_MATRICES,
            (
                Case("scsrgemm", "csrgemm", "s", _CSRGEMM),
                Case("dcsrgemm_i64", "csrgemm", "d", _CSRGEMM, indextype="d"),
                Case(
                    "scsrgemm_beta1",
                    "csrgemm",
                    "s",
                    (*_CSRGEMM, "--beta", "1"),
                    expect=(("beta", "1.00"),),
                ),
            ),
        ),
        BenchTest(
            "csrgeam",
            ALL_MATRICES,
            (
                Case("dcsrgeam", "csrgeam", "d", _CSRGEAM),
                Case("scsrgeam", "csrgeam", "s", _CSRGEAM),
                Case("ccsrgeam", "csrgeam", "c", _CSRGEAM),
                Case("dcsrgeam_i64", "csrgeam", "d", _CSRGEAM, indextype="d"),
            ),
        ),
        BenchTest(
            "csrsv",
            SQUARE_MATRICES,
            (
                Case("scsrsv", "csrsv", "s", _CSRSV),
                Case("dcsrsv_i64", "csrsv", "d", _CSRSV, indextype="d"),
                # The csrsv row prints no transA, uplo, or diag column, so these three cannot be checked
                # with ``expect``; rocsparse-bench passes all three settings to the solve.
                Case("scsrsv_upper", "csrsv", "s", ("--uplo", "U", *_CSRSV)),
                Case("scsrsv_unitdiag", "csrsv", "s", ("--diag", "U", *_CSRSV)),
                Case("scsrsv_transA", "csrsv", "s", ("--transposeA", "T", *_CSRSV)),
            ),
        ),
    )
}


def parse_result_row(text: str) -> dict[str, str] | None:
    """Return the result row as {column: value}, or None if no row was printed."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "GFlop/s" not in line or "GB/s" not in line or i + 1 >= len(lines):
            continue
        row = lines[i + 1]
        if not row.strip():
            return None
        names = line.split()
        starts = [m.start() for m in re.finditer(r"\S+", line)]
        ends = [*starts[1:], max(len(line), len(row))]
        return {name: row[s:e].strip() for name, s, e in zip(names, starts, ends, strict=True)}
    return None


def _finite(value: str | None) -> float:
    """Return the cell as a finite float, or NaN if it is missing, non-numeric, or infinite."""
    try:
        number = float(value) if value is not None else math.nan
    except ValueError:
        return math.nan
    return number if math.isfinite(number) else math.nan


def to_float(value: str | None) -> float | None:
    """Convert a numeric cell to float; None for missing, non-numeric, or non-finite cells."""
    number = _finite(value)
    return None if math.isnan(number) else number


def validate_row(case: Case, matrix: str, row: dict[str, str] | None) -> list[str]:
    """Return every reason the row fails the pass criteria; empty means it passes."""
    if row is None:
        return ["no result row"]
    return _identity_problems(case, matrix, row) + _metric_problems(case, row)


def _identity_problems(case: Case, matrix: str, row: dict[str, str]) -> list[str]:
    """Return problems with the columns that say which run this row belongs to."""
    problems = []
    if row.get("import") != matrix:
        problems.append(f"matrix column is {row.get('import')!r}, expected {matrix!r}")
    if row.get("function") != case.function:
        problems.append(f"function column is {row.get('function')!r}, expected {case.function!r}")
    if row.get("ctype") != case.expected_ctype:
        problems.append(f"ctype is {row.get('ctype')!r}, expected {case.expected_ctype!r}")
    for column in ("itype", "jtype"):
        if row.get(column) != case.expected_itype:
            problems.append(f"{column} is {row.get(column)!r}, expected {case.expected_itype!r}")
    expected_alg = case.expected_algorithm
    if expected_alg is not None and row.get("algorithm") != expected_alg:
        problems.append(f"algorithm is {row.get('algorithm')!r}, expected {expected_alg!r}")
    for column, value in case.expect:
        if row.get(column) != value:
            problems.append(f"{column} is {row.get(column)!r}, expected {value!r}")
    return problems


def _metric_problems(case: Case, row: dict[str, str]) -> list[str]:
    """Return problems with the measured columns and the optional statistics."""
    problems = []
    for column in ("GFlop/s", "GB/s"):
        value = _finite(row.get(column))
        if math.isnan(value) or value <= 0:
            problems.append(f"{column} is {row.get(column)!r}, expected a finite value > 0")
    # msec is printed with two decimals, so fast runs legitimately read 0.00.
    msec = _finite(row.get("msec"))
    if math.isnan(msec) or msec < 0:
        problems.append(f"msec is {row.get('msec')!r}, expected a finite value >= 0")
    if case.sparsity_stats:
        missing = [c for c in STAT_COLUMNS if not row.get(c, "").isdigit()]
        if missing:
            problems.append("sparsity-pattern statistics missing or invalid: " + ", ".join(missing))
    return problems

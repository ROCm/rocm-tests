# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
row_coherence_workload.py -- PyTorch GEMM row-coherence workload.

For ``C = A @ B`` each row of C depends only on the same row of A, so bitwise
identical rows of A must give bitwise identical rows of C. A kernel that sums
over K in an order that depends on the row position breaks this rule.

Modes
-----
rows  One row is repeated M times and multiplied by B. Counts distinct output rows.
top1  A synthetic two-tower retrieval model scores a large candidate batch that
      holds many exact copies of each query's positive item. Copies must tie with
      the positive, so any Top-1 miss is caused by incoherent GEMM output.

The workload only measures. It prints one ``ROW_COHERENCE_JSON=`` line and the
calling test decides pass or fail.

Usage: python row_coherence_workload.py --mode {rows,top1}
"""

from __future__ import annotations

import argparse
import json

import torch
from torch import nn

RESULT_PREFIX = "ROW_COHERENCE_JSON="

# (M, K, N) of C[M,N] = A[M,K] @ B[K,N]. PyTorch is row-major, so hipBLASLt
# receives these as a swapped call (m=N, n=M).
SHAPES = (
    (8192, 320, 64),
    (16384, 320, 64),
    (32768, 320, 64),
    (65536, 320, 64),
    (69632, 320, 64),
    (65536, 160, 64),
    (65536, 64, 64),
)

# The tower's first layer is a (65536, 320, 64) GEMM, the same shape as the matching SHAPES entry.
# On gfx950 with the pre-fix wheel, that plain GEMM splits identical rows in fp32 and xf32, but the
# tower's xf32 embeddings stayed coherent, so the Top-1 check cannot catch xf32 there.
NUM_CANDIDATES = 65536
NUM_GROUPS = 64
FEATURES = 320
EMBED = 64

PRECISIONS = {"fp32": False, "xf32": True}


def loaded_libraries(name: str) -> list[str]:
    """Return the paths of the loaded shared libraries whose path contains *name*."""
    with open("/proc/self/maps", encoding="utf-8") as maps:
        return sorted({line.split()[-1] for line in maps if name in line and "/" in line})


def distinct_rows(tensor: torch.Tensor) -> int:
    """Count bitwise distinct rows (a float comparison would merge -0.0 and +0.0)."""
    int_type = torch.int64 if tensor.dtype == torch.float64 else torch.int32
    return int(tensor.contiguous().view(int_type).unique(dim=0).shape[0])


def relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """Return the largest per-row relative L2 error against a CPU fp64 reference."""
    ref = reference.to(actual.device)
    return float(((actual.double() - ref).norm(dim=-1) / ref.norm(dim=-1)).max())


def run_rows() -> dict:
    """Measure output row coherence and accuracy at every shape."""
    cases = []
    for m, k, n in SHAPES:
        gen = torch.Generator().manual_seed(k)
        row = torch.randn(1, k, generator=gen)
        b_cpu = torch.randn(k, n, generator=gen)
        reference = row.double() @ b_cpu.double()
        a = row.expand(m, k).contiguous().cuda()
        b = b_cpu.cuda()

        case: dict = {"shape": [m, k, n], "input_distinct": distinct_rows(a)}
        outputs = {}
        for name, allow_tf32 in PRECISIONS.items():
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            outputs[name] = a @ b
        outputs["fp64"] = a.double() @ b.double()
        for name, out in outputs.items():
            case[name] = {
                "distinct": distinct_rows(out),
                "finite": bool(out.isfinite().all()),
                "rel_err": relative_error(out, reference),
            }
        case["xf32_differs_from_fp32"] = not torch.equal(outputs["fp32"], outputs["xf32"])
        cases.append(case)
    return {"cases": cases}


def build_tower(seed: int) -> nn.Module:
    """Build one retrieval tower with fixed weights, created on the CPU."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.LayerNorm(FEATURES), nn.Linear(FEATURES, EMBED), nn.SELU(), nn.Linear(EMBED, EMBED))


def run_top1() -> dict:
    """Measure Top-1 retrieval accuracy when every candidate has exact copies."""
    gen = torch.Generator().manual_seed(0)
    items = torch.randn(NUM_GROUPS, FEATURES, generator=gen)
    # Row i belongs to group i % NUM_GROUPS, so copies are spread over the whole batch.
    group = torch.arange(NUM_CANDIDATES) % NUM_GROUPS
    # One positive row per query, also spread over the batch.
    positive = torch.arange(NUM_GROUPS) * (NUM_CANDIDATES // NUM_GROUPS + 1)

    tower = build_tower(seed=1)
    reference = nn.functional.normalize(tower.double()(items.double()), dim=-1)
    # Score gap between an item and its closest other item; far above any GEMM rounding error.
    margin = 1.0 - float((reference @ reference.T).fill_diagonal_(-1.0).max())
    # The query is the exact embedding of its item, so only the candidate tower is under test.
    queries = reference.cuda()

    tower = tower.cuda()
    batch = items[group].cuda()
    group, positive = group.cuda(), positive.cuda()
    correct, outputs, results = {}, {}, {}
    # fp64 is the control: it runs first, while the tower still holds fp64 weights.
    for name, allow_tf32 in {"fp64": False, **PRECISIONS}.items():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        dtype = torch.float64 if name == "fp64" else torch.float32
        embeddings = nn.functional.normalize(tower.to(dtype)(batch.to(dtype)), dim=-1)
        outputs[name] = embeddings
        # Score with per-row fp64 sums, not a GEMM, so scoring cannot add its own incoherence.
        scores = torch.stack([(embeddings.double() * query).sum(dim=-1) for query in queries])
        positive_score = scores.gather(1, positive[:, None]).squeeze(1)
        correct[name] = positive_score >= scores.max(dim=1).values  # an exact tie counts as correct
        results[name] = {
            "top1": float(correct[name].double().mean()),
            "max_distinct_per_group": max(distinct_rows(embeddings[group == g]) for g in range(NUM_GROUPS)),
            "finite": bool(embeddings.isfinite().all()),
            "rel_err": relative_error(embeddings, reference[group.cpu()]),
        }
    results["xf32_differs_from_fp32"] = not torch.equal(outputs["fp32"], outputs["xf32"])
    results["xf32_vs_fp32_flips"] = int((correct["fp32"] != correct["xf32"]).sum())
    results["reference_margin"] = margin
    return results


def main() -> None:
    """Run one mode and print the JSON result line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("rows", "top1"), required=True)
    args = parser.parse_args()

    with torch.no_grad():
        result = run_rows() if args.mode == "rows" else run_top1()
    result.update(
        mode=args.mode,
        torch=torch.__version__,
        hip=torch.version.hip,
        gpu=torch.cuda.get_device_name(0),
        arch=torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0],
        hipblaslt=loaded_libraries("libhipblaslt"),
    )
    print(RESULT_PREFIX + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

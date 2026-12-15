# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Concurrent TunableOp writers on two slices of one GPU.

A results file is publishable only if one process wrote it, the device was idle, and the CSV is intact.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import pga_core as core

VALIDATOR_KEY = re.compile(r"^[A-Z][A-Z0-9_]*$")
TOKEN = re.compile(r"^[A-Za-z0-9_.-]+$")
LOOKUP_HIT = re.compile(r"ResultEntry found for ([^,]+),(\S+)")
MAX_TUNING_MS = 500
SHAPE = (1024, 1024, 1024)
WORKER_TIMEOUT = 1800
READY_TIMEOUT = 600
BARRIER_TIMEOUT = 180


def result_candidates(requested: Path) -> list[Path]:
    """Files TunableOp may have written for a requested name; it can add the device ordinal."""
    if requested.is_file() and requested.stat().st_size > 0:
        return [requested]
    return [
        path
        for path in requested.parent.glob(f"{requested.stem}*{requested.suffix}")
        if path.is_file() and path.stat().st_size > 0
    ]


def resolve_results(requested: Path) -> Path | None:
    """The one results file, or None when the name is missing or ambiguous."""
    found = result_candidates(requested)
    return found[0] if len(found) == 1 else None


def _fields(line: str) -> list[str]:
    return [field.strip() for field in line.split(",")]


def _time_value(text: str) -> bool:
    try:
        value = float(text)
    except ValueError:
        return False
    return math.isfinite(value) and value > 0


def inspect_csv(path: Path | None) -> dict:
    """Parse a TunableOp CSV: Validator rows form a prefix, each key once, PT_VERSION required.

    A data row is four fields: operator, parameters, solution and a positive finite time.
    """
    empty = {
        "exists": False,
        "validator_rows": 0,
        "data_rows": 0,
        "single_header": False,
        "rows_well_formed": False,
        "triples": [],
    }
    if path is None or not path.is_file():
        return empty
    lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    data_seen, header_broken, well_formed = False, False, True
    seen_keys: set[str] = set()
    triples: list[list[str]] = []
    for line in lines:
        fields = _fields(line)
        if fields and fields[0] == "Validator":
            if data_seen or len(fields) != 3 or not VALIDATOR_KEY.fullmatch(fields[1]) or not fields[2]:
                header_broken = True
                continue
            if fields[1] in seen_keys:
                header_broken = True
                continue
            seen_keys.add(fields[1])
            continue
        data_seen = True
        if len(fields) != 4 or not all(TOKEN.fullmatch(fields[i]) for i in range(3)) or not _time_value(fields[3]):
            well_formed = False
            continue
        triples.append([fields[0], fields[1], fields[2]])
    header_rows = sum(1 for line in lines if _fields(line)[:1] == ["Validator"])
    single_header = (not header_broken) and "PT_VERSION" in seen_keys and len(seen_keys) == header_rows
    return {
        "exists": True,
        "path": str(path),
        "validator_rows": len(seen_keys) if not header_broken else 0,
        "data_rows": len(triples),
        "single_header": single_header and bool(lines),
        "rows_well_formed": well_formed and bool(triples),
        "triples": triples,
    }


def publish_decision(record: dict, writers: int, idle: bool) -> tuple[str, str]:
    """Fail closed: a busy or shared file is not a baseline."""
    if writers != 1:
        return "reject", "shared_path"
    if not idle:
        return "reject", "timed_while_neighbor_busy"
    if not record.get("exists") or not record.get("single_header") or not record.get("rows_well_formed"):
        return "reject", "invalid_csv"
    if int(record.get("data_rows") or 0) < 1:
        return "reject", "invalid_csv"
    return "publish", "idle_unique_file"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape_in_params(params: str, m: int, n: int, k: int) -> bool:
    return re.search(rf"(^|_){m}_{n}_{k}($|_)", params) is not None


def recorded_lookup(triples: list, log_text: str, m: int, n: int, k: int) -> tuple[str, str, str] | None:
    """The file row whose lookup hit, from the verbose-3 log; a tuning scan in the log means a miss."""
    if "finding fastest" in log_text or "\nUntuned," in "\n" + log_text:
        return None
    wanted = {(row[0], row[1]): row[2] for row in triples}
    hits = [(op, params) for op, params in LOOKUP_HIT.findall(log_text) if shape_in_params(params, m, n, k)]
    if not hits or any((op, params) not in wanted for op, params in hits):
        return None
    op, params = hits[0]
    return op, params, wanted[(op, params)]


def _capture_fd2(action) -> str:
    """Run ``action`` with fd 2 pointing at a file; TunableOp logs to stderr."""
    saved = os.dup(2)
    handle_fd, path = tempfile.mkstemp(prefix="tunable-dispatch-")
    os.close(handle_fd)
    log_fd = os.open(path, os.O_WRONLY | os.O_TRUNC)
    try:
        os.dup2(log_fd, 2)
        action()
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(log_fd)
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    finally:
        Path(path).unlink(missing_ok=True)


def _gemm(m: int, n: int, k: int, capture: bool = False) -> str:
    import torch  # pylint: disable=import-outside-toplevel

    generator = torch.Generator(device="cuda")
    generator.manual_seed(core.SEED)
    left = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=generator)
    right = torch.randn(k, n, device="cuda", dtype=torch.bfloat16, generator=generator)
    holder: dict = {}

    def run() -> None:
        holder["result"] = torch.matmul(left, right)

    log = _capture_fd2(run) if capture else ""
    if not capture:
        run()
    result = holder["result"]
    reference = torch.matmul(left.float(), right.float())
    torch.cuda.synchronize()
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("GEMM result was not finite")
    if not torch.allclose(result.float(), reference, atol=core.ATOL, rtol=core.RTOL):
        raise RuntimeError("GEMM result missed the fp32 reference")
    return log


def _enable_tunable(tuning: bool, max_tuning_ms: int | None) -> int:
    import torch.cuda.tunable as tunable  # pylint: disable=import-outside-toplevel

    if os.environ.get("PYTORCH_TUNABLEOP_ENABLED") is None:
        tunable.enable(True)
    if tuning:
        if os.environ.get("PYTORCH_TUNABLEOP_TUNING") is None:
            tunable.tuning_enable(True)
        if max_tuning_ms is not None:
            tunable.set_max_tuning_duration(max_tuning_ms)
        if not tunable.is_enabled() or not tunable.tuning_is_enabled():
            print("TunableOp stayed disabled", file=sys.stderr)
            return 2
    else:
        tunable.tuning_enable(False)
        if hasattr(tunable, "record_untuned_enable"):
            tunable.record_untuned_enable(False)
        if not tunable.is_enabled() or tunable.tuning_is_enabled():
            print("Replay left tuning enabled", file=sys.stderr)
            return 2
    if not os.environ.get("PYTORCH_TUNABLEOP_FILENAME"):
        print("PYTORCH_TUNABLEOP_FILENAME is required", file=sys.stderr)
        return 2
    return 0


def _wait_for_peer(path: Path, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if path.is_file():
            return True
        time.sleep(0.2)
    return False


def _tune_role(args) -> int:
    if bool(args.arrived_file) != bool(args.peer_arrived_file):
        print("--arrived-file and --peer-arrived-file are a pair", file=sys.stderr)
        return 2
    if _enable_tunable(True, args.max_tuning_ms) != 0:
        return 2
    if args.arrived_file:
        Path(args.arrived_file).write_text("arrived\n", encoding="utf-8")
        if not _wait_for_peer(Path(args.peer_arrived_file), args.barrier_timeout):
            print("Peer did not enter tuning before the barrier timeout", file=sys.stderr)
            return 2
    _gemm(args.m, args.n, args.k)
    return 0


def _replay_role(args) -> int:
    if not args.evidence_file:
        print("--evidence-file is required for replay", file=sys.stderr)
        return 2
    import torch.cuda.tunable as tunable  # pylint: disable=import-outside-toplevel

    if _enable_tunable(False, None) != 0:
        return 2
    parsed = inspect_csv(resolve_results(Path(os.environ["PYTORCH_TUNABLEOP_FILENAME"])))
    if not parsed.get("rows_well_formed"):
        print("Replay file is not a valid TunableOp CSV", file=sys.stderr)
        return 1
    dispatch_log = _gemm(args.m, args.n, args.k, capture=True)
    hit = recorded_lookup(parsed["triples"], dispatch_log, args.m, args.n, args.k)
    payload = {
        "tuning_enabled": bool(tunable.tuning_is_enabled()),
        "dispatch_hit": hit is not None,
        "op": hit[0] if hit else "",
        "params": hit[1] if hit else "",
        "solution": hit[2] if hit else "",
    }
    core.write_json(Path(args.evidence_file), payload)
    if hit is None or payload["tuning_enabled"]:
        print("Replay did not use the recorded winner", file=sys.stderr)
        print(dispatch_log, file=sys.stderr)
        return 1
    return 0


def _load_role(args) -> int:
    if not args.stop_file or not args.ready_file:
        print("--stop-file and --ready-file are required", file=sys.stderr)
        return 2
    stop, ready = Path(args.stop_file), Path(args.ready_file)
    ran = False
    while not stop.is_file():
        _gemm(args.m, args.n, args.k)
        ran = True
        if not ready.is_file():
            ready.write_text("ready\n", encoding="utf-8")
    if not ran:
        print("Neighbor saw the stop file before its first GEMM", file=sys.stderr)
        return 1
    return 0


def worker_main(args) -> int:
    """Entry point of a worker process: ``--role`` picks tune, load or replay."""
    if args.role == "tune":
        return _tune_role(args)
    if args.role == "replay":
        return _replay_role(args)
    return _load_role(args)


def _replay_hit(evidence_path: Path, triples: list, m: int, n: int, k: int) -> bool:
    if not evidence_path.is_file():
        return False
    evidence = core.read_json(evidence_path)
    if evidence.get("tuning_enabled") is not False or evidence.get("dispatch_hit") is not True:
        return False
    op, params, solution = evidence.get("op"), evidence.get("params"), evidence.get("solution")
    if not all(isinstance(value, str) and value for value in (op, params, solution)):
        return False
    return shape_in_params(params, m, n, k) and [op, params, solution] in triples


def pick_sides(rows: list[dict]) -> tuple[int, int]:
    """Two HIP indexes that are slices of the same physical GPU."""
    groups: dict[tuple, list[int]] = {}
    for row in rows:
        groups.setdefault((row["domain"] or 0, row["pci"], row["dev"] or 0), []).append(row["index"])
    for indexes in groups.values():
        if len(indexes) >= 2:
            first, second = sorted(indexes)[:2]
            return first, second
    raise core.PreconditionError("need two slices of one GPU; is the node in CPX?")


class _Workers:
    """Launched workers, all killed when the run ends however it ends."""

    def __init__(self, art: Path, side_a: int, side_b: int):
        self.art, self.side = art, {"a": side_a, "b": side_b}
        self.procs: list = []

    def launch(self, side: str, role: str, log: str, filename: Path | None = None, **flags) -> object:
        argv = core.worker_argv(
            "conc-worker", "--role", role, "--m", str(SHAPE[0]), "--n", str(SHAPE[1]), "--k", str(SHAPE[2])
        )
        if role == "tune":
            argv += ["--max-tuning-ms", str(MAX_TUNING_MS), "--barrier-timeout", str(BARRIER_TIMEOUT)]
        for name, value in flags.items():
            argv += [f"--{name.replace('_', '-')}", str(value)]
        extra = {}
        if filename is not None:
            extra["PYTORCH_TUNABLEOP_FILENAME"] = str(filename)
        if role == "replay":
            extra.update({"PYTORCH_TUNABLEOP_TUNING": "0", "PYTORCH_TUNABLEOP_VERBOSE": "3"})
        proc = core.launch(argv, core.child_env(self.side[side], extra), self.art, self.art / log)
        self.procs.append(proc)
        return proc

    def close(self) -> None:
        for proc in self.procs:
            core.kill_group(proc)


def _wait_ready(path: Path, proc, timeout: float) -> bool:
    deadline = time.time() + timeout
    while not path.is_file():
        if proc.poll() is not None or time.time() > deadline:
            return False
        time.sleep(0.2)
    return True


def _run_stages(art: Path, side_a: int, side_b: int) -> dict:
    """Run the four stages and return what happened; the judging is separate."""
    paths = {
        "unique": art / "unique_busy.csv",
        "baseline": art / "baseline_idle.csv",
        "shared": art / "shared.csv",
        "evidence": art / "replay_evidence.json",
    }
    stop, ready = art / "neighbor.stop", art / "neighbor.ready"
    arrived_a, arrived_b = art / "shared_a.arrived", art / "shared_b.arrived"
    ctx: dict = {"paths": paths, "baseline_path": None}
    workers = _Workers(art, side_a, side_b)
    try:
        load = workers.launch("b", "load", "load.log", stop_file=stop, ready_file=ready)
        if not _wait_ready(ready, load, READY_TIMEOUT):
            raise core.PreconditionError("the neighbor slice did not finish a GEMM before tuning")
        print("neighbor is running; tuning slice A")
        ctx["unique_rc"] = core.wait_for(workers.launch("a", "tune", "unique.log", paths["unique"]), WORKER_TIMEOUT)
        stop.write_text("stop\n", encoding="utf-8")
        ctx["load_rc"] = core.wait_for(load, WORKER_TIMEOUT)

        ctx["idle_rc"] = core.wait_for(workers.launch("a", "tune", "idle.log", paths["baseline"]), WORKER_TIMEOUT)
        ctx["baseline_path"] = resolve_results(paths["baseline"])
        if ctx["baseline_path"] is None:
            return ctx
        ctx["sha_before"] = sha256(ctx["baseline_path"])

        proc_a = workers.launch(
            "a", "tune", "shared_a.log", paths["shared"], arrived_file=arrived_a, peer_arrived_file=arrived_b
        )
        proc_b = workers.launch(
            "b", "tune", "shared_b.log", paths["shared"], arrived_file=arrived_b, peer_arrived_file=arrived_a
        )
        ctx["shared_rc_a"] = core.wait_for(proc_a, WORKER_TIMEOUT)
        ctx["shared_rc_b"] = core.wait_for(proc_b, WORKER_TIMEOUT)
        ctx["entered"] = int(arrived_a.is_file()) + int(arrived_b.is_file())
        ctx["sha_after_shared"] = sha256(ctx["baseline_path"])

        replay = workers.launch("a", "replay", "replay.log", paths["baseline"], evidence_file=paths["evidence"])
        ctx["replay_rc"] = core.wait_for(replay, WORKER_TIMEOUT)
        ctx["sha_now"] = sha256(ctx["baseline_path"])
    finally:
        workers.close()
    return ctx


def _judge(ctx: dict) -> tuple[list[str], list[str]]:
    """Return (summary lines, failures) for what ``_run_stages`` saw."""
    paths = ctx["paths"]
    unique_csv = inspect_csv(resolve_results(paths["unique"]))
    baseline_csv = inspect_csv(ctx["baseline_path"])
    shared_files = result_candidates(paths["shared"])
    if len(shared_files) == 1:
        shared_csv = inspect_csv(shared_files[0])
    else:
        shared_csv = {**inspect_csv(None), "exists": bool(shared_files)}
    entered = ctx["entered"]
    unique_decision = publish_decision(unique_csv, writers=1, idle=False)
    baseline_decision = publish_decision(baseline_csv, writers=1, idle=True)
    shared_decision = publish_decision(shared_csv, writers=entered, idle=False)
    unchanged = ctx["sha_after_shared"] == ctx["sha_before"]
    replay_reused = ctx["sha_now"] == ctx["sha_before"] and _replay_hit(
        paths["evidence"], baseline_csv["triples"], *SHAPE
    )

    failures = [
        f"{name} exited {ctx[key]}"
        for name, key in (
            ("unique tune", "unique_rc"),
            ("neighbor load", "load_rc"),
            ("idle retune", "idle_rc"),
            ("shared writer A", "shared_rc_a"),
            ("shared writer B", "shared_rc_b"),
            ("replay", "replay_rc"),
        )
        if ctx[key] != 0
    ]
    checks = (
        (
            unique_decision != ("reject", "timed_while_neighbor_busy"),
            "busy unique file was not kept out of the baseline",
        ),
        (not (unique_csv["single_header"] and unique_csv["rows_well_formed"]), "busy unique file is not one valid CSV"),
        (baseline_decision != ("publish", "idle_unique_file"), "idle file was not publishable"),
        (entered != 2, "shared writers did not both enter tuning"),
        (not shared_csv["exists"], "shared file was not created"),
        (shared_csv["exists"] and shared_decision[0] != "reject", "shared file was published"),
        (not unchanged, "shared run changed the idle baseline"),
        (not replay_reused, "replay did not reuse the recorded winner"),
    )
    failures.extend(message for broken, message in checks if broken)
    lines = [
        f"verdict: {'PASS' if not failures else 'FAIL'}",
        f"unique_busy: {unique_decision[0]} {unique_decision[1]}",
        f"baseline_idle: {baseline_decision[0]} {baseline_decision[1]}",
        f"shared: {shared_decision[0]} {shared_decision[1]}",
        f"baseline_unchanged: {unchanged}",
        f"replay: {'reused' if replay_reused else 'retuned'}",
    ]
    return lines, failures


def concurrent_main(args) -> int:
    """Run the stages and print the verdict lines."""
    art = Path(args.art)
    art.mkdir(parents=True, exist_ok=True)
    side_a, side_b = pick_sides(core.list_devices())
    print(f"slice A is HIP {side_a}, slice B is HIP {side_b}")
    ctx = _run_stages(art, side_a, side_b)
    if ctx["baseline_path"] is None:
        core.emit(art, "verdict: FAIL\nfailure: the idle retune left no results file\n")
        return core.FAIL
    lines, failures = _judge(ctx)
    core.emit(art, "\n".join([*lines, *(f"failure: {item}" for item in failures)]) + "\n")
    return core.PASS if not failures else core.FAIL

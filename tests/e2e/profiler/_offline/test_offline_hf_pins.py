# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks that every Hugging Face load of the profiler area is offline and pinned: each from_pretrained and
snapshot_download reads local files only at a revision, each vLLM engine and `vllm serve` gets the revision, every case
that loads a model is in _hf.CASE_MODELS, and NOTICES.md lists every pinned model with its revision and existing
"used by" paths. No GPU required."""

from __future__ import annotations

import pathlib
import re

import pytest

from tests.e2e.profiler import _hf

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

AREA = pathlib.Path(__file__).resolve().parents[1]
SOURCES = sorted(p for p in AREA.rglob("*.py") if "_offline" not in p.parts)


def calls(src: str, name: str) -> list[str]:
    """The argument text of every call of *name* (balanced parentheses)."""
    out = []
    for m in re.finditer(rf"\b{re.escape(name)}\(", src):
        depth, i = 1, m.end()
        while depth and i < len(src):
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        out.append(src[m.end() : i - 1])
    return out


def test_every_load_is_offline_and_pinned():
    seen = 0
    for p in SOURCES:
        src = p.read_text()
        for args in calls(src, "from_pretrained") + calls(src, "snapshot_download"):
            seen += 1
            assert "local_files_only=True" in args, (p.name, args)
            assert "revision" in args or ("**kw" in args and '"revision"' in src), (p.name, args)
        if re.search(r"\bs\(sys\.argv\[1\]", src):  # the soak controller's one-line cache probe
            assert "revision=sys.argv[2]" in src, p.name
        for args in calls(src, "LLM"):
            text = src if args.strip() == "**kw" else args
            assert "revision=" in text, (p.name, args)
            assert "tokenizer_revision=" in text, (p.name, args)
    assert seen >= 6


def test_every_vllm_serve_gets_the_revision():
    for p in SOURCES:
        src = p.read_text()
        if p.name.startswith("_case_") and re.search(r'"serve",\s*\n\s*model,', src):
            assert "*_hf.serve_args(rev)" in src, p.name
    for drv in ("perturbation/drivers/serving_soak.py", "perturbation/drivers/vllm_attach_cycles.py"):
        assert '*s.get("serve_args", [])' in (AREA / drv).read_text(), drv
    assert '"serve_args": _hf.serve_args(revision)' in (AREA / "perturbation/_vllm_ctl.py").read_text()
    assert "*_hf.serve_args(rev)" in (AREA / "fidelity/_case_vllm_graph_decode.py").read_text()


def test_every_case_that_loads_a_model_is_checked_before_it_runs():
    modules = {p.stem for p in AREA.rglob("_case_*.py")}
    keys = {k for k in _hf.CASE_MODELS if k.startswith("_case_")}
    assert keys <= modules
    for p in AREA.rglob("_case_*.py"):
        if "_hf." in p.read_text() and "resolve()" in p.read_text():
            assert p.stem in _hf.CASE_MODELS, p.name
    src = (AREA / "pytorch/drivers/vllm_check.py").read_text()
    model = re.search(r'^MODEL = "([^"]+)"', src, re.M).group(1)
    assert re.search(r'^REVISION = "([0-9a-f]{40})"', src, re.M).group(1) == _hf.PINNED[model]
    lab = (AREA / "pytorch/_cases.py").read_text()
    for cid in (k for k in _hf.CASE_MODELS if k.startswith("rpo_")):
        n, sid, name = re.match(r"rpo_(\d+)_([a-z0-9]+)_(.+)", cid).groups()
        assert re.search(rf'_lab\(\s*{n},\s*"{sid}",\s*"{name}"', lab), cid


def test_notices_list_every_pinned_model():
    notices = (AREA / "NOTICES.md").read_text()
    for model, rev in _hf.PINNED.items():
        row = next((ln for ln in notices.splitlines() if ln.startswith(f"| [{model}]")), "")
        assert f"`{rev}`" in row, model
        for path in re.findall(r"`([a-z_/]+\.py)`", row.split("|")[-2]):
            assert (AREA / path).is_file(), path
    for text in ("Llama 3.1 Community License", "never downloaded by the tests", "SHA-256", "Apache License 2.0"):
        assert text in notices, text

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the area's Hugging Face rule (_hf.py): pinned revisions, a user's model with its own revision
variable, the cache check against a real directory layout (hub variable, default cache, any revision), BLOCKED with the
pre-fetch command before the slot and at the start of the case. No GPU required."""

from __future__ import annotations

import inspect
import os
import pathlib
import subprocess
import types

import pytest

from tests.common.profiler.verdict import BLOCKED
from tests.e2e.profiler import _hf, _runner, conftest as area

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


def bash(env: dict):
    def sh(cmd: str, timeout: float = 60.0):
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env, timeout=timeout, check=False)
        return types.SimpleNamespace(ok=r.returncode == 0, exit_code=r.returncode, stdout=r.stdout, stderr=r.stderr)

    return sh


def cache(root: pathlib.Path, model: str, rev: str) -> None:
    d = root / _hf.snapshot_dir(model) / "snapshots" / rev
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")


def test_every_pin_is_a_full_commit_sha():
    assert len(_hf.PINNED) == 6
    assert all(len(r) == 40 and int(r, 16) >= 0 for r in _hf.PINNED.values())
    assert all(m.default in _hf.PINNED for ms in _hf.CASE_MODELS.values() for m in ms)


def test_resolve_pins_the_default_and_takes_the_users_revision_variable():
    assert _hf.TINYLLAMA.resolve({}) == ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", _hf.PINNED[_hf.TINYLLAMA.default])
    env = {"ROCM_TEST_PROFILER_HF_LLAMA": "org/other"}
    assert _hf.TINYLLAMA.resolve(env) == ("org/other", "")
    env["ROCM_TEST_PROFILER_HF_LLAMA_REVISION"] = "abc"
    assert _hf.TINYLLAMA.resolve(env) == ("org/other", "abc")
    assert _hf.VLLM_SMALL_FIXED.resolve({"ROCM_TEST_PROFILER_VLLM_MODEL": "x"})[0] == "Qwen/Qwen2.5-0.5B-Instruct"


def test_cache_check_on_a_real_layout(tmp_path):
    default, hub = tmp_path / "home" / ".cache" / "huggingface" / "hub", tmp_path / "hub"
    cache(default, "bert-base-uncased", _hf.PINNED["bert-base-uncased"])
    cache(hub, "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "0" * 40)  # another revision than the pin
    cache(hub, "org/other", "1" * 40)
    env = {"HOME": str(tmp_path / "home"), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    sh = bash(env)
    models = (_hf.BERT, _hf.TINYLLAMA)
    assert _hf.missing(sh, models, {}) == [("TinyLlama/TinyLlama-1.1B-Chat-v1.0", _hf.PINNED[_hf.TINYLLAMA.default])]
    with_hub = {_hf.HUB_ENV: str(hub), "ROCM_TEST_PROFILER_HF_LLAMA": "org/other"}
    assert _hf.missing(sh, models, with_hub) == []  # a user's model without a revision: any cached one
    with_hub["ROCM_TEST_PROFILER_HF_LLAMA_REVISION"] = "2" * 40
    assert _hf.missing(sh, models, with_hub) == [("org/other", "2" * 40)]


def test_blocked_reason_names_the_prefetch_command():
    r = _hf.blocked_reason([("Qwen/Qwen2-7B", _hf.PINNED["Qwen/Qwen2-7B"])], {_hf.HUB_ENV: "/data/hub"})
    assert r.startswith("BLOCKED: node prerequisite")
    assert f"hf download Qwen/Qwen2-7B --revision {_hf.PINNED['Qwen/Qwen2-7B']} --cache-dir /data/hub" in r
    assert _hf.serve_args("abc") == ["--revision", "abc", "--tokenizer-revision", "abc"]
    assert _hf.serve_args("") == []


def test_checked_before_the_slot_and_at_the_start_of_the_case(tmp_path, monkeypatch):
    src = inspect.getsource(area._profiler_pre_slot)
    assert "_hf.missing(node.sh, models)" in src
    assert "pytest.skip(_hf.blocked_reason(miss))" in src
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv(_hf.HUB_ENV, raising=False)
    case = types.SimpleNamespace(id="rpo_68_hf_models", module="_case_hf_models")
    ctx = types.SimpleNamespace(case=case, sh=bash(dict(os.environ)))
    assert "v = hf_blocked(ctx) or case_verdict(module, ctx)" in inspect.getsource(_runner.run_case)
    v = _runner.hf_blocked(ctx)
    assert v is not None
    assert v.status == BLOCKED
    assert "hf download bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594" in v.reason

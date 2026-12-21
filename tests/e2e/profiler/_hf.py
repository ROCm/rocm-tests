# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hugging Face models and configs of the profiler cases: offline only, at pinned revisions.

Every case that loads a model or a model config reads it from the node's Hugging Face cache with HF_HUB_OFFLINE=1 at the
revision pinned here (``PINNED``). A user who points a case at another model (the case's model variable, ``Model.env``)
gives its revision in ``<variable>_REVISION``; without it, whatever revision the cache holds is used. Nothing is
downloaded by the tests: when the files are not in the cache, the case is BLOCKED (a node prerequisite) and the reason
names the command that pre-fetches them (``fetch_command``). The cache is looked up in ROCM_TEST_PROFILER_HF_HUB (when
set), then in the node's default cache (HF_HUB_CACHE, else HF_HOME/hub, else ~/.cache/huggingface/hub). The check runs
before the case's GPU slot is taken where the framework allows it (``conftest._profiler_pre_slot``), and again at the
start of the case.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import os
import shlex

HUB_ENV = "ROCM_TEST_PROFILER_HF_HUB"
PINNED = {
    "bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2-7B": "453ed1575b739b5b03ce3758b23befdb0967f40e",
    "Qwen/Qwen2-7B-Instruct": "f2826a00ceef68f0f2b946d945ecc0477ce4450c",
    "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8": "8bde01a8b2d1da0dbcb3ba298efc5387fead8d57",
}
DEFAULT_CACHE = '"${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"'


@dataclass(frozen=True)
class Model:
    """A model a case loads: its default (pinned) and the variable that overrides it ('' = no override)."""

    default: str
    env: str = ""

    @property
    def revision_env(self) -> str:
        return f"{self.env}_REVISION" if self.env else ""

    def resolve(self, environ: Mapping[str, str] | None = None) -> tuple[str, str]:
        """(model, revision): the pinned default, or the user's model with its revision variable ('' = as cached)."""
        e = os.environ if environ is None else environ
        if self.env and e.get(self.env):
            return e[self.env], e.get(self.revision_env, "")
        return self.default, PINNED[self.default]


BERT = Model("bert-base-uncased", "ROCM_TEST_PROFILER_HF_BERT")
TINYLLAMA = Model("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "ROCM_TEST_PROFILER_HF_LLAMA")
VLLM_SMALL = Model("Qwen/Qwen2.5-0.5B-Instruct", "ROCM_TEST_PROFILER_VLLM_MODEL")
VLLM_SMALL_FIXED = Model("Qwen/Qwen2.5-0.5B-Instruct")
FSDP_CONFIG = Model("Qwen/Qwen2-7B", "ROCM_TEST_PROFILER_FSDP_MODEL")
VLLM_REPLICA = Model("Qwen/Qwen2-7B-Instruct", "ROCM_TEST_PROFILER_VLLM_REPLICA_MODEL")
VLLM_ATTACH = Model("Qwen/Qwen2-7B-Instruct", "ROCM_TEST_PROFILER_VLLM_ATTACH_MODEL")
VLLM_TP = Model("RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8", "ROCM_TEST_PROFILER_VLLM_TP_MODEL")
VLLM_DECODE = Model("RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8", "ROCM_TEST_PROFILER_VLLM_MODEL")

# case module (or case id) -> the models it loads
CASE_MODELS: dict[str, tuple[Model, ...]] = {
    "_case_hf_models": (BERT, TINYLLAMA),
    "_case_vllm_prefill": (VLLM_SMALL,),
    "_case_vllm_serving": (VLLM_SMALL,),
    "_case_llm_fsdp": (FSDP_CONFIG,),
    "_case_training_soak": (FSDP_CONFIG,),
    "_case_vllm_replicas": (VLLM_REPLICA,),
    "_case_vllm_tp8_serving": (VLLM_TP,),
    "_case_serving_soak": (VLLM_TP,),
    "_case_vllm_attach_cycles": (VLLM_ATTACH,),
    "_case_vllm_graph_decode": (VLLM_DECODE,),
    "rpo_202_s09_vllm_profiler_windows": (VLLM_SMALL_FIXED,),
    "rpo_203_mp11_vllm_engine_tprof_under_rocprofv3": (VLLM_SMALL_FIXED,),
    "rpo_204_s10_vllm_hip_compiler_trace": (VLLM_SMALL_FIXED,),
}


def models_of(case_id: str, module: str) -> tuple[Model, ...]:
    return CASE_MODELS.get(case_id) or CASE_MODELS.get(module) or ()


def hub(environ: Mapping[str, str] | None = None) -> str:
    return (os.environ if environ is None else environ).get(HUB_ENV, "")


def offline_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """HF_HUB_OFFLINE=1, and HF_HUB_CACHE when ROCM_TEST_PROFILER_HF_HUB names the cache."""
    h = hub(environ)
    return {"HF_HUB_OFFLINE": "1", **({"HF_HUB_CACHE": h} if h else {})}


def snapshot_dir(model: str) -> str:
    return "models--" + model.replace("/", "--")


def check_script(wanted: list[tuple[str, str]], hub_dir: str = "") -> str:
    """Shell lines printing 'FOUND <i> <cache>' for each (model, revision) whose config.json is in a cache."""
    caches = ([shlex.quote(hub_dir)] if hub_dir else []) + [DEFAULT_CACHE]
    lines = []
    for i, (model, rev) in enumerate(wanted):
        snap = f"{snapshot_dir(model)}/snapshots/{rev or '*'}/config.json"
        test = f'test -f "$h"/{shlex.quote(snap)}' if rev else f'ls "$h"/{snap} >/dev/null 2>&1'
        lines.append(f"for h in {' '.join(caches)}; do if {test}; then echo FOUND {i} \"$h\"; break; fi; done")
    return "; ".join(lines) + "; true"


def missing(sh: Callable, models: tuple[Model, ...], environ: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    """The (model, revision) pairs of *models* not in the node's cache; *sh* runs a shell command on the node (the
    framework's ExecutionResult: ``stdout``)."""
    wanted = [m.resolve(environ) for m in models]
    if not wanted:
        return []
    out = sh(check_script(wanted, hub(environ))).stdout or ""
    found = {int(p[1]) for p in (ln.split(None, 2) for ln in out.splitlines()) if len(p) >= 2 and p[0] == "FOUND"}
    return [w for i, w in enumerate(wanted) if i not in found]


def serve_args(revision: str) -> list[str]:
    """`vllm serve` arguments that pin the model and tokenizer revision (none for an override without a revision)."""
    return ["--revision", revision, "--tokenizer-revision", revision] if revision else []


def fetch_command(model: str, revision: str, hub_dir: str = "") -> str:
    cmd = ["hf", "download", model, *(["--revision", revision] if revision else [])]
    return shlex.join([*cmd, *(["--cache-dir", hub_dir] if hub_dir else [])])


def blocked_reason(miss: list[tuple[str, str]], environ: Mapping[str, str] | None = None) -> str:
    h = hub(environ)
    what = ", ".join(f"{m} at revision {r or '(any)'}" for m, r in miss)
    cmds = "; ".join(fetch_command(m, r, h) for m, r in miss)
    return (
        "BLOCKED: node prerequisite: Hugging Face files not in the node's cache (the tests load them offline only): "
        f"{what}; pre-fetch them with: {cmds}"
    )

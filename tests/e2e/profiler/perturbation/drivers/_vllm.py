# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM server helpers of the serving drivers (node side, standard library only): the node helper's vllm_server.

Server(work, tag, port, hub).start(vllm, serve_args, prefix, env, unset): `[prefix] vllm serve <args> --port P` in its
own session with every given GPU visible, HF_HUB_OFFLINE=1 and TMPDIR behind a short link into <work>/vllm_tmpdir
(vLLM's IPC sockets live in TMPDIR and a socket path may not exceed 107 characters); wait(): /health until 200 (fails
when the server exits); stop(): SIGINT to the group (profilers write), then SIGKILL of the server's process tree after
`stop_s`. The driver's own exit handler kills a server that is still running.
"""

from __future__ import annotations

import _node as n
import vllm_server

STREAM_LOAD = f"{n.NODE_HELPER}/vllm_stream_load.py"  # the one streaming-load client of every sub-area


def hub_env(hub: str) -> dict:
    return {"HF_HUB_CACHE": hub} if hub else {}


class Server:
    def __init__(self, work: str, tag: str, port: int, hub: str) -> None:
        self.work, self.tag, self.port, self.hub = work, tag, port, hub
        self.log = f"{work}/{tag}_server.log"
        self.srv: vllm_server.Server | None = None

    @property
    def proc(self):
        return self.srv.proc if self.srv else None

    def start(self, vllm: list, serve_args: list, prefix=(), env=None, unset=()) -> None:
        self.srv = vllm_server.Server(
            [*prefix, *vllm, "serve", *serve_args, "--port", str(self.port)],
            log=self.log,
            port=self.port,
            env={"HF_HUB_OFFLINE": "1", **hub_env(self.hub), **(env or {})},
            unset=unset,
            short_tmp=f"{self.work}/vllm_tmpdir",
        )
        self.srv.start()
        n.track(self.srv.proc)

    def healthy(self) -> bool:
        return bool(self.srv) and self.srv.healthy()

    def wait(self, limit: float = 1800.0) -> bool:
        return bool(self.srv) and self.srv.wait(limit, log=lambda m: n.log(f"{self.tag}: {m}"))

    def alive(self) -> bool:
        return bool(self.srv) and self.srv.alive()

    def group_pids(self) -> list:
        """Live processes of the server's tree (its session and their children)."""
        return self.srv.pids() if self.srv else []

    def rss_mb(self) -> int:
        return self.srv.rss_mb() if self.srv else 0

    def gpu_pids(self) -> list:
        return self.srv.gpu_pids() if self.srv else []

    def stop(self, stop_s: float = 300.0) -> None:
        if self.srv is None:
            return
        took = self.srv.stop(stop_s)
        n.log(f"{self.tag}: stopped after {round(took)} s")
        self.srv = None

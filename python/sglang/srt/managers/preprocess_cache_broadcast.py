"""Clear the multimodal preprocess cache of every tokenizer worker."""

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import msgspec
import psutil

from sglang.srt.managers.io_struct import (
    ClearPreprocessCacheBroadcastReq,
    ClearPreprocessCacheReq,
    ClearPreprocessCacheReqOutput,
)

logger = logging.getLogger(__name__)

# Arbitrary; long enough for a worker whose event loop is busy with a large request.
_ACK_TIMEOUT_S = 10.0


class _PendingClear(msgspec.Struct):
    requester: str
    waiting: set[str]
    num_workers: int
    timer: asyncio.TimerHandle


class PreprocessCacheBroadcaster:
    """Router side of a clear: succeeds only when every worker has cleared.

    Runs on the router's event loop.
    """

    def __init__(
        self,
        *,
        send: Callable[[str, Any], None],
        expected_workers: int,
        ack_timeout_s: float = _ACK_TIMEOUT_S,
    ):
        self._send = send
        self._expected_workers = expected_workers
        self._ack_timeout_s = ack_timeout_s
        self._workers: dict[str, psutil.Process] = {}
        self._pending: dict[str, _PendingClear] = {}

    def register(self, *, ipc_name: str, pid: int) -> None:
        try:
            self._workers[ipc_name] = psutil.Process(pid)
        except psutil.NoSuchProcess:
            logger.warning("A tokenizer worker exited before it was registered.")

    def start(self, req: ClearPreprocessCacheReq) -> None:
        # An exited worker took its cache with it; its replacement registers anew.
        self._workers = {
            ipc: process for ipc, process in self._workers.items() if _alive(process)
        }
        workers = set(self._workers)
        if len(workers) < self._expected_workers:
            self._reply(
                req.http_worker_ipc,
                req.control_id,
                f"only {len(workers)} of {self._expected_workers} tokenizer "
                "workers are running",
            )
            return
        self._pending[req.control_id] = _PendingClear(
            requester=req.http_worker_ipc,
            waiting=set(workers),
            num_workers=len(workers),
            timer=asyncio.get_running_loop().call_later(
                self._ack_timeout_s, self._expire, req.control_id
            ),
        )
        for ipc_name in workers:
            self._send(
                ipc_name, ClearPreprocessCacheBroadcastReq(control_id=req.control_id)
            )

    def acknowledge(self, ack: ClearPreprocessCacheBroadcastReq) -> None:
        pending = self._pending.get(ack.control_id)
        if pending is None:
            return
        pending.waiting.discard(ack.http_worker_ipc)
        if not pending.waiting:
            pending.timer.cancel()
            del self._pending[ack.control_id]
            self._reply(pending.requester, ack.control_id)

    def _expire(self, control_id: str) -> None:
        pending = self._pending.pop(control_id)
        self._reply(
            pending.requester,
            control_id,
            f"{len(pending.waiting)} of {pending.num_workers} tokenizer workers "
            f"did not confirm within {self._ack_timeout_s:g} s",
        )

    def _reply(self, requester: str, control_id: str, error: str | None = None) -> None:
        message = ""
        if error is not None:
            message = (
                f"The KV cache was flushed, but the media cache was not: {error}.\n"
            )
            logger.warning(message.rstrip())
        self._send(
            requester,
            ClearPreprocessCacheReqOutput(
                control_id=control_id, success=error is None, message=message
            ),
        )


def _alive(process: psutil.Process) -> bool:
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False

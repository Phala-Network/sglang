"""A rank-local 503 (compile capacity) aborts the request on every TP rank alike."""

import datetime
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarObject,
    InvalidGrammarObject,
)
from sglang.srt.constrained.grammar_manager import GrammarManager


class Backend:
    def __init__(self):
        self.cache = {}
        self.released = []

    def set_cache(self, key, value):
        self.cache[key] = value

    def release_future(self, future):
        self.released.append(future)


class Request:
    def __init__(self, rid):
        self.rid = rid
        self.grammar = Future()
        self.grammar_key = ("json", rid)
        self.grammar_wait_ct = 0
        self.abort = None

    def finished(self):
        return self.abort is not None

    def set_finish_with_abort(self, reason, **kwargs):
        self.abort = (reason, kwargs)


def manager(rank, group):
    parallel = SimpleNamespace(
        attn_dp_enabled=False,
        attn_cp_size=1,
        pp_rank=0,
        pp_size=1,
        pp_async_batch_depth=0,
    )
    tp = SimpleNamespace(
        cpu_group=group, world_size=2, first_rank=0, is_first_rank=rank == 0
    )
    scheduler = SimpleNamespace(
        server_args=None,
        dp_tp_group=tp,
        dp_tp_cpu_group=group,
        attn_cp_group=None,
        pp_group=None,
    )
    with (
        patch(
            "sglang.srt.constrained.grammar_manager.get_parallel", return_value=parallel
        ),
        patch(
            "sglang.srt.constrained.grammar_manager.get_serving",
            return_value=SimpleNamespace(skip_tokenizer_init=True),
        ),
    ):
        mgr = GrammarManager(scheduler)
    mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 0.001
    mgr.grammar_backend = Backend()
    return mgr


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=45),
    )
    try:
        mgr = manager(rank, dist.new_group([0, 1], backend="gloo"))
        req = Request("r")
        req.grammar.set_result(
            InvalidGrammarObject(
                "Grammar compilation capacity exhausted; retry later",
                status_code=503,
                error_type="ServiceUnavailableError",
            )
            if rank == 0
            else BaseGrammarObject()
        )
        mgr.grammar_queue = [req]
        assert mgr.get_ready_grammar_requests() == [req]
        reason, kwargs = req.abort
        assert "capacity exhausted" in reason, reason
        assert kwargs == {
            "status_code": 503,
            "err_type": "ServiceUnavailableError",
        }, kwargs
        assert not mgr.grammar_backend.cache
    finally:
        dist.destroy_process_group()


class TestCapacitySync(unittest.TestCase):
    def test_peer_compiled_but_both_ranks_abort_with_503(self):
        with tempfile.TemporaryDirectory(prefix="grammar-503-") as folder:
            mp.spawn(worker, args=(str(Path(folder) / "rdzv"),), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()

"""Check TD-private Engram against full device tables on a real TP2 process group.

torchrun --standalone --nproc-per-node=2 test/manual/layers/test_engram_private_gpu.py
"""

import itertools
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.kernels.ops.embeddings.engram_gather import engram_gather
from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    graph_capture,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.environ import envs
from sglang.srt.layers.engram_staging import EngramPrivateStager
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.test_utils import publish_build_topology

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "registered/unit/layers"))
from test_engram_private import LAYOUT, load_tables, tiny_hasher


def validate(mxfp4, device, pipelined):
    embeds, tables = load_tables(mxfp4)
    tables = [(w.to(device), s.to(device)) for w, s in tables]
    hasher = tiny_hasher(device)
    capacity = 18
    with envs.SGLANG_OPT_ENGRAM_PRIVATE_PIPELINED_STAGING.override(pipelined):
        stager = EngramPrivateStager(hasher, embeds, device, capacity)

    def reference(i, ids):
        weight, scale = tables[i]
        out = embeds[i].new_rows(ids)
        engram_gather(
            weight.data_ptr(),
            scale.data_ptr(),
            ids.contiguous().view(-1),
            out.view(-1, LAYOUT.head_dim),
            LAYOUT.head_dim,
            FP8_BLOCK_SIZE,
            row_hi=weight.shape[0],
            mxfp4=mxfp4,
        )
        return out

    # Host-known extend records and their event cross the scheduler/forward streams.
    tokens = [2, 5, 7, 3]
    extend = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[SimpleNamespace(full_untruncated_fill_ids=tokens)],
        prefix_lens=[0],
        extend_lens=[len(tokens)],
        encoder_swa_reset=None,
    )
    staged = stager.stage(extend)
    assert isinstance(staged, list) == pipelined
    windows = stager._windows(extend)
    ids, _ = hasher.hash_windows(*windows)
    for i, e in enumerate(embeds):
        padded_ids = torch.zeros(7, ids.shape[-1], dtype=ids.dtype, device=device)
        result = e.private_lookup(padded_ids, i, staged)
        assert torch.equal(result[: len(tokens)], reference(i, ids[:, i].to(device)))
        assert not result[len(tokens) :].any()

    # DSPARK gamma=5 verifies six tokens per request, including the bonus token.
    for mode, width in ((ForwardMode.DECODE, 1), (ForwardMode.TARGET_VERIFY, 6)):
        count = 3 * width
        indices = torch.empty(count, ids.shape[-1], dtype=ids.dtype, device=device)

        def forward():
            return [e.private_lookup(indices, i, None) for i, e in enumerate(embeds)]

        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with graph_capture(stream=stream):
            forward()
            with torch.cuda.graph(graph, stream=stream):
                output = forward()
        torch.cuda.current_stream().wait_stream(stream)
        for step, bs in enumerate((3, 1, 2, 3)):
            n = bs * width
            inp = (torch.arange(n, device=device) + 1 + step * 3) % 16
            batch = SimpleNamespace(
                input_ids=inp,
                req_pool_indices=torch.arange(bs, device=device),
                positions=torch.arange(n, device=device) % width + 7,
                forward_mode=mode,
                engram_staged_rows=None,
                ragged_verify_layout=None,
                out_cache_loc=torch.arange(1, n + 1, device=device),
                spec_info=SimpleNamespace(draft_token_num=width),
            )
            before = hasher.history.clone()
            stager.stage_forward(batch, replay=True)
            assert torch.equal(hasher.history, before)
            expected_ids = hasher(inp, batch)
            graph.replay()
            for i, rows in enumerate(output):
                assert torch.equal(rows[:n], reference(i, expected_ids[:, i])), (
                    mode,
                    bs,
                    i,
                )
    stager.pool.shutdown()


def main():
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 2, "requires two CUDA ranks"
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    init_distributed_environment(world_size=2, rank=rank, local_rank=local_rank)
    publish_build_topology(world_rank=rank, tp_size=2, ep_size=2)
    initialize_model_parallel(backend="nccl")
    try:
        for mxfp4, pipelined in itertools.product((False, True), repeat=2):
            validate(mxfp4, device, pipelined)
        torch.cuda.synchronize(device)
        if rank == 0:
            print(
                "TP2 cpu_private Engram passed FP8 and MXFP4 eager and CUDA graph comparisons"
            )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()

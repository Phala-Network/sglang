"""Numerical coverage for the Triton v2 grouped wo_a path and its live graph routes."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend
from sglang.srt.lora.dense.mla_correction import (
    apply_correction,
    prepare_grouped_correction,
)
from sglang.srt.lora.layers import ColumnParallelLinearWithLoRA
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import published_topology

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA Triton kernels",
)
@pytest.mark.parametrize("mode", ["eager", "prefill_graph", "decode_graph"])
def test_grouped_lora_matches_token_and_group_reference(mode):
    with published_topology():
        _check_grouped_correction(mode)


def _check_grouped_correction(mode):
    # TP-local views can have gaps between tokens, even with a single local group.
    groups, capacity, width, out = 1 if mode == "eager" else 4, 41, 33, 23
    max_rank = 45 if mode == "eager" else 64
    ranks, scales = [0, 45, 17], [0.0, 0.5, -0.25]
    slots, dtype = len(ranks), torch.bfloat16
    rng = torch.Generator().manual_seed(42)

    def values(*shape):
        return torch.randint(-2, 3, shape, generator=rng).to(dtype) / 8

    a = values(slots, max_rank, width)
    b = values(slots, groups, out, max_rank)
    for slot, rank in enumerate(ranks):
        # A padded rank tail or an inactive adapter must never contribute.
        a[slot, rank:] = float("nan")
        b[slot, :, :, rank:] = float("nan")
    backend = TritonV2LoRABackend(slots, torch.device("cuda"))
    base_layer = ColumnParallelLinear(
        width, groups * out, bias=False, parallel_group="replicated"
    ).cuda()
    layer = ColumnParallelLinearWithLoRA(base_layer, backend)
    layer.set_lora_info(a.cuda(), b.flatten(1, 2).cuda())
    x_cpu = values(capacity, groups + 1, width)
    x = x_cpu.cuda()[:, :groups]
    base = values(groups, capacity, out).transpose(0, 1)
    output = torch.empty_like(base, device="cuda")

    lengths = [2, 17, 1, 5]
    adapters = [2, 1, 0, 1]
    if mode == "decode_graph":
        # Exercise mixed slots in non-monotonic order.
        adapters = [2, 0, 1, 2, 1] * 5 + [0] * (capacity - 25)
        lengths = [1] * len(adapters)
        backend.init_decode_cuda_graph_batch_info(capacity, num_tokens_per_req=1)
    elif mode == "prefill_graph":
        backend.init_prefill_cuda_graph_batch_info(capacity, max_num_requests=5)

    def prepare(lengths, adapters, ranks, scales, *, graph_mode):
        if mode != "decode_graph" and sum(lengths) < capacity:
            lengths = lengths + [capacity - sum(lengths)]
            adapters = adapters + [0]
        decode = mode == "decode_graph"
        backend.prepare_lora_batch(
            SimpleNamespace(
                forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
                batch_size=len(lengths),
                extend_num_tokens=sum(lengths),
                extend_seq_lens_cpu=lengths,
                extend_seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
                return_logprob=False,
            ),
            weight_indices=adapters,
            lora_ranks=ranks,
            scalings=scales,
            use_decode_cuda_graph=graph_mode and decode,
            use_prefill_cuda_graph=graph_mode and mode == "prefill_graph",
        )

    def run_once():
        # Capture must rebuild the route, even when warmup used the same bucket.
        backend.reset_routing_cache()
        apply_correction(prepare_grouped_correction(layer, x), output)

    if mode != "eager":
        # Capture a base-only bucket, then change slots, ranks, scales and live length.
        initial = [1] * capacity if mode == "decode_graph" else [capacity]
        prepare(
            initial, [0] * len(initial), [0] * slots, [0.0] * slots, graph_mode=True
        )
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_once()
        with torch.cuda.graph(graph, stream=stream):
            run_once()
        torch.cuda.current_stream().wait_stream(stream)
        prepare(lengths, adapters, ranks, scales, graph_mode=True)
        output.copy_(base)
        graph.replay()
        replayed = output.cpu()

    prepare(lengths, adapters, ranks, scales, graph_mode=False)
    output.copy_(base)
    run_once()
    eager = output.cpu()
    if mode != "eager":
        torch.testing.assert_close(replayed, eager, atol=0, rtol=0)

    expected = base.clone()
    start = 0
    for length, slot in zip(lengths, adapters):
        rows, rank = slice(start, start + length), ranks[slot]
        if rank:
            for group in range(groups):
                hidden = (x_cpu[rows, group].float() @ a[slot, :rank].float().T).to(
                    dtype
                )
                delta = hidden.float() @ b[slot, group, :, :rank].float().T
                # Grouped B adds the prior in FP32 before its single BF16 store.
                expected[rows, group] = base[rows, group].float() + delta * scales[slot]
        start += length
    # Includes inactive rows and every trailing padding row of the captured bucket.
    torch.testing.assert_close(eager, expected, atol=0, rtol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

"""The K3 push-plane kernels on a workspace without a multicast mapping (the GPU
confidential-computing case), forced with TORCH_SYMM_MEM_DISABLE_MULTICAST=1 so it
runs on any NVLink box: nvlink_comm's push all-reduce (full and low-SM grids),
the fused-norm push, gemm_ag and moe_front_ag, against NCCL; a mixed loop over
the shared phase word; and a CUDA graph replay.

Usage::

    python test/phala/k3_unicast_ar/test_k3_unicast_kernels_gpu.py   # torchrun, 2/4/8 GPUs
"""

from __future__ import annotations

import atexit
import functools
import logging
import os

import pytest
import torch
import torch.distributed as dist

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "LOCAL_RANK" not in os.environ,
    reason="needs CUDA under torchrun: run the file directly",
)

H = 7168
NORM_DIM = 3584
MB = 1024 * 1024
FRONT_N = 896 + 3584
LOW_SM_BLOCKS = 8


def _device() -> torch.device:
    return torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")


@functools.cache
def _init():
    import sglang.srt.distributed.parallel_state as ps
    from sglang.kernels.ops.communication import kimi_k3_comm
    from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.runtime_context import get_parallel

    # symmetric memory without a multicast VA, as under GPU CC
    os.environ["TORCH_SYMM_MEM_DISABLE_MULTICAST"] = "1"
    torch.cuda.set_device(_device())
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(dist.get_world_size())),
        local_rank=int(os.environ["LOCAL_RANK"]),
        backend="nccl",
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    torch.cuda.set_stream(torch.cuda.Stream())
    comm = CustomAllReduceV2(
        coord.cpu_group, _device(), max_pull_size=1 * MB, max_push_size=4 * MB
    )
    assert not comm.disabled and not comm.has_multicast
    kimi_k3_comm.register_comm(lambda: comm.obj, world_size=comm.world_size)
    register_comm_cleanup(comm)
    nccl = dist.new_group(backend="nccl", device_id=_device())
    low_sm = comm._lease.get_communicator(push_blocks=LOW_SM_BLOCKS)
    return coord.cpu_group, nccl, comm, low_sm


def _get():
    if torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("the K3 push-plane kernels run on SM100+")
    return _init()


def _int(n: int, seed: int, per_rank: bool = True) -> torch.Tensor:
    # small ints: an fp32-accumulated sum over the ranks is exact in bf16
    rank = dist.get_rank() if per_rank else 0
    g = torch.Generator().manual_seed(seed * 1009 + rank)
    return torch.randint(0, 16, (n,), generator=g).to(torch.bfloat16).to(_device())


def _all_reduce_ref(x, residual=None):
    ref = x.clone()
    dist.all_reduce(ref, group=_get()[1])
    return ref if residual is None else ref + residual


def _all_gather_ref(local):
    parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, local.contiguous(), group=_get()[1])
    return torch.cat(parts, dim=1)


def _push(comm, x, residual=None):
    from sglang.kernels.ops.communication import nvlink_comm

    rows = x.view(-1, NORM_DIM)
    res = None if residual is None else residual.view(-1, NORM_DIM)
    nvlink_comm.all_reduce_push(comm, rows, rows, res)


@pytest.mark.parametrize("bs", [1, 8, 36])
@pytest.mark.parametrize("low_sm", [False, True])
@pytest.mark.parametrize("use_residual", [False, True])
@torch.inference_mode()
def test_push_all_reduce(bs, low_sm, use_residual):
    _, _, comm, low_sm_comm = _get()
    x = _int(bs * H, bs)
    residual = _int(bs * H, bs + 7, per_rank=False) if use_residual else None
    ref = _all_reduce_ref(x, residual)
    _push(low_sm_comm if low_sm else comm.obj, x, residual)
    torch.testing.assert_close(x, ref, atol=0, rtol=0)


@pytest.mark.parametrize("num_tokens", [1, 24, 72])
@torch.inference_mode()
def test_push_norm_prefix(num_tokens):
    from sglang.kernels.ops.communication import fused_all_reduce

    comm = _get()[2]
    x = _int(num_tokens * 3 * NORM_DIM, num_tokens + 41)
    weight = _int(NORM_DIM, 43, per_rank=False) + 1
    reduced = _all_reduce_ref(x)
    fused_all_reduce.push.all_reduce_norm_prefix(
        comm.obj, x, weight, 1e-6, num_norm_rows=num_tokens, cluster_size=7
    )
    tail = num_tokens * NORM_DIM
    torch.testing.assert_close(x[tail:], reduced[tail:], atol=0, rtol=0)
    v = reduced[:tail].view(num_tokens, NORM_DIM).float()
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6) * weight.float()
    torch.testing.assert_close(x[:tail].view(num_tokens, NORM_DIM), v.bfloat16())


@pytest.mark.parametrize("num_tokens", [1, 12, 64])
@pytest.mark.parametrize("use_c", [False, True])
@torch.inference_mode()
def test_gemm_ag(num_tokens, use_c):
    from sglang.kernels.ops.communication import gemm_ag

    world = _get()[2].world_size
    g = torch.Generator().manual_seed(num_tokens)
    x = (torch.randn(num_tokens, gemm_ag.K, generator=g) / 16).bfloat16()
    w = (torch.randn(gemm_ag.N, gemm_ag.K, generator=g) / 16).bfloat16()
    b = torch.randn(num_tokens, gemm_ag.N, generator=g).bfloat16()
    c = torch.randn(num_tokens, gemm_ag.N, generator=g).bfloat16() if use_c else None
    x, w, b = x.to(_device()), w.to(_device()), b.to(_device())
    c = None if c is None else c.to(_device())
    ref = (x.float() @ w.float().T).bfloat16() + b
    ref = ref if c is None else ref + c
    out = torch.empty_like(b)
    if num_tokens <= gemm_ag.GEMV_MAX_TOKENS:
        gemm_ag.gemm_ag_up_proj(world, x, w, b, c, out)
    else:
        cols = gemm_ag.N // world
        rank = dist.get_rank()
        local = (x @ w[rank * cols : (rank + 1) * cols].T).contiguous()
        gemm_ag.gather_add3(world, local, b, c, out)
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("num_tokens", [18, 96, 256])
@torch.inference_mode()
def test_moe_front_all_gather(num_tokens):
    from sglang.kernels.ops.communication import moe_front_ag

    world = _get()[2].world_size
    n_local = FRONT_N // world
    g = torch.Generator().manual_seed(num_tokens * 1009 + dist.get_rank())
    wide = torch.randn(num_tokens, n_local + 64, generator=g).to(_device())
    wide[0, :4] = 0.0  # a +0.0 vector: the marker remap must not hang the spin
    block = wide[:, :n_local]
    out = torch.empty(num_tokens, FRONT_N, device=_device())
    moe_front_ag.moe_front_all_gather(world, block, out)
    torch.testing.assert_close(out, _all_gather_ref(block), atol=0, rtol=0)


@torch.inference_mode()
def test_mixed_rounds_share_the_phase():
    # every kernel commits the one phase word; the low-SM grid is interleaved
    from sglang.kernels.ops.communication import gemm_ag, moe_front_ag

    _, _, comm, low_sm_comm = _get()
    world = comm.world_size
    for it in range(48):
        x = _int((1, 8, 36)[it % 3] * H, 3000 + it)
        ref = _all_reduce_ref(x)
        _push((comm.obj, low_sm_comm)[it % 2], x)
        torch.testing.assert_close(x, ref, atol=0, rtol=0)
        if it % 3 == 0:
            block = torch.randn(24, FRONT_N // world, device=_device())
            out = torch.empty(24, FRONT_N, device=_device())
            moe_front_ag.moe_front_all_gather(world, block, out)
            torch.testing.assert_close(out, _all_gather_ref(block), atol=0, rtol=0)
        if it % 3 == 1:
            local = _int(4 * gemm_ag.N // world, 5000 + it).view(4, -1)
            b = torch.zeros(4, gemm_ag.N, dtype=torch.bfloat16, device=_device())
            out = gemm_ag.gather_add3(world, local, b, None, torch.empty_like(b))
            torch.testing.assert_close(out, _all_gather_ref(local), atol=0, rtol=0)


@torch.inference_mode()
def test_graph_capture():
    cpu_group, _, comm, low_sm_comm = _get()
    n = 8 * H
    res = _int(n, 99, per_rank=False)
    gx = torch.zeros(n, dtype=torch.bfloat16, device=_device())
    gy = torch.zeros(n, dtype=torch.bfloat16, device=_device())

    def run():
        _push(comm.obj, gx, res)
        _push(low_sm_comm, gy, res)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    dist.barrier(group=cpu_group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for it in range(4):
        vx, vy = _int(n, 5000 + it), _int(n, 6000 + it)
        ref_x, ref_y = _all_reduce_ref(vx, res), _all_reduce_ref(vy, res)
        gx.copy_(vx)
        gy.copy_(vy)
        dist.barrier(group=cpu_group)
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(gx, ref_x, atol=0, rtol=0)
        torch.testing.assert_close(gy, ref_y, atol=0, rtol=0)


if __name__ == "__main__":
    from sglang.test.kernels.utils import multigpu_pytest_main

    multigpu_pytest_main(__name__, __file__, num_gpus=(2, 4, 8))

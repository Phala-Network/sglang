"""SM90: use shared K on dense rows and direct addresses on sparse rows."""

import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    _fp4_index_k_tile,
    _fp4_index_logits_from_k,
    _fp4_index_row_query,
)


# Capacity is 2048 x 8. The grouped path can share K for all six verify
# positions. These crossovers are device lengths, not capture bucket sizes.
GROUP_LIMIT = 28672
SINGLE_LIMIT = 16384


@triton.jit
def _prepare(
    q,
    w,
    ids,
    mapping,
    lens,
    data,
    mask,
    out,
    Q0,
    Q1,
    W0,
    M0,
    D0,
    C0,
    O0,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    LIMIT: tl.constexpr,
):
    first = tl.program_id(0) * GROUP
    worker = tl.program_id(1)
    lanes = tl.arange(0, 8)
    lengths = tl.minimum(tl.load(lens + first + lanes, lanes < GROUP, 0), WIDTH)
    # One request can straddle the crossover. The paths own disjoint rows.
    dense = tl.max(tl.where(lengths <= LIMIT, lengths, 0), axis=0)
    if dense > 0:
        req = tl.load(ids + first).to(tl.int64)
        for tile in range(worker, tl.cdiv(dense, 128), tl.num_programs(1)):
            col = tile * 128 + tl.arange(0, 128)
            slot = tl.load(mapping + req * M0 + col, col < dense, 0).to(tl.int64)
            lo, hi = _fp4_index_k_tile(data, slot, col < dense, PAGE, D0, 128, 64)
            for lane in tl.range(GROUP, loop_unroll_factor=1):
                row = first + lane
                count = tl.minimum(tl.load(lens + row), WIDTH)
                if count <= LIMIT:
                    even, odd, weight = _fp4_index_row_query(
                        q, w, row, Q0, Q1, W0, 32, 64
                    )
                    valid = (col < count) & tl.load(
                        mask + row * C0 + col, col < count, False
                    )
                    scores = _fp4_index_logits_from_k(even, odd, weight, lo, hi, valid)
                    tl.store(out + row * O0 + col, scores, col < count)
    if tl.max(lengths, axis=0) > LIMIT:
        for lane in tl.range(GROUP, loop_unroll_factor=1):
            row = first + lane
            count = tl.minimum(tl.load(lens + row), WIDTH)
            if count > LIMIT:
                for offset in range(worker * 1024, count, tl.num_programs(1) * 1024):
                    col = offset + tl.arange(0, 1024)
                    tl.store(out + row * O0 + col, -float("inf"), mask=col < count)


@triton.jit
def _direct(
    q,
    w,
    ids,
    mapping,
    lens,
    data,
    blocks,
    out,
    Q0,
    Q1,
    W0,
    M0,
    D0,
    B0,
    O0,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    LIMIT: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.minimum(tl.load(lens + row), WIDTH)
    if count > LIMIT:
        req = tl.load(ids + row).to(tl.int64)
        even, odd, weight = _fp4_index_row_query(q, w, row, Q0, Q1, W0, 32, 64)
        for tile in range(tl.program_id(1), 128, tl.num_programs(1)):
            j = tile * 128 + tl.arange(0, 128)
            block = tl.load(blocks + row * B0 + j // 8)
            col = block * 8 + j % 8
            valid = (block >= 0) & (col < count)
            slot = tl.load(mapping + req * M0 + col, valid, 0).to(tl.int64)
            lo, hi = _fp4_index_k_tile(data, slot, valid, PAGE, D0, 128, 64)
            scores = _fp4_index_logits_from_k(even, odd, weight, lo, hi, valid)
            tl.store(out + row * O0 + col, scores, mask=valid)


def score(q, weights, req, mapping, lens, data, blocks, mask, width, group, out):
    # Only native request-major verification metadata permits grouped reads.
    rows = q.shape[0]
    group = 6 if group == 6 and rows % 6 == 0 else 1
    limit = GROUP_LIMIT if group == 6 else SINGLE_LIMIT
    groups = rows // group
    args = (
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        mapping.stride(0),
        data.stride(0),
    )
    page = data.shape[1] // 68
    _prepare[(groups, min(224, triton.cdiv(528, groups)))](
        q,
        weights,
        req,
        mapping,
        lens,
        data,
        mask,
        out,
        *args,
        mask.stride(0),
        out.stride(0),
        width,
        page,
        group,
        limit,
    )
    _direct[(rows, min(128, max(8, triton.cdiv(1056, rows))))](
        q,
        weights,
        req,
        mapping,
        lens,
        data,
        blocks,
        out,
        *args,
        blocks.stride(0),
        out.stride(0),
        width,
        page,
        limit,
    )
    return out


@triton.jit(do_not_specialize=["n", "stride"])
def _mask_tail(scores, lengths, n, stride):
    row = tl.program_id(0)
    start = tl.maximum(tl.load(lengths + row), 0) + tl.program_id(1) * 1024
    if start < n:
        cols = start + tl.arange(0, 1024)
        tl.store(scores + row.to(tl.int64) * stride + cols, -float("inf"), cols < n)


def mask_tail(scores, lengths):
    """Mask only the invisible suffix, without a dense boolean allocation.

    Leave the 8-wide amax to the original selector: a Triton max can change
    the sign of a tied zero, which changes CUDA top-k at the cutoff.
    """
    rows, width = scores.shape
    _mask_tail[(rows, triton.cdiv(width, 1024))](
        scores, lengths.contiguous(), width, scores.stride(0)
    )

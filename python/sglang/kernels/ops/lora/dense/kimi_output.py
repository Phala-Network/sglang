# SPDX-License-Identifier: Apache-2.0
"""Fused in-place LoRA on a replicated Kimi output site."""

import triton
import triton.language as tl


@triton.jit
def _project(
    Y,
    A,
    B,
    Mask,
    Shared,
    Prefix,
    stride,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    active = tl.load(Mask + row) != 0
    if Shared is None:
        if not active:
            return
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    ptr = Y + row * stride + cols
    x = tl.load(ptr, valid, 0.0).to(tl.float32)
    if Shared is not None:
        shared = tl.load(Shared + row * WIDTH + cols, valid, 0.0)
        x = (x + shared.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if active:
        delta = tl.zeros((BLOCK,), tl.float32)
        for k in tl.static_range(RANK):
            offset = k * WIDTH + cols
            a = tl.load(A + offset, valid, 0.0).to(tl.float32)
            b = tl.load(B + offset, valid, 0.0).to(tl.float32)
            delta += tl.sum(x * a, axis=0) * b
        x = (x + delta).to(tl.bfloat16).to(tl.float32)
    if Prefix is not None:
        prefix = tl.load(Prefix + row * WIDTH + cols, valid, 0.0)
        x += prefix.to(tl.float32)
    tl.store(ptr, x.to(tl.bfloat16), valid)


def project_output(y, a, b, mask, shared=None, prefix=None):
    width = a.size(1)
    _project[(len(y),)](
        y,
        a,
        b,
        mask,
        shared,
        prefix,
        y.stride(0),
        width,
        a.size(0),
        triton.next_power_of_2(width),
        num_warps=8,
    )

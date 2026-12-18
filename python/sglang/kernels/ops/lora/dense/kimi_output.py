# SPDX-License-Identifier: Apache-2.0
"""Fused in-place LoRA on a replicated Kimi output site."""

import triton
import triton.language as tl


@triton.jit
def _project(
    Y, A, B, Mask, stride, WIDTH: tl.constexpr, RANK: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    if tl.load(Mask + row).to(tl.float32) == 0:
        return
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    ptr = Y + row * stride + cols
    x = tl.load(ptr, valid, 0.0).to(tl.float32)
    delta = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(RANK):
        offset = k * WIDTH + cols
        a = tl.load(A + offset, valid, 0.0).to(tl.float32)
        b = tl.load(B + offset, valid, 0.0).to(tl.float32)
        delta += tl.sum(x * a, axis=0) * b
    tl.store(ptr, (x + delta).to(tl.bfloat16), valid)


def project_output(y, a, b, mask):
    width = a.size(1)
    _project[(len(y),)](
        y,
        a,
        b,
        mask,
        y.stride(0),
        width,
        a.size(0),
        triton.next_power_of_2(width),
        num_warps=8,
    )

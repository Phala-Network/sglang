"""Compare HiCache host allocation runs under seeded, page-aligned prefix churn."""

import random
from math import ceil
from time import perf_counter

import torch

PAGE_SIZE = 64
CAPACITY = 3_060_800
LIVE_PAGES = round(CAPACITY / PAGE_SIZE * 0.99)
STEPS = 500


def simulate(sort_on_merge: bool):
    rng = random.Random(42)
    slots = torch.arange(CAPACITY, dtype=torch.int64)
    live, free = slots.split(LIVE_PAGES * PAGE_SIZE)
    runs = 0
    sort_seconds = 0.0
    for _ in range(STEPS):
        # Replace a contiguous logical prefix, which can span prior allocations.
        pages = rng.randint(ceil(100_000 / PAGE_SIZE), 300_000 // PAGE_SIZE)
        start = rng.randint(0, LIVE_PAGES - pages) * PAGE_SIZE
        prefix = live[start : start + pages * PAGE_SIZE]
        # Each request exceeds the 1% reserve, forcing exactly one merge.
        merged = torch.cat([free, prefix])
        if sort_on_merge:
            before = perf_counter()
            merged = torch.sort(merged).values
            sort_seconds += perf_counter() - before
        allocated = merged[: prefix.numel()]
        free = merged[prefix.numel() :]
        runs += 1 + torch.count_nonzero(allocated.diff() != 1).item()
        prefix.copy_(allocated)

    print(
        f"{'sorted' if sort_on_merge else 'old'}: {runs / STEPS:.2f} runs/alloc, "
        f"{1000 * sort_seconds / STEPS:.3f} ms sort/merge"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    simulate(False)
    simulate(True)

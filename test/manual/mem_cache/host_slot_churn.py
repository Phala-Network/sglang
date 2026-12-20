"""Compare HiCache host allocation runs under seeded, page-aligned LRU churn."""

import random
from math import ceil
from statistics import mean
from time import perf_counter

import torch

PAGE_SIZE = 64
CAPACITY = 3_060_800
WARMUP = 3_000
STEPS = 2_000


def entry_size(rng: random.Random) -> int:
    # Favor small entries so whole-entry evictions leave about 1% slack.
    while True:
        pages = ceil(20_000 * rng.paretovariate(2) / PAGE_SIZE)
        if pages * PAGE_SIZE <= 300_000:
            return pages * PAGE_SIZE


def simulate(sort_on_merge: bool):
    rng = random.Random(42)
    free = torch.arange(CAPACITY, dtype=torch.int64)
    lru = []
    runs = []
    sort_ms = []
    free_sizes = []
    multi_runs = []
    # Start full so no allocation can draw from an untouched initial tail.
    while len(free) > 300_000:
        size = min(entry_size(rng), len(free) - ceil(20_000 / PAGE_SIZE) * PAGE_SIZE)
        lru.append(free[:size])
        free = free[size:]
    lru.append(free)
    free = free[:0]

    for step in range(WARMUP + STEPS):
        for _ in range(4):
            lru.append(lru.pop(rng.randrange(len(lru))))

        # Resample exact replacements before committing any evictions.
        while True:
            size = entry_size(rng)
            victims = 0
            freed = 0
            while len(free) + freed < size:
                freed += len(lru[victims])
                victims += 1
            if size != freed:
                break

        if victims:
            free = torch.cat([free, *lru[:victims]])
            del lru[:victims]
            if sort_on_merge:
                before = perf_counter()
                free = torch.sort(free).values
                elapsed = perf_counter() - before
                if step >= WARMUP:
                    sort_ms.append(elapsed * 1000)

        allocated = free[:size]
        free = free[size:]
        lru.append(allocated)
        if step < WARMUP:
            continue

        free_sizes.append(len(free))
        runs.append(1 + torch.count_nonzero(allocated.diff() != 1).item())
        if victims > 1:
            multi_runs.append(runs[-1])

    p90 = sorted(runs)[ceil(0.9 * STEPS) - 1]
    print(
        f"{'sorted' if sort_on_merge else 'old'}: {mean(runs):.2f} runs/alloc, "
        f"p90 {p90}, {1 - mean(free_sizes) / CAPACITY:.2%} occupancy, "
        f"{len(multi_runs)}/{STEPS} allocations evicted multiple entries"
    )
    print(
        f"Multi-eviction runs/alloc: {mean(multi_runs):.2f} average, "
        f"p90 {sorted(multi_runs)[ceil(0.9 * len(multi_runs)) - 1]}"
    )
    if sort_ms:
        print(
            f"{len(sort_ms)} sorts: {mean(sort_ms):.3f} ms average, "
            f"{max(sort_ms):.3f} ms max"
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    simulate(False)
    simulate(True)

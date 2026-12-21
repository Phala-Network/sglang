"""CPU time to stage a prefill's cpu_private Engram rows: torch path against native.

Runs EngramPrivateStager.stage on one TP2 rank's shard without a GPU, so the copy to
the device is not included. Paths alternate on fresh random tokens, so rows are cold
and load on the machine affects both. Every path's first rows are compared.

    python bench_engram_private_staging.py --table-gib 4
"""

import argparse
import random
import statistics
import time
from array import array
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.environ import envs
from sglang.srt.layers.engram import (
    EngramEmbedding,
    EngramHasher,
    EngramLayout,
    _find_next_prime,
)
from sglang.srt.layers.engram_staging import EngramPrivateStager
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import published_topology

VOCAB = 20000
RECORD, HEADS, NGRAM = 264, 8, 4  # DeepSeek-V4.1 Flash: fp8 rows and their scales


def build_layout(table_gib: float) -> EngramLayout:
    rows = int(table_gib * 2**30 / RECORD / (HEADS * (NGRAM - 1) // 2))
    seen: set[int] = set()
    primes = tuple(
        tuple(
            tuple(_find_next_prime(rows, seen) for _ in range(HEADS))
            for _ in range(NGRAM - 1)
        )
        for _ in range(2)
    )
    return EngramLayout(
        max_ngram_size=NGRAM,
        layer_ids=(1, 14),
        num_embeddings=tuple(sum(map(sum, layer)) for layer in primes),
        primes=primes,
        n_heads=HEADS,
        head_dim=256,
    )


def build_stagers(layout: EngramLayout, paths: list[tuple[bool, int]]) -> dict:
    vocab = {str(i): i for i in range(VOCAB)}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab)))
    hasher = EngramHasher(layout, tokenizer, 0, VOCAB)
    hasher.image_token_id = VOCAB - 1
    get_context().override(
        "bench", engram_config=EngramConfig.from_dict({"placement": "cpu_private"})
    )
    pattern = torch.randint(256, (64 << 20,), dtype=torch.uint8)
    embeds = []
    for i, rows in enumerate(layout.num_embeddings):
        embed = EngramEmbedding(
            rows, layout.head_dim, layout.layer_ids[i], layout.column_bounds(i)
        )
        for part in embed.records.view(-1).split(pattern.numel()):
            part.copy_(pattern[: part.numel()])
        embeds.append(embed)
    stagers = {}
    for native, threads in paths:
        with (
            patch.object(torch.cuda, "Stream"),
            envs.SGLANG_OPT_ENGRAM_PRIVATE_NATIVE_STAGING.override(native),
            envs.SGLANG_ENGRAM_PRIVATE_GATHER_THREADS.override(threads),
        ):
            name = f"{'native' if native else 'torch'}, {threads} threads"
            stagers[name] = EngramPrivateStager(hasher, embeds, torch.device("cpu"), 1)
            assert (stagers[name].native is not None) == native
    return stagers


def random_batch(tokens: int) -> SimpleNamespace:
    ids = array("q", random.choices(range(VOCAB - 1), k=tokens))
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        encoder_swa_reset=None,
        prefix_lens=[0],
        extend_lens=[tokens],
        reqs=[SimpleNamespace(full_untruncated_fill_ids=ids)],
    )


def huge_page_share() -> float:
    with open("/proc/self/smaps_rollup") as f:
        kb = {line.split()[0]: line.split()[1] for line in f}
    return int(kb["AnonHugePages:"]) / int(kb["Rss:"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-gib", type=float, default=4, help="per layer")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 8192, 32768])
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--repeats", type=int, default=41)
    parser.add_argument("--rank", type=int, default=0, choices=(0, 1))
    args = parser.parse_args()
    torch.set_num_threads(1)  # As ModelRunner.load_model does.
    random.seed(args.rank)

    paths = [(native, t) for t in args.threads for native in (False, True)]
    with (
        published_topology(tp_size=2, ranks={"world_rank": args.rank}),
        patch.object(torch.cuda, "stream", return_value=nullcontext()),
    ):
        stagers = build_stagers(build_layout(args.table_gib), paths)
        print(f"huge pages: {huge_page_share():.0%} of resident memory")
        for tokens in args.tokens:
            batch = random_batch(tokens)
            rows = [s.stage(batch)[0].clone() for s in stagers.values()]
            assert all(torch.equal(rows[0], other) for other in rows[1:])
            times = {name: [] for name in stagers}
            for _ in range(args.repeats):
                for name, stager in stagers.items():
                    batch = random_batch(tokens)
                    start = time.perf_counter()
                    stager.stage(batch)
                    times[name].append((time.perf_counter() - start) * 1e3)
            for name, ms in times.items():
                p25, p50, p75 = statistics.quantiles(ms, n=4)
                print(
                    f"{tokens:6d} tokens, {name:17s}: median {p50:6.1f} ms "
                    f"(min {min(ms):.1f}, p25 {p25:.1f}, p75 {p75:.1f})",
                    flush=True,
                )


if __name__ == "__main__":
    main()

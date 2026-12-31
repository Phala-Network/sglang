# Unified r9 qualification

The opt-in H200 prefill scheduler allows two long prompts to take turns. It
runs at most one partial row per batch. Use `SGLANG_FAIR_PREFILL=1`
**only on the prefill worker**, with
`--disable-overlap-schedule`, shortest-prefill-first, 256-token pages, PP1,
DP1 and 8192 for the chunk, prefill token and prefill graph ceilings. Keep
private CPU Engram and the existing decode configuration. Qualify with a
prefill static memory fraction of 0.75. Do not enable decode radix caching.

Enable `SGLANG_OPT_DSV41_SM90_CANDIDATES=1` on both H200 workers. Use
`SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1` only on decode. Keep TP row
sharding off. Check both workers with the candidate digest, including mixed
short and long histories in one graph replay. Run the Hopper regression on
one H200 using the installed modules (not a source checkout on PYTHONPATH):

```bash
python -m pytest -q test/manual/layers/test_hopper_candidates.py
```

Compare isolated and mixed continuations on both routes against two runs of
an unchanged engine. Report output divergence, verification counts, time per
step and drain separately. A faster kernel does not guarantee a faster tail.

Check cold prompts and their neighbors separately: moving continuations
forward can delay the largest prompt even if p95 falls. Verify that aborting
either long request leaves the other able to finish. To roll back, restore
the accepted r8 profile, including the 4096 ceilings, overlap and original
memory fraction. No previous release's acceptance applies to these changes.

The candidate retains DeepSeek V4.1 full-context DSPARK verification and H200
Protected PCIe support for same-host NIXL disaggregation. Set
`SGLANG_NIXL_GPU_AUX=1` on both workers and share their PID and IPC namespaces.
Keep the worker network addresses distinct. The default is host metadata.

Before tagging, record two candidate boots, the adapter SHA-256, paired base and
adapter throughput ratios of at least 0.95 and operator approval. Verify the
full context, reject over-limit input, and confirm a follow-up request succeeds
without a restart. The r8 qualification does not apply to r9.

See the [patch inventory and next rebase procedure](PATCHES.md).

Run `bash docker/phala/v1.0.1/qualify.sh` from the committed checkout. The script
checks the installed overlay, the DeepSeek Flash-1214 TP2 EP2 profiles, and both
CPU suites. Run the [offline Kimi TP8 argument check](kimi/README.md) separately
with the verified model metadata and output adapter.

CPU qualification runs the private Engram reference cases with Triton's
interpreter to catch missing kernel arguments. Before tagging, run both GPU
checks against the candidate image to verify CUDA compilation and TP2 staging.

```bash
python -m pytest -q test/registered/kernels/ops/embeddings/test_engram_gather.py::test_engram_dequant_private
torchrun --standalone --nproc-per-node=2 test/manual/layers/test_engram_private_gpu.py
```

## DeepSeek profiles

Use `ds-canary.env` as the container env file for the default normal-8k profile with
`--cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 8192 --lora-backend triton_v2`.
All profiles pass --boundary-reduction rs+rsv for the target and draft.
The fallback uses `ds-fallback.env` and
`--cuda-graph-backend-prefill disabled --lora-backend triton`.
The default keeps the behavior of c598350242. Both base env files explicitly
turn off the additions in #180–182. Recovery keeps rank consensus on. Disable
dual graphs with legacy Triton. The async readback worker performs process-group
collectives and terminates the server on divergence.

### Opt-in groups

Start with `ds-canary.env` and a 32768 prefill ceiling. Apply the matching overlay
for each isolated check. For `max` apply all three overlays. All serving profiles
keep bounded replay disabled. Each scheduler rank prints one fixed list of
optimization switches at startup. Check their values before measuring.

| Profile | Overlay | Enabled work |
|---|---|---|
| decode | `ds-decode.env` | Prepare DSPARK inputs once, fold the middle step and accelerate graph fills |
| transfers | `ds-transfers.env` | Pipeline private Engram staging, use the integer copy kernel, move IDs to a side stream and combine history with lookup |
| prefill | `ds-prefill.env` | Reuse combined indices, build candidates once and capture source projections |

Keep packed snapshots, fused relay gather, post fold, post-forward graphs,
scheduler shared-memory synchronization and blockwise rejection at zero.
A stalled scheduler peer can cause a spin of up to 1800 seconds. Kimi keeps
all three groups off.

- Compare greedy tokens for base and unc with each group off and on, including
  cache hits and retractions. Repeat with greedy and temperature 1 requests in
  the same batch. Greedy rows must match and rank consensus must stay silent.
- Record free memory after capture and step time at 1, 3 and 16 requests.

The default normal-8k profile, fast-32k and all recovery profiles explicitly
pass `--no-enable-decoder-swa-bounded-replay`. Fast-32k changes only the
ceiling to 32768. The scheduler chunk stays at 32768. Batches above the graph
ceiling run eagerly. Both models size KV before capture. The checks assert
that the post-capture sizing plan is off.

Flash-1214 has compression ratios 0, 1 and 2. Its B300 TP2 graph shares one
padded BF16 query allocation (0.5 GiB at 8192, 2 GiB at 32768). Startup checks
that allocation, projections, index and candidate buffers, tail storage and
replay headroom for long prefixes. Only pools with ratio 4 incur C4 scratch.
Startup logs peak reserved growth and free memory after capture, then checks
replay headroom again after decode graph initialization.

## Kimi profile

Use the `kimi-k3-1-pro/2026-12-21` profile with 16 running requests, prefill
interval 4, static fraction 0.90, Mamba ratio 0.20 and no aging flag. Pin
`--dsa-prefill-backend flashmla_kv --dsa-decode-backend flashmla_kv`,
`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0`, `SGLANG_DISABLE_DFLASH2_FUSED_SELECT=1`,
`SGLANG_DISABLE_DFLASH_AUX_GRAPH=1` and `SGLANG_ENABLE_FP8_SMALL_M_W8A16=0` for comparison with r13. Keep fused
selection and small-M FP8 disabled until the Kimi canary matches r13.

## Decoder bounded replay

**The gate is approved only for the designated drained canary B.** Production
replay stays disabled until the GPU run passes and the operator inspects the
off-to-on shift in prompt logprobs. Compare `max-replay` with `max` at the same
ceiling and settings. Replay-on profiles are qualification cases only.

Replay is approximate because the late layers compute only the last 128 prompt
tokens. Omitting the flag can enable it automatically with `triton_v2`.
The offline tests exercise `--enable-decoder-swa-bounded-replay` for fast
(32768) and fast-replay (8192). For GPU qualification compare fast with
fast-32k and fast-replay with normal-8k using `replay_gate.py`. The late
layers run on at most 8192 rows per graph (64 requests of 128 tokens).

## Production canary acceptance

r6 adds a DeepSeek V4.1 image cache, a recurrent-state fix for hybrid models and
model-independent upstream backports to r5. It passed the checks below on a test
CVM with two B300s and rolls out to DeepSeek one drained replica at a time, with
rollback to r5. r5 results do not count for r6. Kimi has no r6 rollout approval
until its [own gate](kimi/README.md#release-and-rollback) passes.

The r6 record requires these to pass on GPU:

- `test_unified_radix_cache_hicache.py`. With GPU confidential computing on, set
  `SGLANG_HICACHE_CUDA_HOST_ALLOC=1`, because host registration is unsupported there.
- Repeated DeepSeek images with `--mm-preprocess-cache-size-mb` set and unset.
  The processor tensors must be bit-identical. Cached and uncached output must
  differ no more than two cached runs do, within run-to-run noise. Do not require
  identical greedy text, because this engine does not repeat it on the same path.
  `/flush_cache` must succeed with every tokenizer worker running.

Not rerun for r6, which does not change these switches: the comparisons below that
toggle `SGLANG_ENABLE_FP8_SMALL_M_W8A16`, `SGLANG_ENABLE_SM103_MHC_MIX`,
`SGLANG_OPT_USE_EARLY_PDL_MHC_POST`, `SGLANG_OPT_DSV41_REUSE_PREFILL_COMBINED_INDICES`
and `SGLANG_OPT_DSV41_SINGLE_PREFILL_CANDIDATE_BUILD`. Not tested on a real server:
killing a tokenizer worker during a flush, and image cache eviction at its budget.

Use the exact attested digest. Keep request logging, crash dumps and
`--enable-request-time-stats-logging` off on both profiles. Lengths and wall-clock
timings can identify requests even when request IDs are suppressed.

Before expanding DeepSeek traffic, record the following for this digest.

- Compare large then small and small then large prefills against eager at both
  ceilings. Require identical greedy output in both orders. Record capture peak,
  free memory after capture and long-prefix bucket switches, and test a full
  scheduler chunk on each profile.
- Run the compressor PDL ordering regression and both TP2 adapter loading cases
  on B300. Exercise mixed base and unc requests, including a base-only reference.
- Compare greedy token logprobs on the same prompts and batch order with
  `SGLANG_ENABLE_FP8_SMALL_M_W8A16`, `SGLANG_ENABLE_SM103_MHC_MIX` and `SGLANG_OPT_USE_EARLY_PDL_MHC_POST` toggled
  independently. Review changes before rollout. SM103 mix drops the low BF16
  term. The post kernel assumes the residual was ready before the dependency wait.
- Compare greedy token logprobs on graph prefills with
  `SGLANG_OPT_DSV41_REUSE_PREFILL_COMBINED_INDICES` and
  `SGLANG_OPT_DSV41_SINGLE_PREFILL_CANDIDATE_BUILD` at 0 and 1. Neither may change
  any value beyond what repeats with the same setting do.
- Repeat greedy runs at batch sizes 1, 16 and 64. Require identical generated
  token sequences on repeats at each size. Record DSPARK acceptance length and
  compare with fallback. Investigate any regression before continuing.
- Run the [Kimi checks](kimi/README.md) on the drained replica. Roll back to r12
  on failure. Keep metrics aggregate and prompts private.

## Prefill graph timing

Keep `SGLANG_LOG_PREFILL_GRAPH_TIMING` unset or set to `0` in every serving profile.

One diagnostic server start separates launch cost, GPU idle time and rank waits in
the breakable prefill graph. Use it on an isolated canary with no other traffic.

1. Add `SGLANG_LOG_PREFILL_GRAPH_TIMING=1` to the fast-32k profile. At ceiling 8192
   a 32768-token prompt runs eagerly and logs no pass. For another ceiling, pass
   `--ceiling` to `report`. Keep request logging off.
2. From any machine, fetch the public prompt text named by `PROMPT_URL` in
   `test/manual/perf/prefill_graph_timing.py` and run `send` against the HTTPS
   endpoint. It checks the text's SHA-256 and sends token windows of 1024, 8192 and
   32768 tokens, cold and with a cached prefix that leaves 512 or 768 fresh tokens.
   Requests run one at a time with one output token. Three warmup rounds are dropped
   and 20 measured, interleaved.
3. Export the `Prefill graph marks:` lines of both ranks for exactly that run as
   text, CSV or JSON, in any order, and run `report` on them with `requests.jsonl`.
   `--detail` lists each segment and break. Cold cases must show 0 cached tokens.

The log lines carry no request ids. Two short marker prompts before each case have
bucket sizes that name the case and the round, and `report` uses a pass only where it
follows its markers directly. Other traffic or lost lines reduce the matched count
instead of shifting the results. Passes below 48 tokens are ignored as health probes.

Unset the variable for speed comparisons. It adds one timed device event per segment
and break, only to graph passes, so it biases a comparison with eager prefill. The
report shows the host cost of these events; their device cost is not measured.

- Launch cost: host time of a segment that found the device idle. The confidential
  computing share needs the same run on a machine with it off.
- Idle time: exact to the marker latency for segments, an upper bound for breaks,
  which hold several launches.
- Rank wait: how much later the other rank started a segment. The spread of segment
  ends between ranks bounds its error.

The timing does not see eager passes, decode, work before the pass starts or after
it ends (use the server's queue and time to first token metrics for the run), which
kernel inside a segment or break is slow, or link time that both ranks spend equally
in an all-reduce.

## Prefill graph work that is off until checked on B300

All profiles pin `SGLANG_OPT_DSV41_PREFILL_GRAPH_ATTENTION_MAX_TOKENS=0`.
The reviewed fix sets padded compressed KV indices to `-1` before each layer
attends. GPU accuracy, speed and memory measurements are still pending.

- Compare greedy tokens and first-token logprobs with the switch at 0 and 1024, for
  fresh lengths 1, 17, 500, 1000 and 1024, cold and on 8K and 200K cached prefixes,
  base and unc. Judge differences against the same comparison of graph and eager
  prefill with the switch at 0. A short accuracy eval must not drop.
- Send a long prompt, then a short one in the same bucket, then repeat the short one
  alone. Its logprobs must be identical both times.
- Repeat at batch sizes 1, 16 and 64, and with bounded replay on, where only the
  layers before the tail are captured.
- Check that startup passes the memory guard at ceilings 8192 and 32768 and compare
  the logged peak growth.
- Compare the prefill graph timing. `deepseek_v4_attention_with_output` must be gone
  from the breaks of buckets up to 1024 tokens, and the pass must be faster.

`SGLANG_OPT_DSV41_PREFILL_GRAPH_SOURCE_PROJECTIONS=1` runs the compressor and candidate
indexer projections inside the graph over all bucket rows. GEMMs pick their algorithm
by row count, so the projections can round differently from the eager ones, and the
compressed KV and index keys they produce stay in the prefix cache. Before setting it:

- Compare greedy tokens and first-token logprobs with source projections alone, at lengths up to the
  ceiling, and include LoRA and base requests in one batch.
- Prefill a prompt whole, then again in chunks that end in different buckets. Compare
  greedy tokens of a follow-up turn on each cached prefix, with the switch off and on.
- Check the startup memory guard at 8192 and 32768: the graph pool may grow by up to
  16 KiB per token of the ceiling, 512 MiB at 32768.
- `_low_ratio_source_projections` must be gone from the timing report's breaks,
  except in the late-layer tail with bounded replay on.

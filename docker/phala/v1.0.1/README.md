# Unified r1 qualification

See the [patch inventory and next rebase procedure](PATCHES.md).

Run `bash docker/phala/v1.0.1/qualify.sh` from the committed checkout. The script
checks the installed overlay, the DeepSeek Flash-1214 TP2 EP2 profiles, and both
CPU suites. Run the [offline Kimi TP8 argument check](kimi/README.md) separately
with the verified model metadata and output adapter.

## DeepSeek profiles

Use `ds-canary.env` as the container env file for the default normal-8k profile with
`--cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 8192 --lora-backend triton_v2`.
All profiles pass --boundary-reduction rs+rsv for the target and draft.
The fallback uses `ds-fallback.env` and
`--cuda-graph-backend-prefill disabled --lora-backend triton`.
Set `SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS`,
`SGLANG_OPT_ENGRAM_PRIVATE_NATIVE_STAGING`,
`SGLANG_OPT_DSV41_REUSE_PREFILL_COMBINED_INDICES`,
`SGLANG_OPT_DSV41_SINGLE_PREFILL_CANDIDATE_BUILD` and
`SGLANG_ENABLE_FP8_SMALL_M_W8A16` to 1 in optimized profiles and 0 in all-off. Omitting flags permits automatic dual graphs and enables both SM103 switches and
asynchronous DSPARK readback by default. Keep the explicit zeroes for rollback.
All profiles keep rank consensus enabled, including eager recovery.
Disable dual graphs with legacy LoRA. Disable only async D2H for readback recovery. Its worker performs process-group collectives
and terminates the server on divergence.

### Decode switches that are off until checked on B300

Add `ds-decode.env` after `ds-canary.env` to move small launches of a DSPARK decode step
into the captured graphs, merge others and synchronize the scheduler ranks through shared
memory. Remove the file to roll back. Every switch in it also works alone, except
`SGLANG_ENABLE_SPEC_RELAY_FUSED_GATHER`, which does nothing without
`SGLANG_OPT_DSV41_DSPARK_POST_FOLD`. A batch with a sampled request still accepts outside
the graph, so the relay, snapshot and Engram commit switches only help greedy batches.
Keep `SGLANG_OPT_DSV41_BLOCKWISE_REJECTION` off: its draws are shared by all requests and
are not proven unpredictable. Before using the file in production:

- Compare greedy tokens with and without the file at 1, 3 and 16 requests, base and
  unc, with cached prefixes and after a retraction. They must be identical.
- Send greedy and temperature 1 requests in one batch, then alternate greedy and mixed
  batches. The greedy rows must match a run without the file, and the rank consensus
  checker must stay silent.
- Check that the first-step logs report the in-graph relay, the fused relay gather and
  the shared-memory exchange. Record free memory after capture.
- Compare step time at 1, 3 and 16 requests, at temperature 0 and 1.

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

**The quality gate is under review. Bounded replay must not be enabled in
production until the gate passes review and a GPU run.**

Replay is approximate because the late layers compute only the last 128 prompt
tokens. Omitting the flag can enable it automatically with `triton_v2`.
The offline tests exercise `--enable-decoder-swa-bounded-replay` for fast
(32768) and fast-replay (8192). For GPU qualification compare fast with
fast-32k and fast-replay with normal-8k using `replay_gate.py`. The late
layers run on at most 8192 rows per graph (64 requests of 128 tokens).

## Production canary acceptance

Run GPU qualification on a DeepSeek canary and one
Kimi replica. Use the exact attested digest. Keep request logging, crash dumps and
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
- Run the [Kimi checks](kimi/README.md) on the single replica. Roll back to the
  approved r12/r13 image on failure. Keep metrics aggregate and prompts private.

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

`SGLANG_OPT_DSV41_PREFILL_GRAPH_ATTENTION_MAX_TOKENS=1024` runs attention inside the
graph for buckets up to 1024 tokens, with the paged FlashMLA kernel that decode uses.
The kernel, its split-KV plan and the padding rows differ from the sparse prefill
kernel, so results can differ in the last bits. Before setting it in a profile:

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

- Repeat the first two checks above with this switch alone, at lengths up to the
  ceiling, and include LoRA and base requests in one batch.
- Prefill a prompt whole, then again in chunks that end in different buckets. Compare
  greedy tokens of a follow-up turn on each cached prefix, with the switch off and on.
- Check the startup memory guard at 8192 and 32768: the graph pool may grow by up to
  16 KiB per token of the ceiling, 512 MiB at 32768.
- `_low_ratio_source_projections` must be gone from the timing report's breaks,
  except in the late-layer tail with bounded replay on.

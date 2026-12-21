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
`SGLANG_OPT_ENGRAM_PRIVATE_NATIVE_STAGING` and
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
   a 32768-token prompt runs eagerly and logs no pass. Repeat on normal-8k only for
   the other cases. Keep request logging off.
2. Inside the engine container, fetch the public prompt text named by `PROMPT_URL`
   in `test/manual/perf/prefill_graph_timing.py` and run `send`, which checks its
   SHA-256. It sends token windows of 1024, 8192 and 32768 tokens, cold and with a
   cached prefix that leaves 512 or 768 fresh tokens, one at a time with one output
   token. Three warmup rounds are dropped and 20 measured, interleaved.
3. Collect the server log of every rank and `requests.jsonl`, then run `report`.
   `--detail` lists each segment and break. Cold cases must show 0 cached tokens.
4. Restart with the variable unset and run `send` again. The difference in time to
   first token is the overhead of the timing.

Unset the variable for speed comparisons. It adds one timed device event per segment
and break, only to graph passes, so it biases a comparison with eager prefill.

- Launch cost: host time of a segment that found the device idle. The confidential
  computing share needs the same run on a machine with it off.
- Idle time: exact to the marker latency for segments, an upper bound for breaks,
  which hold several launches.
- Rank wait: how much later the other rank started a segment. The spread of segment
  ends between ranks bounds its error.

The timing does not see eager passes, decode, work before the pass starts or after
it ends, which kernel inside a segment or break is slow, or link time that both
ranks spend equally in an all-reduce.

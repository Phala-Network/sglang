# Unified r1 qualification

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

The default normal-8k profile and all recovery profiles explicitly disable
bounded replay with `--no-enable-decoder-swa-bounded-replay`. On the usw27
bridge qualify fast with ceiling 32768 and `--enable-decoder-swa-bounded-replay`.
For isolation, fast-32k changes only the ceiling and fast-replay changes only
bounded replay from normal-8k. The scheduler chunk stays at 32768. Batches
above the graph ceiling run eagerly.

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

Replay is approximate, because the late layers compute only the last 128 prompt
tokens. Leaving both flags out turns it on with `triton_v2`, so keep the explicit
`--no-` form wherever it must stay off. Before `fast` or `fast-replay` takes more
than canary traffic, run `replay_gate.py` against the matching profile without
replay: `fast-32k` for `fast`, `normal-8k` for `fast-replay`. The script header
lists the steps and pass thresholds. The late layers run on at most 8192 rows per
graph (64 requests of 128 tokens), so graphs up to 8192 tokens get no shorter.

## Production canary acceptance

The operator authorized GPU qualification on the DeepSeek usw27 bridge and one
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

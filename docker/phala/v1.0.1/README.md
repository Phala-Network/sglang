# Unified r1 qualification

Run `bash docker/phala/v1.0.1/qualify.sh` from the committed checkout. The script
checks the installed overlay, the DeepSeek Flash-1214 TP2 EP2 profiles, and both
CPU suites. Run the [offline Kimi TP8 argument check](kimi/README.md) separately
with the verified model metadata and output adapter.

## DeepSeek profiles

Use `ds-canary.env` as the container env file for every optimized origin with
`--cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 8192 --lora-backend triton_v2`.
The fallback uses `ds-fallback.env` and
`--cuda-graph-backend-prefill disabled --lora-backend triton`.
Omitting flags permits automatic dual graphs and enables both SM103 switches and
asynchronous DSPARK readback by default. Keep the explicit zeroes for rollback.
All four profiles keep rank consensus enabled, including eager recovery.
Disable dual graphs with legacy LoRA. Disable only async D2H for readback recovery. Its worker performs process-group collectives
and terminates the server on divergence.

The 32768-token scheduler chunk is independent of capture. Larger batches run
eagerly. For a 1048576-token context the C4 indexer scores at most 262144 keys
per row. Its aligned fp32 logits matrix at 8192 rows takes 8 GiB before chunking.
The 288 GiB profile with a 0.75 static fraction and 0.2 scratch fraction has a
14.4 GiB static logits budget. Capture can pin scratch in the graph pool.
Startup logs free memory after capture and checks the remaining C4 reserve.
Check actual headroom after decode capture and during a full eager chunk on the
canary. Other activations and graph pools also consume device memory.

Set `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0` for Kimi to retain r13 draft cache behavior.

## Decoder bounded replay

Keep `--no-enable-decoder-swa-bounded-replay` in the DeepSeek command. Without it
replay turns on by default with `triton_v2`. Replay is approximate, because the late
layers compute only the last 128 prompt tokens. Switch to
`--enable-decoder-swa-bounded-replay` only after `replay_gate.py` passes on the same
image and flags. Its header lists the steps and pass thresholds. With LoRA and 8192
prefill graphs, only eager passes above 8192 tokens get shorter.

## Production canary acceptance

The operator authorized GPU qualification on the DeepSeek usw27 bridge and one
Kimi replica. Use the exact attested digest. Keep request logging, crash dumps and
`--enable-request-time-stats-logging` off on both profiles. Lengths and wall-clock
timings can identify requests even when request IDs are suppressed.

Before expanding DeepSeek traffic, record the following for this digest.

- Run the compressor PDL ordering regression and both TP2 adapter loading cases
  on B300. Exercise mixed base and unc requests, including a base-only reference.
- Compare greedy token logprobs on the same prompts and batch order with
  `SGLANG_ENABLE_SM103_MHC_MIX` and `SGLANG_OPT_USE_EARLY_PDL_MHC_POST` toggled
  independently. Review changes before rollout. SM103 mix drops the low BF16
  term. The post kernel assumes the residual was ready before the dependency wait.
- Repeat greedy runs at batch sizes 1, 16 and 64. Require identical generated
  token sequences on repeats at each size. Record DSPARK acceptance length and
  compare with fallback. Investigate any regression before continuing.
- Run the [Kimi checks](kimi/README.md) on the single replica. Roll back to the
  approved r12/r13 image on failure. Keep metrics aggregate and prompts private.

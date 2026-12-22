# Kimi K3.1 TP8 acceptance

Before GPU qualification, run the offline argument check in the candidate
container with the recipe and verified checkpoint directories mounted read-only.
The base directory needs the config and its configuration module, the draft
needs its config, and the output adapter needs its weights, config and SHA256SUMS.

```sh
HF_HUB_OFFLINE=1 LD_LIBRARY_PATH="/usr/local/cuda/compat:$LD_LIBRARY_PATH" \
  python /recipe/check_kimi.py /base /draft /unc
```

The check simulates B300 hardware for argument resolution. On the GPU run,
verify each rank reports `sglang:hicache_staged_transfer_enabled` as 1 and
fragmented restores and backups increase `sglang:hicache_transfers_total{path="staged"}`.

Use an isolated 8×B300 host, the pinned r7 launch and identical model, tokenizer,
DFLASH block 4, static verify, graph, radix and KDA settings on all four boots.
Set `SGLANG_RAGGED_VERIFY_MODE=static`, `SGLANG_K3_AR_FUSION=0` and
`SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND=1`. Enable metrics and cache reports, disable request logging and set
SGLANG_EXPOSE_OWN_ENV_VARS=1 for the private /server_info checks.

## Build and run

Use a reviewed Linux/amd64 checkout. Set fresh paths outside the checkout for
context, receipt and record. Install requests, prometheus-client and NumPy on the
isolated client. Supply SGLANG_API_KEY through its environment if needed.

```sh
recipe=docker/phala/v1.0.1
mkdir "$context"
python3 "$recipe/image.py" context "$context"
docker build --network none --platform linux/amd64 --iidfile "$context.iid" "$context"
python3 "$recipe/image.py" verify "$(cat "$context.iid")" --receipt "$receipt"
python3 "$recipe/kimi/accept.py" --url "$url" --model "$model" --adapter output \
  --controls "$controls" --reference "$reference" --receipt "$receipt" --record "$record"
```

- Controls JSON needs ≥16 prompt strings in `control` and balanced `direction` entries with
  target `input_ids`, first scored index `start` ≥1 and expected logprob change `sign` ±1.
- Private reference JSON needs `identity.mode=lora`, weight SHA256 in `identity.adapter`,
  `config_sha256` and input [token ID, logprob] arrays omitting null scores. Use greedy
  sampling with one output token. Concatenate the first 16 controls in `single` from
  index 0. For `cold` and `warm` score IDs 1000–10215 twice with one fresh salt and
  logprob_start_len=8960.
- Point the URL at fresh servers as prompted, alternating r7 and candidate twice.
  Use the verified local image ID and a read-only Hub cache with both pinned SHA256SUMS
  entries. Append `--enable-lora --lora-paths output=$snapshot --max-device-loras 2`
  on candidate boots. Select `model:output`. Ollama `model:latest` selects base.

## Release and rollback

For `sglang-v1.0.1-phala-r1` the operator approved publication on 2026-12-21
with CPU evidence for both models. GPU qualification is pending on production
canaries using the same digest for the DeepSeek usw27 bridge and one Kimi
replica, with rollback to r12/r13. The release workflow validates the approval
against the source tree and installed manifest before publication. Commit the
acceptance record as the only change after verifying that source.

For `sglang-v1.0.1-phala-r2` the 2026-12-21 approval covers one Kimi replica
with rollback to r12/r13. DeepSeek retains the r1 canary requirements. GPU
qualification remains pending. Remove the r1 acceptance record in the source
commit and add the r2 record as the only change after qualification.

For `sglang-v1.0.1-phala-r3`, retain the same Kimi canary and rollback plan.
Run the [private Engram GPU checks](../README.md) for DeepSeek. Remove the r2
record in the source commit and add the r3 record as the only change after
qualification.

Bind `source_commit`, `source_tree` and `manifest_sha256` to the tested
revision and its installed file manifest. Use the exact `canary_approval` and
`pending_deepseek_canary` objects required by `image.py`. Record positive integer
pass counts in `cpu.deepseek.passed` and `cpu.kimi.passed`. Omit the `gpu` key.
Run `python3 "$recipe/image.py" check-acceptance` on the committed record.

## Full GPU qualification

Require ≥95% paired median throughput per route at 16 streams and all numeric gates.
Check startup logs for `DFLASH aux CUDA graphs captured: bs ...`. With
`SGLANG_DISABLE_DFLASH_AUX_GRAPH=1` this line must be absent. Record KV capacity
and free memory after initialization per rank and compare greedy token IDs
with r13. Before enabling auxiliary capture, repeat with the switch at 0,
confirm the capture line, measure the change in free memory and require the
same greedy tokens. Hold draft KV ring and fused selection disabled throughout.

Confirm KDA reuse, draft acceptance and rejection, padding, cancellation during chunked
prefill, retraction, slot reuse and media parity against matched r7 repeats and restarts.
Record aggregate TTFT, peak memory and acceptance rates.

For a later tag that requires completed GPU qualification, set
`gpu.operator_passed` to true only after the behavioral and capability checks
pass. Commit the resulting `kimi/acceptance.json` as the sole change above the
tested commit and run `python3 "$recipe/image.py" check-acceptance` for that tag.

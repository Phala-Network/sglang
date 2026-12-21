# Kimi K3.1 TP8 acceptance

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

Require ≥95% paired median throughput per route at 16 streams and all numeric gates.
Confirm KDA reuse, draft acceptance and rejection, padding, cancellation during chunked
prefill, retraction, slot reuse and media parity against matched r7 repeats and restarts.
Record aggregate TTFT, peak memory and acceptance rates. After behavioral and capability
checks pass, set `gpu.operator_passed` true and commit the record as `kimi/acceptance.json`
under the recipe. Keep the tested commit reachable and the record as the sole change.
Run `python3 "$recipe/image.py" check-acceptance`. The DeepSeek publisher only accepts the dedicated DeepSeek tag. Unified publication requires a separate release gate and fresh Kimi qualification.

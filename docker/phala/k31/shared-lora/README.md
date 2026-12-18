# K3.1 output adapter qualification

## Build

From the repository root, use a clean committed tree and a fresh context directory.

```sh
recipe=docker/phala/k31/shared-lora
revision=$(python3 -B "$recipe/prepare_context.py" "$context")
docker build --network none --platform linux/amd64 --build-arg PHALA_ENGINE_REVISION="$revision" --iidfile "$context.iid" "$context"
```

Run the focused pytest file in a CPU-only image4 container with the reviewed overlay,
TRITON_INTERPRET=1 and the CUDA driver stub. Verify the built image with sha256sum -c
/opt/phala/k31-output/SHA256SUMS in its default working directory. Run the inherited
image4 CPU selectors, K3 vision tests, pinned HF suite and native/CLI checks offline.

## Isolated TP8 acceptance

Use an idle 8×B300 node, image4 production arguments, target 6d0a0202, draft d0d8bc2e,
static DFLASH block 4, SGLANG_K3_AR_FUSION=0, breakable prefill 8192, BS16 decode,
metrics and cache reporting. Use a dedicated Mooncake store with the image4 tag. Keep
request logging disabled. Mount the approved read-only adapter directory containing
adapter_config.json, adapter_model.safetensors and independently pinned SHA256SUMS
(two standard sha256sum lines using those bare names). Add only these arguments for enabled runs.

```sh
--enable-lora --lora-paths output=/adapters/output --max-loras-per-batch 2
```

Disable streaming sessions. The server reserves NUL in extra_key for adapter isolation.
Run from an isolated client with NumPy, prometheus-client and requests. Point the same private URL at each
fresh engine as prompted. Supply SGLANG_API_KEY via the environment if needed. Use the
reference service's LoRA request prefix only for that service. Controls are a frozen JSON
object with a control array of at least 16 strings. Keep the client running through restarts.

```sh
python3 "$recipe/accept.py" --url "$url" --model moonshotai/kimi-k3.1-pro --adapter output \
  --sha256 "$weight_sha256" --reference-model "$reference_model" \
  --reference-prefix "$reference_prefix" --controls "$controls"
```

1. Confirm image and artifact hashes at each prompt. Keep the same tokenizer, prompts,
   cache conditions and sampling settings. The client holds token data in memory and reports
   aggregate errors and throughput. Each MAE and p99 must fit twice the larger matched
   stock repeat/restart noise for that operation and tier. Check completions, chat and
   Responses numerically and compare long suffixes to the same adapter on the reference.
2. Four fresh starts pair each stock with an enabled engine, reversing traffic order.
   Warm 16 requests, then measure the whole set at 16 streams, high effort, cap 256.
   Require ≥95% median paired throughput for each route. Check sglang:k31_output_replays_total
   for mixed prefill and decode and both decode variants. Confirm accepted and rejected DFLASH proposals, graph
   replay through BS16 and padded/chunked prefill through 8192 with aggregate traces.
3. At eviction prompts apply unrelated prefix pressure until GPU eviction while retaining
   host state. Confirm KDA/SSM and KV transfers per tier, including write completion before
   restart. Use a second valid artifact under the same name for replacement. Require zero
   foreign hits. Roll back by draining and restoring image4 without adapter flags.
4. Also verify early cancellation during chunked prefill, retraction, slot reuse, stream
   release, image/video chat and eager decode with speculation disabled. Repeat each on
   stock twice including a restart and apply the same logprob gates. Confirm unhealthy
   startup with a corrupt checksum. Record only aggregate results, peak memory, TTFT,
   acceptance and graph counters. Missing evidence or a failed check blocks promotion.

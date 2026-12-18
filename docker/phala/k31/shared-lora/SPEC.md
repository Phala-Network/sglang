# Kimi K3.1 Pro shared output adapter

Image 5 adds one startup-loaded adapter to image4 (308921ab7f). Serve the base and
model:adapter on one TP8 target. Use native --enable-lora and --lora-paths name=path,
OpenAI path resolution, LoRARegistry, scheduler slots and cancellation on all existing
routes and modalities. Paths alone retain SGLang's implicit enablement. Unknown names
use native 4xx handling. Reject dynamic loading and unloading before registry mutation.

## Implementation

- arg_groups/lora_hook.py binds the first 128 bits of SHA256 over layout version and
  verified config and weight SHA256s to LoRARef with a reserved NUL separator.
  Admission rejects that separator in caller keys, internal IDs and invalid path counts.
  Streaming sessions are incompatible because their KV lookup uses only the session ID.
  managers/scheduler.py counts base plus adapter. tokenizer_control_mixin.py guards updates.
- Req appends the ID to extra_key (schedule_batch.py:1170). Base keys remain byte-identical.
  RadixKey.child_key partitions GPU and HiCache nodes with KDA state. Storage chains start
  with storage_namespace_seed (mem_cache/utils.py:128). Hybrid prefetch, writeback and
  Mooncake pool suffixes use those hashes. Retain the image4 geometry and revision tag.
- model_executor/model_runner.py attaches lora/kimi_k31.py to 93 target decoder layers.
  Validate all 372 finite BF16 factors against the pinned PEFT layout, rank 1–8, alpha=r,
  width 7168. Fail startup for invalid files, incompatible residual fusion, partitioned rows,
  concurrent forwards or variable-width verification. Keep DFLASH draft unadapted.
- Before graph selection validate native ForwardBatch.lora_ids against the registered ID
  and batch size. Expand by chunk lengths, one decode row or four static verify rows.
  Reject inconsistent packing. Overwrite the complete stable 8192-row mask with zero padding.
- models/kimi_k3.py projects after attention and combined FFN before each residual boundary.
  The linear projection runs before TP reduction, matching the reference placement and rounding.
  Separate latent MoE residual addition in both declaration and execution. The fused Triton
  kernel skips inactive rows and accumulates in FP32. Enabled base pays routing, mask copy,
  separate residual add and shared breakable prefill launches. Native dual decode graphs
  omit projection launches for base-only batches. With LoRA off, skip attachment, masks,
  stage changes and extra graphs. Compare graph traces, keys and outputs with image4.

## Evidence and gates

The two output sites have no wrappable linear modules. Qwen4 d67ccb6b41 uses a replicated
output delta. DeepSeek #136, #144 and #156 establish stable buffers and mixed routing.
[Upstream #34337](https://github.com/sgl-project/sglang/pull/34337) (7d893255c3) verifies
with a shared draft. [#58189](https://github.com/sgl-project/sglang/pull/58189) at 9ca36c76
handles different expert and attention weight targets. The reference implementation at
0725655 establishes projection placement and factor orientation.

Require CPU integrity, routing and interpreted FP64 comparison, installed image4 regressions,
matched stock restart controls for all GPU parity gates, same-artifact reference logprobs,
cache isolation and cancel/retry. At 16 streams require median paired throughput ≥95% for
each route. See README.md for qualification and rollback. After independent review,
merge approval and GPU acceptance, promote the qualified digest as phala-dev-kimi-k31-5.

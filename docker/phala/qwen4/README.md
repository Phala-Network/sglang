# Phala Qwen4 LoRA image

`phala-qwen4-lora-1` layers the Qwen4 multimodal LoRA dimension fix (S1)
over the upstream Qwen4 preview image. The base is
`lmsysorg/sglang:qwen4@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`
and reports engine revision `cd1dc2840977f9a39c731442f09fcee9cabd2225`.
The image revision label identifies this recipe and the S1 patch. The Dockerfile
checks both the input and resulting Qwen4 source bytes and applies S1 during
the image build.

S1 is the Qwen4 experiment's `sglang-qwen4-lora-hidden-dim.patch` from
[phala-models-compose](https://github.com/Phala-Network/phala-models-compose/tree/cc14fb8/research/qwen4-35b-a3b-uncensored).
It delegates LoRA module support and buffer dimensions to the Qwen text model.

Use the [Phala release procedure](../../../PHALA_REPOSITORY.md) and the
[single-layer v0.5.23-2 precedent](https://github.com/Phala-Network/sglang/releases/tag/phala-v0.5.23-2).

1. Merge the reviewed recipe, then create the immutable lightweight source tag
   `phala-qwen4-lora-1` at that commit. Publish a GitHub Release with the source
   inputs above.
2. Dispatch `phala-qwen4-image.yml` at that tag. The job builds offline from the
   pinned base, checks the installed source and CLI, publishes to GHCR, and
   attests the registry digest.
3. Record the workflow run and resulting `tag@sha256` in the Release. Pin the
   exact digest in Compose and qualify it on the B300 canary.

The workflow's checks run without a model or GPU. Decoder, adapter and ingress
acceptance remain canary gates.

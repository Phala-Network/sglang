# SGLang v1.0.0 Qwen3.8 release

This recipe overlays the committed Python changes on the same pinned Linux/amd64
SGLang v1.0.0 CUDA image as the maintenance line. Build and qualify a committed
checkout with Docker. The qualification mounts only pinned checkpoint metadata
and Git-exported tests, and imports SGLang from the installed image.

```sh
bash docker/phala/v1.0.0-qwen3.8/build.sh
```

The fork workflow builds and qualifies the candidate digest, attests it, then
publishes the immutable `sglang-v1.0.0-phala-qwen3.8-r1` tag in the shared package.
The source tag belongs to the personal fork. Follow the same package and
attestation pattern as [fork PR #2](https://github.com/kingsleydon/sglang/pull/2).

```sh
tag=sglang-v1.0.0-phala-qwen3.8-r1
git push https://github.com/kingsleydon/sglang.git "HEAD:refs/tags/$tag"
```

Use the digest from the successful run for the H200 canary. The existing use1-4c
serving command retains all 52 flags, including FA3 and EAGLE. Replace the shared
`x-sglang-image` anchor with the qualified `ghcr.io/kingsleydon/sglang` tag and
digest, and set `SGLANG_ENABLE_LORA_DUAL_GRAPH: "1"` in the serving container.

CPU qualification checks the accepted options and the pinned checkpoint and
adapter configuration without model weights. Full hardware resolution, CUDA
graph replay, long-context generation and throughput belong to the H200 canary.

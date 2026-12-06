# SGLang v1.0.0 Qwen4 release

This recipe overlays the committed Qwen4 runtime changes onto the pinned Linux/amd64 SGLang v1.0.0 CUDA image. Build and qualify a committed checkout in Docker.

```sh
bash docker/phala/v1.0.0-qwen4/build.sh
```

The fork workflow builds and qualifies the candidate digest, attests it, and publishes the immutable `sglang-v1.0.0-phala-qwen4-r1` tag to the shared `ghcr.io/kingsleydon/sglang` package.

```sh
tag=sglang-v1.0.0-phala-qwen4-r1
git push https://github.com/kingsleydon/sglang.git "HEAD:refs/tags/$tag"
```

Use the qualified digest for the Qwen4 B300 canary. The release remains draft-dependent on the separate triton_v2 fixes review and uses the production FP8 context configuration.

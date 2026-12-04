# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
FROM lmsysorg/sglang:qwen4@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd

ARG RECIPE_REVISION
LABEL org.opencontainers.image.source="https://github.com/Phala-Network/sglang" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.version="phala-qwen4-lora-1" \
      org.phala.upstream-engine.revision="cd1dc2840977f9a39c731442f09fcee9cabd2225"

RUN --mount=type=bind,source=docker/phala/qwen4/sglang-qwen4-lora-hidden-dim.patch,target=/tmp/s1.patch \
    set -eu; \
    cd /sgl-workspace/sglang; \
    model=python/sglang/srt/models/qwen4_exp.py; \
    printf '%s  %s\n' 0095eb95813ec9070b7a8a5e81c535f73b4e5f2065c95b5f226e32cfaf01d259 "$model" | sha256sum -c -; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/s1.patch; \
    printf '%s  %s\n' 0da1b9bbe3bee80660d0779cabf8165c6c265901e3b6e94d9849b45d23b520b2 "$model" | sha256sum -c -; \
    rm -f python/sglang/srt/models/__pycache__/qwen4_exp.*.pyc

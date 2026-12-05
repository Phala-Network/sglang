# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
FROM lmsysorg/sglang:qwen4@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd

ARG RECIPE_REVISION
LABEL org.opencontainers.image.source="https://github.com/Phala-Network/sglang" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.version="phala-qwen4-lora-2" \
      org.phala.upstream-engine.revision="cd1dc2840977f9a39c731442f09fcee9cabd2225"

RUN --mount=type=bind,source=docker/phala/qwen4/sglang-qwen4-lora-hidden-dim.patch,target=/tmp/s1.patch \
    set -eu; \
    cd /sgl-workspace/sglang; \
    model=python/sglang/srt/models/qwen4_exp.py; \
    printf '%s  %s\n' 0095eb95813ec9070b7a8a5e81c535f73b4e5f2065c95b5f226e32cfaf01d259 "$model" | sha256sum -c -; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/s1.patch; \
    printf '%s  %s\n' 0da1b9bbe3bee80660d0779cabf8165c6c265901e3b6e94d9849b45d23b520b2 "$model" | sha256sum -c -; \
    rm -f python/sglang/srt/models/__pycache__/qwen4_exp.*.pyc

RUN --mount=type=bind,source=docker/phala/qwen4/sglang-qwen4-moe-output-lora.patch,target=/tmp/s2.patch \
    set -eu; \
    cd /sgl-workspace/sglang; \
    printf '%s\n' \
        'dae52b4b8528a7632e6afd461dc0e428262c721beb013d2f9c41aec7bb3bb02d  python/sglang/srt/arg_groups/fields/lora.py' \
        'b467ac56f560c6dbec312303f9114bb9ccc8d9ed43856d0e2647821b3a354508  python/sglang/srt/lora/layers.py' \
        '260e850c35e87d63b1caac863325c01554670ededcc20db102b1421fa0e754c0  python/sglang/srt/lora/utils.py' \
        | sha256sum -c -; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/s2.patch; \
    printf '%s\n' \
        '686dedad2177f7636b97d0b1cf00cc37e83edbe7053a9e7e516c6fad1fba0280  python/sglang/srt/arg_groups/fields/lora.py' \
        'f1ffeaa1191d6638b3784bd01cf6892c2097bebf5d409881c52e7d3462db8177  python/sglang/srt/lora/layers.py' \
        '2e1a5d4c6fb76eaa424ff89bca61cd183a78dccb0bb55d2887aa8f3569f2c769  python/sglang/srt/lora/utils.py' \
        'cd336018061ec5b0813f4dedf4a0f224021d9ff2c49afc6500fe493ed873faa1  python/sglang/srt/models/qwen4_exp.py' \
        | sha256sum -c -; \
    rm -f python/sglang/srt/arg_groups/fields/__pycache__/lora.*.pyc \
          python/sglang/srt/lora/__pycache__/layers.*.pyc \
          python/sglang/srt/lora/__pycache__/utils.*.pyc

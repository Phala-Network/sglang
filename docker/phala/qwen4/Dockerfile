# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
FROM lmsysorg/sglang:qwen4@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd

ARG RECIPE_REVISION
LABEL org.opencontainers.image.source="https://github.com/Phala-Network/sglang" \
      org.opencontainers.image.revision="$RECIPE_REVISION" \
      org.opencontainers.image.version="qwen4-phala-lora-4" \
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

RUN --mount=type=bind,source=docker/phala/qwen4/sglang-qwen4-nolora-decode-batch.patch,target=/tmp/nolora-decode.patch \
    set -eu; \
    cd /sgl-workspace/sglang; \
    printf '%s\n' \
        '9705d26ca93e8d1de1b768ea4c9158dd1df3611a27ff423b7b4c5b993c228a59  python/sglang/srt/lora/lora_manager.py' \
        '3abc297f772027f3b173dcaf3748ec813ddcc43e80fc9614f6c7c7a92ee32fab  python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py' \
        | sha256sum -c -; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/nolora-decode.patch; \
    printf '%s\n' \
        '26169952b2bd4d87f091489f142811cf568836ee622569cf7a296c6e67feb6da  python/sglang/srt/lora/lora_manager.py' \
        '206e5a3e5f386e3ebf72b0a83b546353ea74138a5b3d848696d9ffd3d229d657  python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py' \
        | sha256sum -c -; \
    rm -f python/sglang/srt/lora/__pycache__/lora_manager.*.pyc \
          python/sglang/srt/model_executor/runner/__pycache__/decode_cuda_graph_runner.*.pyc

RUN --mount=type=bind,source=docker/phala/qwen4/sglang-qwen4-lora-prep-reuse.patch,target=/tmp/lora-prep-reuse.patch \
    set -eu; \
    cd /sgl-workspace/sglang; \
    printf '%s\n' \
        'f576446924f64cddeddca6aaebd98039976b903886e6a8c9d9064498ea146dbf  python/sglang/srt/lora/backend/base_backend.py' \
        '76e82e6e17013a7e0aec6f56cc92126882a0ccb998c9ab0bf465da9c77da2bd6  python/sglang/srt/lora/backend/triton_v2_backend.py' \
        '26169952b2bd4d87f091489f142811cf568836ee622569cf7a296c6e67feb6da  python/sglang/srt/lora/lora_manager.py' \
        | sha256sum -c -; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/lora-prep-reuse.patch; \
    printf '%s\n' \
        '85a56a18f3ecd5adde5d2ed3c990b56d0af49d2749b7000f622ea737fc25c7c3  python/sglang/srt/lora/backend/base_backend.py' \
        '6b8694edcb242da52a3913ec80ca4f73428f74ca066b8f1f6cd3204da1d375d9  python/sglang/srt/lora/backend/triton_v2_backend.py' \
        'd29305ace0ff2384dce585a5d2c0ca033070507f822ee97daeb7ff838f75b1c3  python/sglang/srt/lora/lora_manager.py' \
        | sha256sum -c -; \
    rm -f python/sglang/srt/lora/backend/__pycache__/base_backend.*.pyc \
          python/sglang/srt/lora/backend/__pycache__/triton_v2_backend.*.pyc \
          python/sglang/srt/lora/__pycache__/lora_manager.*.pyc

RUN --mount=type=bind,source=docker/phala/qwen4/sglang-qwen4-gdn-fused-in-proj.patch,target=/tmp/gdn-in-proj.patch \
    set -eu; \
    cd /sgl-workspace/sglang; \
    model=python/sglang/srt/models/qwen3_5.py; \
    printf '%s  %s\n' adb096436a9785929f267d43be22f31e37b7fcc1cbd907914b63549548c063f1 "$model" | sha256sum -c -; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/gdn-in-proj.patch; \
    printf '%s  %s\n' 5d8fa10df4348dc1e4023c58f05b29519bb49a9ab896c49005545b0fe0638aec "$model" | sha256sum -c -; \
    rm -f python/sglang/srt/models/__pycache__/qwen3_5.*.pyc

RUN --mount=type=bind,source=docker/phala/qwen4/sglang-qwen4-video-worker.patch,target=/tmp/video-worker.patch \
    set -eu; \
    cd /sgl-workspace/sglang; \
    processor=python/sglang/srt/multimodal/processors/qwen_vl.py; \
    printf '%s  %s\n' 7d426569ba654d72674a2805d70055b0976e1e03c8f51c62f89a8e645b9519cb "$processor" | sha256sum -c -; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/video-worker.patch; \
    printf '%s  %s\n' c36420b36f2f38658363af83b7abf473534760ff048de39803f6adbd5a6cc221 "$processor" | sha256sum -c -; \
    rm -f python/sglang/srt/multimodal/processors/__pycache__/qwen_vl.*.pyc

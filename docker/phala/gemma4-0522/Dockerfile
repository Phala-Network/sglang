FROM ghcr.io/phala-network/sglang@sha256:da7637f1d5eae77aa3527620cb74a7b9464c8f475a1db385716c6a4571f94e7f

ARG ENGINE_REVISION
ARG IMAGE_VERSION
LABEL org.opencontainers.image.revision="${ENGINE_REVISION}" \
      org.opencontainers.image.version="${IMAGE_VERSION}"

COPY gemma4_detector.py /sgl-workspace/sglang/python/sglang/srt/function_call/gemma4_detector.py

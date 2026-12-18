FROM ghcr.io/phala-network/sglang:phala-dev-kimi-k31-4@sha256:1b56364d12871d614c429af1fe1f6f8a1428af730d90fc13996fbc43e76494ea
ARG PHALA_ENGINE_REVISION
LABEL org.opencontainers.image.source="https://github.com/Phala-Network/sglang" \
      org.opencontainers.image.revision="${PHALA_ENGINE_REVISION}" \
      org.opencontainers.image.version="phala-dev-kimi-k31-5"
WORKDIR /sgl-workspace/sglang
RUN python3 -B /opt/phala/k31-video/verify_installed.py
COPY overlay/ ./
COPY SHA256SUMS /opt/phala/k31-output/SHA256SUMS
RUN sha256sum -c /opt/phala/k31-output/SHA256SUMS && test "$(cat .k31-source-commit)" = "$PHALA_ENGINE_REVISION"

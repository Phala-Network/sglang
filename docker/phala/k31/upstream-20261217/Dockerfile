
FROM k31-upstream:build-20261217
WORKDIR /sgl-workspace/sglang
COPY python/sglang/srt/ python/sglang/srt/
COPY test/registered/unit/mem_cache/test_mooncake_store_config.py test/registered/unit/mem_cache/
COPY docker/phala/k31/ docker/phala/k31/
ENV TORCH_CUDA_ARCH_LIST=10.0
RUN --mount=type=bind,source=native,target=/mnt/client,ro \
    mkdir -p /opt/phala/mooncake-k31 && \
    cp /mnt/client/cpu_smoke.py /opt/phala/mooncake-k31/ && \
    echo 'mooncake-transfer-engine-cuda13==0.3.13.post1 --hash=sha256:155bcb1b02d07f4b78268641880ada0558abeac1e5db0624f879f35bba4c8cd6' > /tmp/rail.txt && \
    uv pip install --no-deps --require-hashes -r /tmp/rail.txt -r docker/phala/k31/fastsafetensors-requirements.txt && \
    python docker/phala/k31/install_native.py /mnt/client/native-client.tar.gz
RUN uv pip install pytest==9.0.2 Pillow==12.2.0
